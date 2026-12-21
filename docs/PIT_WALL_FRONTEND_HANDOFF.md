# Pit Wall AI Race Engineer — Frontend Integration & Workflow Handoff

> **Live Backend Ready (100% Deployed & Verified)** — Copy of production contracts, workflow, exact payload shapes, and file-by-file integration plan exported from **`Scittse-Backend`** (`e8759f7`, Cloud Run revision **`scittse-backend-00008-mtc`**).

---

## 1. Live Production Endpoints & Environment Config

- **Base URL (`VITE_API_BASE_URL`):** `https://scittse-backend-60837534640.us-central1.run.app`
- **Telemetry WebSocket (`VITE_TELEMETRY_WS_URL`):** `wss://scittse-backend-60837534640.us-central1.run.app/ws/telemetry`
- **Pit Wall WebSocket (`VITE_PITWALL_WS_URL`):** `wss://scittse-backend-60837534640.us-central1.run.app/ws/pitwall`
- **CORS Allowed Origin:** `https://scittse.netlify.app` *(add `http://localhost:5173` on Cloud Run env `CORS_ALLOW_ORIGINS` only if testing locally against prod Cloud Run; backend repo `.env.example` documents it)*
- **Mode:** **Replay-only** (`fastf1_enabled: false`, live F1TV streaming intentionally deferred).

### Available Replays on GCS (`GET /api/sessions/cached`)
Exact filenames (required verbatim by `replay_file` params on `/api/pitwall/*`):
- `2023_dutch_grand_prix_r.jsonl.gz` (72 laps — wet/dry chaos)
- `2024_british_grand_prix_r.jsonl.gz` (52 laps — rain crossover while track status stayed `GREEN`)
- `2025_british_grand_prix_r.jsonl.gz` (52 laps)
- `2026_australian_grand_prix_r.jsonl.gz` (58 laps)
- `2026_british_grand_prix_r.jsonl.gz` (52 laps)

---

## 2. Production Architecture & End-to-End Workflow

The hot **20 Hz telemetry canvas loop** stays completely decoupled from the AI Pit Wall channel so LLM latency never stalls car dots or gauges.

```mermaid
flowchart LR
    FE["React/Vite Frontend\n(Netlify)"]
    TEL["WS /ws/telemetry\n20 Hz ref-based loop"]
    PW["WS /ws/pitwall + REST /api/pitwall/*"]
    SM["StreamManager\n(lightweight event hooks)"]
    RS["RaceState\n(strictly causal)"]
    ENG["Pure-Python Engines\nXGBoost JSON v_20261219_145842\nStrategy + Crossover + Coach"]
    LG["LangGraph 1.x Agent\n(<=4 tool hops)"]
    LLM["Gemini 3.5 Flash-Lite\n(Secret Manager API Key)"]
    RAG["Native Firestore Vector RAG\ntext-embedding-005 (768-dim)\nfind_nearest COSINE"]
    FS["Firestore Native (default)\nCheckpoints, Radio, Evals,\nDebriefs, Knowledge"]

    FE <--> TEL
    FE <--> PW
    TEL --> SM
    SM --> RS
    RS --> ENG
    PW --> LG
    LG <--> LLM
    LG --> ENG
    LG --> RAG
    LG <--> FS
    RAG <--> FS
```

### Live Runtime Specs (Verified)
- **Cloud Run:** `python:3.12-slim`, `1 vCPU`, `1 GiB`, `min-instances=0`, `max-instances=1`, `--session-affinity`.
- **LLM:** `google_genai` / **`gemini-3.5-flash-lite`** via GCP Secret Manager (`gemini-api-key:latest`) + **LangChain `1.x` / `langchain-google-genai 4.x`** (handles Gemini 3.x `thought_signature` natively).
  - Returns **`"fallback": false`** when live Gemini answers.
  - Falls back cleanly to a deterministic tool-grounded race engineer (**`"fallback": true`**) on transient errors so the UI never crashes or hangs.
- **Checkpointer:** `FirestoreSaver` (`langgraph-checkpoint-firestore 0.4.0`) — persists chat history per `session_id:driver` thread.
- **RAG:** `text-embedding-005` (`us-central1`, 768-dim) + native Firestore `find_nearest(COSINE)` — **`569 ms` warm latency**, returns real `source`, `section`, `doc_title`, and cosine similarity `score`.
  - Contains 15 handbook chunks (`fia_sporting_regs.md`, `tyre_engineering_playbook.md`, `radio_protocol.md`, `circuits/priority_circuits.md`) + closed-loop post-race debriefs written by `POST /api/pitwall/debrief`.
- **ML Model (`v_20261219_145842`):** Trained 100% in Cloud Run Jobs on **91 OpenF1 races** (`104,280` BigQuery rows, `55,188` clean dry laps, `3,413` stints):
  - **`26 / 26` positive-`R²` circuits** (legacy frontend `ml/` model was `1 / 23`).
  - Stint GroupKFold live XGB: **`MAE = 0.326s`, `R² = 0.6778`**.
  - LORO CV live XGB: `MAE = 0.3561s`, `R² = 0.6087`.
  - `80%` quantile interval coverage: **`75.92%`**; cliff classifier `ROC-AUC = 0.6988`, `precision = 21.27%`.
  - 5-replay causal eval mean MAE: **`0.3971s`** (`2026 Australian GP #16`: **`0.1336s`**, `2026 British GP #31`: **`0.2260s`**).
  - Pure-Python runtime JSON walker — zero `xgboost` / `sklearn` / `pandas` at serving time (~`6 ms` inference).

### Frontend Runtime Workflow
1. **App boot / session launcher:** Call `GET /api/sessions/cached` and `GET /api/pitwall/status`. Connect `WS /ws/pitwall` only when `HAS_BACKEND` is true (keep clean Demo Mode empty state otherwise).
2. **Driver selection:** When user clicks a driver in `TimingTower` (or picks reference driver), fire best-effort `POST /api/pitwall/driver` `{ driver, reference_driver }`.
3. **Passive replay updates:** On every completed lap during a replay stream, `WS /ws/pitwall` pushes:
   - `pitwall_update` (tyre health %, cliff lap est, pit window, recommended action, active plan, top 3 loss corners).
   - `pitwall_radio` (only when a proactive trigger fires — crossover, cliff risk, SC/VSC, undercut, corner spike — anti-spam deduplicated per driver/lap/trigger).
   - `pitwall_plan_change` (when driver or AI switches `PLAN A / B / C`).
4. **User chat:** Call `POST /api/pitwall/chat` `{ question, driver, reference_driver?, replay_file?, lap? }`.
   - Omit `replay_file` & `lap` during a live active replay stream (uses live `RaceState` + logs into `radio_log` + Firestore `radio_transmissions`).
   - Pass `replay_file` & `lap` for stateless/causal point-in-time queries without needing an active stream.
5. **Strategy / Tyres / Coaching tabs:** Hydrate from `GET /api/pitwall/briefing` (single call returns `tyres`, `strategy`, `coaching`, `ops`, `driver`) or individual endpoints.
6. **Evals / Post-race Debrief:** Trigger `POST /api/pitwall/validate` (multi-lap causal backtest vs real race pit stops), `POST /api/pitwall/debrief` (generates summary + indexes back into Firestore RAG!), and read history via `GET /api/pitwall/evals` + `GET /api/pitwall/model/metrics`.

---

## 3. Complete REST + WebSocket API Reference

### Error & Rate-Limit Behavior
- **`404 Not Found`:** Passing an invalid `replay_file` returns JSON:
  ```json
  { "detail": { "error": "Replay file not found...", "available_replays": ["2023_dutch_grand_prix_r.jsonl.gz", "..."] } }
  ```
- **`429 Too Many Requests`:** Concurrency semaphores protect the 1-vCPU Cloud Run instance:
  - `/api/pitwall/chat`: max **4** concurrent requests.
  - `/api/pitwall/validate` & `/api/pitwall/debrief`: max **2** concurrent requests (~20–35s CPU each — show loading spinner + disable button while running!).

### All 13 REST Endpoints + 1 WebSocket

| Method | Path | Params / Body | Purpose |
|---|---|---|---|
| `GET` | `/api/pitwall/status` | — | Session state, active driver/plan, `model_version`, `llm_model`, `llm_provider`, `checkpointer`, `radio_count`, `connected_clients` |
| `POST` | `/api/pitwall/driver` | `{ driver: int, reference_driver?: int }` | Select tracked driver (+ optional reference teammate/rival) |
| `GET` | `/api/pitwall/briefing` | `?driver=&replay_file=&lap=` | Combined snapshot: `driver`, `tyres`, `strategy`, `coaching`, `ops` (+ `radio_recent` when streaming) |
| `GET` | `/api/pitwall/coaching` | `?driver=&replay_file=&lap=` | Corner-by-corner deltas, root causes, apex/exit speeds, brake onset, throttle pickup |
| `GET` | `/api/pitwall/tyres` | `?driver=&replay_file=&lap=` | `deg_now_s` (`p10/p50/p90`), `online_calibration`, `cliff_probability_next_2l`, `cliff_lap_estimate`, `tyre_health_pct`, `forward_curve[]`, `compound_warning` |
| `GET` | `/api/pitwall/strategy` | `?driver=&replay_file=&lap=` | `recommended_action`, `box_this_lap`, `target_compound`, `optimal_pit_lap`, `pit_window`, `pit_loss_s`, `rejoin_position_est`, `crossover`, `undercut_opportunity`, `options_compared[]` |
| `GET` | `/api/pitwall/radio` | `?limit=30` | Recent radio log (1–100 items) |
| `POST` | `/api/pitwall/chat` | `{ question, driver?, reference_driver?, replay_file?, lap? }` | Live LangGraph Gemini 3.5 Flash-Lite race engineer chat (returns `RadioTransmission`) |
| `POST` | `/api/pitwall/validate` | `{ replay_file, driver, reference_driver?, start_lap=5, end_lap?, step_laps=2, persist_firestore=true }` | Causal backtest vs real pit stops & actual green-flag deg |
| `POST` | `/api/pitwall/debrief` | `{ replay_file, driver, reference_driver?, index_to_rag=true, persist_firestore=true }` | Post-race debrief summary persisted to Firestore + indexed into RAG |
| `GET` | `/api/pitwall/evals` | `?limit=20` | Historical eval runs from Firestore `eval_runs` |
| `GET` | `/api/pitwall/model/metrics` | — | Active promoted model metadata & CV metrics (`v_20261219_145842`) |
| `GET` | `/api/pitwall/rag` | `?q=...&k=3` | Direct semantic search over Firestore Vector RAG (`source`, `section`, `doc_title`, `content`, `score`) |
| `WS` | `/ws/pitwall` | — | Real-time push: `pitwall_status` + last 10 `pitwall_radio` on connect, then `pitwall_update`, `pitwall_radio`, `pitwall_plan_change` |

---

## 4. Verified Production JSON Samples

### `GET /api/pitwall/status`
```json
{
  "session_id": null,
  "track": null,
  "current_lap": 0,
  "total_laps": 0,
  "active_driver": null,
  "reference_driver": null,
  "active_plan": "PLAN A",
  "model_version": "v_20261219_145842",
  "llm_model": "gemini-3.5-flash-lite",
  "llm_provider": "google_genai",
  "llm_location": "global",
  "llm_enabled": true,
  "checkpointer": "firestore",
  "radio_count": 0,
  "connected_clients": 0
}
```

### `POST /api/pitwall/chat` (Live Verified `2024 British GP #44 HAM L27`)
```json
{
  "urgency": "INFO",
  "category": "STRATEGY",
  "message": "Here is your race engineer briefing for Lap 27/52:\n\n* **Tyres:** Current Mediums are on life 27 with tyre health at 23.4% and cliff probability spiking to 55%. Degradation is accelerating rapidly.\n* **Crossover & Weather:** Wet crossover conditions are active. Field slick pace has dropped +12.8s/lap vs. dry baseline due to rain, and inters are coming into play.\n* **Pit Call:** **Box this lap.** Recommended action is **BOX CROSSOVER INTER** (Intermediate tyres). Target compound is INTER, estimated rejoin is P19.",
  "recommended_action": "BOX_THIS_LAP",
  "corner_ref": null,
  "pit_call": "BOX_THIS_LAP",
  "active_plan": "PLAN A",
  "confidence": 0.88,
  "evidence_used": [
    "get_race_context",
    "predict_tyre_degradation",
    "check_crossover_conditions",
    "optimize_pit_strategy"
  ],
  "fallback": false
}
```
> **UI note:** `message` may contain **Markdown** (`**bold**`, bullets, `###`). Render with a lightweight safe markdown renderer (e.g., `react-markdown`) or minimal formatter. Show a small subtle badge when `fallback === true` (deterministic mode) vs live AI (`fallback === false`), and optional expandable **"Evidence"** chips for `evidence_used[]`.

### `GET /api/pitwall/rag?q=two%20compound%20dry%20race%20rule&k=2`
```json
{
  "query": "two compound dry race rule",
  "backend": "firestore_vector",
  "latency_ms": 569.0,
  "results": [
    {
      "source": "fia_sporting_regs.md",
      "section": "Mandatory Tyre Compound Rule (Dry Races)",
      "doc_title": "FIA Formula 1 Sporting Regulations — Race Engineer Reference",
      "content": "[FIA Formula 1 Sporting Regulations ...]",
      "score": 0.7609,
      "backend": "firestore_vector"
    }
  ]
}
```

### `GET /api/pitwall/coaching` Shape (`top_loss_corners[]` & `all_corners[]`)
```json
{
  "available": true,
  "driver": 44,
  "driver_abbrev": "HAM",
  "driver_lap": 27,
  "reference_driver": 81,
  "reference_abbrev": "PIA",
  "reference_lap": 27,
  "tyre_life": 27,
  "compound": "MEDIUM",
  "total_corner_delta_s": 1.64,
  "top_loss_corners": [
    {
      "corner": 9,
      "label": "T9",
      "start_m": 2410,
      "end_m": 2650,
      "delta_s": 0.82,
      "cause": "LINE_OR_PHASE_LOSS",
      "advice": "T9: losing 0.82s — slight line/phase loss vs. ref (apex +3, exit +7 km/h).",
      "driver_apex_kmh": 212.4,
      "ref_apex_kmh": 209.1,
      "driver_exit_kmh": 248.0,
      "ref_exit_kmh": 241.3,
      "driver_brake_onset_m": null,
      "ref_brake_onset_m": null,
      "driver_throttle_pickup_m": 2540.0,
      "ref_throttle_pickup_m": 2522.0,
      "drs_driver": false,
      "drs_ref": false
    }
  ],
  "all_corners": [ ... ]
}
```
> **UI note:** Click any corner card in `PitWallCoaching` → set `highlightedCorner = c.corner` and highlight that turn/segment on `TrackMap.jsx`!

### `WS /ws/pitwall` Event Shapes
1. On connect: `{ type: "pitwall_status", ...status }` followed by up to 10 `{ type: "pitwall_radio", ...entry }`.
2. Per completed lap:
   ```json
   {
     "type": "pitwall_update",
     "driver": 44,
     "lap": 27,
     "tyre_health_pct": 23.4,
     "cliff_lap_est": 27,
     "pit_window": [27, 27, 27],
     "recommended_action": "BOX_CROSSOVER_INTER",
     "active_plan": "PLAN A",
     "top_loss_corners": [ ... ]
   }
   ```
3. On proactive radio trigger: `{ type: "pitwall_radio", id, session_id, driver, lap, trigger_type, urgency, category, message, recommended_action, corner_ref, pit_call, active_plan, confidence, evidence_used, fallback, timestamp }`.
4. On plan change: `{ type: "pitwall_plan_change", driver, active_plan }`.

---

## 5. File-by-File Frontend Integration Plan

### Existing Files (Surgical Updates)
| File | Change |
|---|---|
| `frontend/src/config.js` | Add `PITWALL_WS_URL` derived from `API_BASE_URL` (plus optional `VITE_PITWALL_WS_URL` override) |
| `frontend/src/hooks/useTelemetry.js` | Keep 20 Hz ref-based loop untouched! Expose `sessionInfo` and fire best-effort `POST /api/pitwall/driver` when `selectedDriver` changes during an active session |
| `frontend/src/App.jsx` | Mount `usePitWall()`, render `<PitWallPanel />`, wire `highlightedCorner` + `cornerDeltas` → `TrackMap`, `tyreAlerts` → `TimingTower`, `activePlan` + `pitwallConnected` → `StatusBar` |
| `frontend/src/components/StatusBar.jsx` | Add compact **Active Plan pill** (`PLAN A/B/C`) + AI Pit Wall WS dot |
| `frontend/src/components/TimingTower.jsx` | Add optional tiny badge next to `.tyre-pill` (`BOX` / `CLIFF` / `WIN`) |
| `frontend/src/components/TrackMap.jsx` | Accept optional `highlightedCorner` & `cornerDeltas` props to visually highlight time-loss corners |
| `netlify.toml` | Document `VITE_API_BASE_URL` & optional `VITE_PITWALL_WS_URL` |

### New Files to Create
| New File | Purpose |
|---|---|
| `frontend/src/hooks/usePitWall.js` | Manages `WS /ws/pitwall` (reconnect backoff + graceful Demo Mode fallback), radio log, active plan, `briefing` / `tyres` / `strategy` / `coaching`, chat state, evals, debrief action |
| `frontend/src/components/PitWallPanel.jsx` | Tabbed panel: **Radio**, **Chat**, **Strategy**, **Coaching**, **Evals** |
| `frontend/src/components/PitWallRadioFeed.jsx` | Scrolling urgency-colored team radio cards (`INFO` / `ADVISORY` / `WARNING` / `CRITICAL`) |
| `frontend/src/components/PitWallChat.jsx` | Interactive Race Engineer chat (markdown message rendering, `evidence_used` chips, `Live AI` vs `Fallback` indicator, suggested quick prompts) |
| `frontend/src/components/PitWallStrategy.jsx` | Tyre health %, `P10 / P50 / P90` forward deg curve (SVG/canvas), cliff-lap marker, pit window bar, compound selector, crossover banner, undercut card, rejoin pos |
| `frontend/src/components/PitWallCoaching.jsx` | Corner delta cards with cause badge + advice + apex/exit delta; click highlights turn on `TrackMap` |
| `frontend/src/components/PitWallEvals.jsx` | Backtest accuracy scorecard (`POST /api/pitwall/validate`), post-race debrief button (`POST /api/pitwall/debrief`), historical runs (`GET /api/pitwall/evals`), model CV metrics (`GET /api/pitwall/model/metrics`) |

### Recommended Build Order (in Frontend Repo)
1. **`config.js` + `usePitWall.js`** (verify WS connect, `/status`, Demo Mode guard)
2. **`PitWallPanel.jsx` + `PitWallRadioFeed.jsx` + `PitWallChat.jsx`** (first visible end-to-end live Gemini experience!)
3. **`useTelemetry.js` driver sync + `StatusBar.jsx` plan badge + `TimingTower.jsx` pit/cliff pill**
4. **`PitWallStrategy.jsx` (`P10/P50/P90` curve + crossover banner)**
5. **`PitWallCoaching.jsx` + `TrackMap.jsx` corner highlights**
6. **`PitWallEvals.jsx` (validate + debrief + model metrics)**
7. **Archive/remove legacy `ml/` folder** (old model had negative `R²` on `22/23` circuits; replaced by cloud `v_20261219_145842` with `26/26` positive `R²`).
8. **Update `docs/INTERVIEW_QA_FRONTEND.md`** (note: already present in this repo, uncommitted — remember to commit alongside frontend changes!).

---

## 6. Quick Smoke-Test Commands (From Any Terminal)
```powershell
$base = "https://scittse-backend-60837534640.us-central1.run.app"
Invoke-RestMethod "$base/api/pitwall/status"
Invoke-RestMethod "$base/api/sessions/cached"
Invoke-RestMethod "$base/api/pitwall/rag?q=two%20compound%20dry%20race%20rule&k=2"
Invoke-RestMethod "$base/api/pitwall/model/metrics"
```
