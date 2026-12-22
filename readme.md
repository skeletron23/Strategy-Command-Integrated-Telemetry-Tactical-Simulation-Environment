# 🏎️ S.C.I.T.T.S.E. — Strategy Command Integrated Telemetry Tactical Simulation Environment

[![React 19](https://img.shields.io/badge/React-19-blue.svg)](https://react.dev/)
[![Vite 8](https://img.shields.io/badge/Vite-8-purple.svg)](https://vite.dev/)
[![Netlify](https://img.shields.io/badge/Netlify-Live-00C7B7.svg)](https://scittse.netlify.app/)

A real-time Formula 1 telemetry dashboard and AI Pit Wall Race Engineer ([https://scittse.netlify.app/](https://scittse.netlify.app/)). Connects via REST + dual WebSockets (`/ws/telemetry` and `/ws/pitwall`) to [Scittse-Backend](https://github.com/skeletron23/Scittse-Backend) on Google Cloud Run.

---

## Core Features
- **Dual-Layer HTML5 Canvas Track Map (`TrackMap.jsx`)**: Closed-loop circuit outline, corner markers, start/finish line, track-status flag coloring, pit-lane indicators, selected-driver trail, click-to-inspect, and corner-loss highlights driven by AI coaching.
- **Zero-Rerender Telemetry Inspector (`TelemetryPanel.jsx`)**: Imperative DOM-ref updates for speed ring, DRS status, 8-dot gear display, RPM, throttle/brake bars, longitudinal G-force, and a pause-safe scrolling Speed/Throttle/Brake trace.
- **Race Standings & Lap History (`TimingTower.jsx`, `LapTimingTable.jsx`)**: Live sorted timing tower (with tire compound/age, pit badges, and AI Pit Wall `BOX`/`CLIFF`/`WIN` alerts) plus per-driver lap timing deltas.
- **Race Control & Playback (`RaceLauncherModal.jsx`, `PlaybackBar.jsx`)**: Launch pre-baked GCS replays, local FastF1 sessions (when enabled on the backend), or live OpenF1 feeds with driver subset selection, pause/resume, playback speed (`0.5×–10×`), and lap seeking. Opens automatically after 6 seconds when no stream is active.
- **AI Pit Wall Race Engineer (`PitWallPanel.jsx`)**:
  - **Radio (`PitWallRadioFeed.jsx`)**: Proactive, urgency-coded team radio alerts (crossover, tyre cliff, SC/VSC, undercut, corner spikes) with confidence % and expandable tool evidence.
  - **Chat (`PitWallChat.jsx`)**: Interactive race engineer chat powered by LangGraph + Gemini 3.5 Flash-Lite with persistent Firestore threads, quick prompts, markdown rendering, and live/fallback indicators.
  - **Strategy (`PitWallStrategy.jsx`)**: Wet crossover banner, pit recommendation, 2-compound rule check, undercut viability, custom SVG `P10/P50/P90` degradation curve with pit window & cliff markers, and filterable simulated pit options.
  - **Coaching (`PitWallCoaching.jsx`)**: Corner-by-corner deltas vs. a selectable reference driver (apex/exit speeds, brake onset, throttle pickup, root causes). Click any corner card to highlight it on the track map.
  - **Evals (`PitWallEvals.jsx`)**: Production model CV scorecard, causal backtest runner (`POST /api/pitwall/validate`), post-race debrief generator indexed to RAG (`POST /api/pitwall/debrief`), historical Firestore eval runs, and direct Firestore Vector RAG search.

---

## Tech Stack
- **Frontend**: React 19, Vite 8, JavaScript (JSX), HTML5 Canvas 2D + SVG, CSS3
- **Backend (Separate Repo)**: [Scittse-Backend](https://github.com/skeletron23/Scittse-Backend) — FastAPI + dual WebSockets on Google Cloud Run + GCS replays
- **AI & ML (Backend-Hosted)**:
  - **Agent**: LangGraph 1.x + Gemini 3.5 Flash-Lite (`langchain-google-genai`), Firestore checkpointer, deterministic fallback
  - **RAG**: `text-embedding-005` (768-dim) + native Firestore Vector Search (`COSINE`)
  - **Tyre Model**: `v_20261219_145842` (pure-Python JSON XGBoost tree walker trained on 91 OpenF1 races; `26/26` positive-`R²` circuits, Stint GroupKFold `MAE = 0.326s`)

---

## Local Development & Netlify Deployment

```bash
cd frontend
npm install
npm run dev
```

### Environment Variables
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` (local dev) / `""` (prod) | Base URL of `Scittse-Backend`; WebSocket URLs (`ws://`/`wss://`) are derived automatically. |
| `VITE_TELEMETRY_WS_URL` | Derived from `VITE_API_BASE_URL` (`/ws/telemetry`) | Optional explicit telemetry WebSocket endpoint override. |
| `VITE_PITWALL_WS_URL` | Derived from `VITE_API_BASE_URL` (`/ws/pitwall`) | Optional explicit Pit Wall WebSocket endpoint override. |

When `VITE_API_BASE_URL` is unset in production, the app renders in **Backend Offline / Standby** mode and prompts to configure the backend. `netlify.toml` at the repository root builds `frontend/` into `frontend/dist` automatically.

---

## Documentation
- [docs/PIT_WALL_FRONTEND_HANDOFF.md](docs/PIT_WALL_FRONTEND_HANDOFF.md) — Production backend contracts, endpoints, and verified payload shapes.
- [PROJECT_LOGIC.json](PROJECT_LOGIC.json) — Machine-readable reference for architecture, data flow, components, and API contracts.
