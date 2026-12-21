# S.C.I.T.T.S.E. Frontend — Comprehensive Interview Q&A Master Doc

> **Living Document:** Updated as each Pit Wall UI phase is built. Every question is tagged:
> - **`[BUILT]`** — Live in the React/Vite repo and Netlify right now.
> - **`[PLANNED]`** — Mapped in `Scittse-Backend/docs/FRONTEND_PIT_WALL_INTEGRATION.md`.
> - **`[POSTMORTEM]`** — Real bug/limitation discovered and documented for future improvement.

---

## Table of Contents
1. [Elevator Pitch & Architecture (`[BUILT]`)](#1-elevator-pitch--architecture-built)
2. [React 20 Hz Performance: Refs, Pub-Sub & Zero Re-Renders (`[BUILT]`)](#2-react-20-hz-performance-refs-pub-sub--zero-re-renders-built)
3. [Dual-Canvas Track Map, HiDPI Scaling & Hit Testing (`[BUILT]`)](#3-dual-canvas-track-map-hidpi-scaling--hit-testing-built)
4. [Telemetry Panel, Live Trace Canvas & SVG Speed Arc (`[BUILT]`)](#4-telemetry-panel-live-trace-canvas--svg-speed-arc-built)
5. [WebSocket Lifecycle, Demo Fallback & Runtime Config (`[BUILT]`)](#5-websocket-lifecycle-demo-fallback--runtime-config-built)
6. [Standings, Lap History & Playback Controls (`[BUILT]`)](#6-standings-lap-history--playback-controls-built)
7. [Race Launcher Modal & Cloud Run Mode (`[BUILT]`)](#7-race-launcher-modal--cloud-run-mode-built)
8. [Legacy ML Folder Postmortem (`[POSTMORTEM]`)](#8-legacy-ml-folder-postmortem-postmortem)
9. [Pit Wall AI Race Engineer UI (`[BUILT]`)](#9-pit-wall-ai-race-engineer-ui-built)
10. [Deployment, CORS, Security & Accessibility](#10-deployment-cors-security--accessibility)

---

## 1. Elevator Pitch & Architecture (`[BUILT]`)

### Q1. Give a 60-second overview of the S.C.I.T.T.S.E. frontend. `[BUILT]`
**A:** It's a **React 19 + Vite 8** real-time Formula 1 telemetry dashboard hosted statically on **Netlify** (`https://scittse.netlify.app`). It connects to the FastAPI Cloud Run backend over REST and WebSockets (`WS /ws/telemetry`) to render 20+ cars simultaneously on a circuit canvas with live speed, RPM, gear, longitudinal G, throttle/brake traces, DRS status, flag banners, race standings, and lap history. The core engineering challenge was keeping **20 Hz telemetry silky smooth without choking React reconciliation**, solved via a hybrid **mutable-ref + pub-sub + imperative Canvas/DOM** architecture paired with throttled `4 Hz` React state for tables. It also includes a self-contained **Silverstone Demo Mode** fallback whenever the backend is unreachable or unconfigured.

### Q2. Walk through the component tree in `App.jsx`. `[BUILT]`
**A:** `App.jsx` calls the single orchestration hook `useTelemetry()` and renders:
- `StatusBar` — brand, event/year, track status flag pill (`GREEN`/`YELLOW`/`SC`/`VSC`/`RED`), mode indicator, lap counter, launcher trigger.
- `TelemetryPanel` — left-hand driver telemetry cards + live scrolling SPD/THR/BRK canvas trace.
- `.center-stage`: `TrackMap` (dual HTML5 canvas) + `PlaybackBar` (pause/resume, `0.5x–10x` speed, lap seek, stop).
- `.strategy-panel`: `TimingTower` (live standings, compound + `tyre_life` pill, click-to-select) + `LapTimingTable` (completed laps + lap-to-lap delta).
- `RaceLauncherModal` — source switcher (FastF1 Replay / OpenF1 Live / Demo), session picker, driver filter, start lap, speed.

### Q3. Why choose zero-dependency custom Canvas + SVG instead of Recharts/Chart.js? `[BUILT]`
**A:** Charting libraries wrap SVG/DOM updates with React state and animations, which struggle when updating 20 cars + a 120-sample live trace at 20 Hz. Custom HTML5 `<canvas>` rendering keeps draw calls lightweight, supports `devicePixelRatio` HiDPI sharpness, gives complete control over track geometry, trails, and click hit-testing, and keeps the Vite bundle minimal (`react` + `react-dom` are the only runtime dependencies in `package.json`!).

---

## 2. React 20 Hz Performance: Refs, Pub-Sub & Zero Re-Renders (`[BUILT]`)

### Q4. Why doesn't `useTelemetry.js` store incoming car frames in `useState`? `[BUILT]`
**A:** At 20 Hz × 20 cars = **400 telemetry updates/sec**, calling `setState` on every WebSocket message would trigger constant virtual-DOM diffing and re-render the entire dashboard (`TimingTower`, `LapTimingTable`, `StatusBar`, `TrackMap`, `TelemetryPanel`), causing GC spikes and dropped frames. Instead:
- **Hot path (`20 Hz`):** stored in mutable refs — `driversRef`, `trackPathsRef`, `sessionMetaRef`, `lapHistoryRef`, `driverLapTimestampsRef`.
- **Notification channel:** lightweight `renderListenersRef = new Set()` exposed via `subscribeRender(fn)`. Canvas/DOM subscribers update imperatively directly inside the callback with **zero React re-renders**.
- **Cold path (`4 Hz`):** `computeStandings()` runs on a `setInterval` every `STANDINGS_INTERVAL_MS = 250ms` to update React state (`standings`, `lapTimes`, `lap`) only for UI tables that actually need declarative rendering.

### Q5. Explain the `subscribeRender` pub-sub pattern and cleanup. `[BUILT]`
**A:** `subscribeRender(fn)` adds `fn` to a `Set` inside `renderListenersRef` and returns an unsubscribe closure (`() => renderListenersRef.current.delete(fn)`). Each consumer (`TrackMap`, `TelemetryPanel`) registers once in `useEffect` and calls the returned cleanup function on unmount to prevent memory leaks. `notifyRenderListeners()` wraps each listener call in `try/catch` so one faulty consumer can't break the others.

### Q6. Why keep `selectedDriverRef`, `modeRef`, and `flagsRef` alongside React state? `[BUILT]`
**A:** **Stale closure avoidance.** The WebSocket `onmessage`, `ResizeObserver`, and `subscribeRender` callbacks are registered once inside `useEffect` with stable dependencies so they don't tear down/recreate listeners on every render. Syncing state into refs via small `useEffect` hooks lets long-lived callbacks always read the latest `selectedDriver`, `mode`, or toggle flags (`showCorners`, `showLabels`, `showTrail`).

### Q7. Why does `useTelemetry` also track `sessionVersion` as state? `[BUILT]`
**A:** Because `sessionMetaRef.current` is mutable, updating it doesn't trigger effects in child components. Incrementing the tiny integer `sessionVersion` on `resetSessionState()` gives `TrackMap` and `TelemetryPanel` a cheap, explicit dependency to clear old trace buffers and redraw the static circuit canvas once per new race.

### Q8. How does `batch` message handling optimize WebSocket processing? `[BUILT]`
**A:** The backend bundles all 20 drivers' synchronized snapshot into a single `{"type": "batch", "items": [...]}` message every 50 ms. `ws.onmessage` processes all 20 items in a loop, sets `updated = true`, and calls `notifyRenderListeners()` **once per batch** instead of 20 times per tick!

---

## 3. Dual-Canvas Track Map, HiDPI Scaling & Hit Testing (`[BUILT]`)

### Q9. Why does `TrackMap.jsx` stack TWO `<canvas>` elements on top of each other? `[BUILT]`
**A:** Classic game-engine **dirty-layer separation**:
- **Bottom layer (`trackCanvasRef`):** Static track ribbon, center racing line, start/finish line, and numbered corner badges. Redrawn **only** when the window resizes, a new session loads, track status changes (yellow/SC/red tint), or the user toggles `Turns`.
- **Top layer (`carCanvasRef`):** Dynamic 20 Hz car dots, selected-driver glow/ring, pit-lane orange ring, trail polyline, and driver labels. Cleared and redrawn every tick without touching the expensive static track path!

### Q10. Why do you flip the Y coordinate in `toScreen(pt)` (`1.0 - pt.y`)? `[BUILT]`
**A:** FastF1/Cartesian telemetry coordinates have `+Y` pointing **up**, whereas HTML5 Canvas has `+Y` pointing **down**. Flipping `offsetY + (1.0 - pt.y) * maxDrawArea` renders every circuit in its true geographic orientation instead of mirrored upside down.

### Q11. How do you keep canvases crisp on Retina / HiDPI displays and responsive windows? `[BUILT]`
**A:** Inside `resizeCanvas()`:
1. Read `dpr = window.devicePixelRatio || 1`.
2. Measure CSS dimensions (`wrapper.clientWidth`, `wrapper.clientHeight`).
3. Set the canvas backing-buffer pixel dimensions to `cssW * dpr` and `cssH * dpr`, then call `ctx.setTransform(dpr, 0, 0, dpr, 0, 0)` so all drawing math stays in CSS pixels while rendering at native physical pixel sharpness.
4. Observe container resizes automatically with **`ResizeObserver`** (and call `ro.disconnect()` on unmount).

### Q12. How does clicking a car dot on the canvas work (`handleClick`)? `[BUILT]`
**A:** Screen-space Euclidean hit-testing:
1. Convert mouse event to canvas-local CSS coords using `carCanvas.getBoundingClientRect()`.
2. Project every car's current normalized `(x, y)` through `toScreen(data)`.
3. Track the closest driver within `CLICK_THRESHOLD_PX = 22` pixels (generous touch/mouse target compared to the `5.5px` visual dot radius).
4. Invoke `selectRef.current(closestDriver)`.

### Q13. Why sort `entries` so the selected driver renders last in `drawCars()`? `[BUILT]`
**A:** Painter's algorithm (z-order): drawing the selected driver last guarantees their cyan glow ring, dot, and label always appear **on top** of overlapping cars in pack racing or pit lane stacks.

### Q14. Why does `TrackMap` draw the track from `trackPathsRef` when `track_outline` is missing? `[BUILT]`
**A:** During live **OpenF1** sessions, the backend doesn't have a pre-baked static outline yet. Picking the longest driver trail in `trackPathsRef` and redrawing the static canvas every 10th car frame lets the circuit shape emerge organically as cars complete lap 1!

### Q15. How do you prevent redundant DOM mutations for the bottom location label? `[BUILT]`
**A:** Comparing `nextText !== lastLocTextRef.current` before writing `locationRef.current.textContent = nextText`. It avoids layout/paint invalidation when a driver stays on the same straight or turn for dozens of consecutive frames.

---

## 4. Telemetry Panel, Live Trace Canvas & SVG Speed Arc (`[BUILT]`)

### Q16. How does `TelemetryPanel.jsx` update speed, RPM, gear, throttle, brake, and G-force without React re-renders? `[BUILT]`
**A:** It stores refs to every DOM node (`speedTextRef`, `speedArcRef`, `rpmBarRef`, `throttleBarRef`, `brakeBarRef`, `gearDotsRef`, etc.) and updates `textContent`, `style.width`, `style.strokeDashoffset`, and `className` directly inside `renderDriver()`, gated by `data.timestamp === lastRenderedTsRef.current` so updates for *other* drivers don't trigger redundant redraws!

### Q17. Explain how the SVG Speed Arc works mathematically. `[BUILT]`
**A:** The circle radius is `r = 28`, so full circumference is `2 * π * 28 ≈ 175.93`. Using a 270° (3/4 circle) gauge gives visible arc length `131.95` (`strokeDasharray="131.95 175.93"`). Setting `strokeDashoffset = 131.95 * (1 - speedPct)` (where `speedPct = min(1, speed / 370)`) smoothly reveals the arc proportional to speed and shifts color across green/cyan/orange/red zones.

### Q18. Why gate `traceBufferRef.current.push(...)` with `!isPausedRef.current` and timestamp dedup? `[BUILT]`
**A:** When playback is paused or when the user switches away and another driver updates, pushing duplicate samples would flatten out the scrolling SPD/THR/BRK waveform (`TRACE_LEN = 120`). Checking `!isPausedRef.current && ts !== lastSampleTsRef.current` guarantees the trace only advances on genuinely new telemetry samples.

### Q19. Why use `window.devicePixelRatio` check before resizing `traceCanvas` inside `drawTrace`? `[BUILT]`
**A:** Assigning `canvas.width = ...` clears the bitmap and reallocates the backing store on every frame! Guarding with `if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr))` prevents unnecessary GPU/memory churn during 20 Hz updates.

---

## 5. WebSocket Lifecycle, Demo Fallback & Runtime Config (`[BUILT]`)

### Q20. How does `config.js` prevent broken localhost requests on Netlify? `[BUILT]`
**A:** It reads `VITE_API_BASE_URL` (trimmed, trailing slash stripped) and `VITE_TELEMETRY_WS_URL`. Only when running on `localhost`/`127.0.0.1`/`[::1]` does it default to `http://127.0.0.1:8000`. In production with no env var set, `HAS_BACKEND` is `false` so the app enters standalone **Demo Mode** cleanly without spamming failed `ws://127.0.0.1` console errors. When `VITE_API_BASE_URL` *is* set (`https://scittse-backend-60837534640.us-central1.run.app`), `deriveWsUrl` automatically upgrades `https://` → `wss://` and appends `/ws/telemetry`.

### Q21. How does Demo Mode simulate realistic telemetry with zero backend? `[BUILT]`
**A:** `SILVERSTONE_WAYPOINTS` defines `[x, y, speed, gear, turn]` checkpoints interpolated to `DEMO_FRAMES_PER_LAP = 600` points. `generateDemoFrame()` staggers 20 cars by `1.4s` gaps, computes speed-derived RPM, throttle, finite-difference brake pressure, longitudinal G-force, and DRS (`turn === 'Straight' && speed > 280`), ticking at 20 Hz (`DEMO_UPDATE_INTERVAL_MS = 50ms`) with full pause/speed/seek support using the exact same `processTelemetryFrame` pipeline as real replays!

### Q22. How does WebSocket reconnection work, and how do you prevent zombie timers on unmount? `[BUILT]`
**A:** `ws.onclose` and `catch` fall back gracefully to Demo Mode and schedule `setTimeout(connect, 3000)` unless `cancelled === true`. In the `useEffect` cleanup, it sets `cancelled = true`, stops the demo interval, clears `reconnectTimer.current`, and closes `wsRef.current` — avoiding duplicate sockets under React 19 `StrictMode` double-invocation!

### Q23. What subtle bug happens when `stream_state: "idle"` arrives right after connecting to Cloud Run? `[BUILT]`
**A:** When the backend just woke up (scale-to-zero), `state` is `"idle"` and zero telemetry frames are flowing yet. `useTelemetry` handles that explicitly: if `state === 'idle'`, demo isn't running, and `driversRef` is empty, it immediately launches Demo Mode so users never stare at a blank black track! As soon as a real frame arrives, it stops Demo Mode, clears demo refs, and switches seamlessly to `replay` mode.

---

## 6. Standings, Lap History & Playback Controls (`[BUILT]`)

### Q24. How does `computeStandings()` sort drivers and estimate gaps? `[BUILT]`
**A:** Primary sort is `(lap * 6000 + distance)` descending (so cars stay accurately ordered between timing loops, falling back to official `position` if cars are within 5 meters of each other). Gap to leader is approximated from `metersBehindLeader / max(45, speed_kmh / 3.6)`.
- *Honest known limitation:* Dividing distance gap by *instantaneous* speed slightly fluctuates when the trailing car is in a slow corner while the leader is on a straight! Using a rolling/reference average lap speed (or official backend timing intervals in Phase 4) makes gaps rock solid.

### Q25. Explain the dual source of lap times (`lap_complete` vs. `recordLapFromDelta`). `[BUILT]`
**A:** Official FastF1 `lap_complete` events supply exact FIA lap times, `s1`/`s2`/`s3`, `compound`, and `is_pb` (and overwrite any approximate entry for that lap number). `recordLapFromDelta` acts as a fallback for OpenF1/Demo streams by measuring `frameTimestamp` deltas when `newLap > prev.lap`, guarded by `15s <= dt <= 300s` to reject glitches. History is capped at the last `40` laps (`.slice(-40)`) to bound memory.

### Q26. Why does `selectDriver` toggle off when clicking the already-selected driver? `[BUILT]`
**A:** `const next = prev === driverNum ? null : driverNum;` — gives an intuitive one-click deselect UX in both `TimingTower` and `TrackMap`, falling back to displaying the leader's lap history when nobody is explicitly pinned.

### Q27. Why does `PlaybackBar` hide pause, speed, and seek controls in `live` mode? `[BUILT]`
**A:** Live OpenF1 streams cannot be scrubbed backward or fast-forwarded beyond real time, so hiding non-applicable controls prevents dead/misleading UI states.

---

## 7. Race Launcher Modal & Cloud Run Mode (`[BUILT]`)

### Q28. How does `RaceLauncherModal.jsx` adapt when Cloud Run runs without FastF1 (`fastf1_enabled: false`)? `[BUILT]`
**A:** On open, it calls `GET /api/sessions/cached`, inspects `data.fastf1_enabled`, and hides the live schedule Season/Event dropdowns when `false` — rendering only the instant GCS-backed compact replays as clickable chips (`cached-chips`).

### Q29. What UX limitation did we discover for when Phase 1 adds all 154 races (2020–2026)? `[POSTMORTEM]`
**A:** Two concrete findings from inspecting `RaceLauncherModal.jsx`:
1. `const YEARS = [2026, 2025, 2024, 2023, 2022, 2021]` is missing **`2020`**.
2. Rendering **154 flat `.cached-chip` buttons** will crowd the modal. Planned fix: add a **Season filter dropdown (`2020–2026`) + track search box** inside the modal.

### Q30. Why does `RaceLauncherModal` use `selectionRef` inside the `/api/sessions/cached` `useEffect`? `[BUILT]`
**A:** So the effect only re-runs when `[isOpen, backendConnected]` change — not every time the user picks a different year/track — while still reading the current selection to highlight a matching cached chip.

---

## 8. Legacy ML Folder Postmortem (`[POSTMORTEM]`)

### Q31. Why was the legacy `ml/` folder in the frontend repo removed? `[POSTMORTEM]`
**A:** Auditing `ml/models/tire_model_metrics.json` revealed classic target leakage / wrong-target modeling:
- Target was raw `FuelCorrectedLapTime`, so `CircuitEncoded` had importance **`22,670`** while `TyreLife` was only **`20.1`**!
- Global `R² = 0.885` looked impressive only because circuits differ by ~38 seconds in lap length — **per-circuit `R²` was negative on 22 of 23 tracks** (Belgian `-50.89`, Japanese `-34.01`, Canadian `-30.02`).
- In addition, training locally violated the cloud-only compute goal. It has been replaced by the Cloud Run Jobs / Vertex AI model (`v_20261219_145842`, trained on 91 OpenF1 races, `26/26` positive-`R²` circuits, Stint GroupKFold `MAE = 0.326s`, `R² = 0.6778`, pure-Python JSON runtime walker).

---

## 9. Pit Wall AI Race Engineer UI (`[BUILT]`)

### Q32. How did you add the AI Pit Wall panel without hurting 20 Hz telemetry performance? `[BUILT]`
**A:** Built a completely separate **`usePitWall.js`** hook connected to a **separate WebSocket (`WS /ws/pitwall`)** and `/api/pitwall/*` REST endpoints. High-frequency telemetry stays isolated inside `useTelemetry.js`'s refs while low-frequency AI radio transmissions (`pitwall_radio`, `pitwall_update`, `pitwall_plan_change`) and briefings update standard React state inside `PitWallPanel.jsx`.

### Q33. How do the new Pit Wall components integrate cleanly with existing views? `[BUILT]`
**A:** Minimal surgical props:
- `TrackMap.jsx`: accepts `highlightedCorner` + `cornerDeltas` → clicking a time-loss corner inside `PitWallCoaching` highlights that turn on the circuit map with its time delta badge!
- `TimingTower.jsx`: accepts `tyreAlerts` → renders compact `BOX` / `CLIFF` / `WIN` indicator badges beside `.tyre-pill`.
- `StatusBar.jsx`: displays the active `PLAN A / B / C` pill and AI Pit Wall WS connection dot.
- `PitWallPanel.jsx`: 5 tabs — **Radio**, **Chat** (safe markdown renderer + `evidence_used` chips + `Live AI`/`Fallback` badge), **Strategy** (`P10/P50/P90` SVG degradation curve + crossover banner + undercut card), **Coaching** (corner deltas + reference driver selector), and **Evals** (model CV metrics, causal backtest, post-race debrief → RAG, Firestore Vector RAG search).

### Q34. How does `usePitWall.js` behave in Netlify Demo Mode (no backend)? `[BUILT]`
**A:** Checks `HAS_BACKEND` from `config.js`; when false, it skips `WS /ws/pitwall` and REST calls and renders a clean *"Demo Mode Active — Connect a backend via `VITE_API_BASE_URL`"* empty state rather than firing doomed WebSocket reconnect loops.

### Q35. How do you prevent stale chat/radio messages when switching drivers mid-replay? `[BUILT]`
**A:** When `selectedDriver` changes: `useTelemetry.js` fires best-effort `POST /api/pitwall/driver`, `usePitWall.js` aborts any in-flight `/api/pitwall/briefing` fetch via `AbortController`, clears any stale corner highlight, and isolates chat history per `${sessionKey}:${driver}` thread key.

---

## 10. Deployment, CORS, Security & Accessibility

### Q36. How do you verify Netlify is actually wired to Cloud Run in production? `[BUILT]`
**A:** Two checks we ran live:
1. Fetch `https://scittse.netlify.app/`, parse the built JS bundle (`/assets/index-*.js`), and confirm Vite baked in `https://scittse-backend-60837534640.us-central1.run.app` (remember Vite `VITE_*` vars are **build-time** — changing them requires a Netlify redeploy!).
2. Request `/api/health` with `Origin: https://scittse.netlify.app` and verify `Access-Control-Allow-Origin: https://scittse.netlify.app`.

### Q37. Why must you NEVER put GCP API keys or Gemini keys in `VITE_*` frontend env vars? `[BUILT]`
**A:** Everything prefixed with `VITE_` is embedded in plain text inside the public browser JS bundle. All Vertex AI, Firestore, BigQuery, and GCS calls stay strictly inside Cloud Run behind IAM authentication.

### Q38. What accessibility improvements would you prioritize for the dashboard? `[PLANNED]`
**A:**
- Keyboard-navigable driver selection (already uses semantic `<button type="button">` in `TimingTower`!) and `Escape` key handler to close `RaceLauncherModal`.
- `aria-live="polite"` / `"assertive"` announcements for `WARNING`/`CRITICAL` F1 radio calls (e.g., `BOX THIS LAP`, `SAFETY CAR`).
- Don't rely solely on color for compound/flag/delta status (already partially solved with letter badges `S/M/H/I/W` and text labels `GREEN FLAG`/`DRS OPEN`).

### Q39. How would you test the frontend thoroughly? `[PLANNED]`
**A:**
- **Unit tests (Vitest + React Testing Library):** `computeStandings` sorting & gap edge cases, `config.js` URL derivation, `formatLapTime`, `RaceLauncherModal` Cloud Run mode vs Demo mode, `usePitWall` driver-switch `AbortController`.
- **Visual/E2E (Playwright):** Connect to mock WS server emitting `session_init` + `batch` + `pitwall_radio`, verify car dots render, click hit-testing selects driver, `PitWallCoaching` highlights a corner on `TrackMap`, and zero React warnings/errors in console.

---

## Update Log
- **2026-12-21:** Implemented full Pit Wall AI Race Engineer integration (`config.js`, `usePitWall.js`, `PitWallPanel.jsx`, `PitWallRadioFeed.jsx`, `PitWallChat.jsx`, `PitWallStrategy.jsx`, `PitWallCoaching.jsx`, `PitWallEvals.jsx`, `MarkdownText.jsx`), wired `TrackMap` corner highlights, `TimingTower` `BOX`/`CLIFF`/`WIN` badges, `StatusBar` plan pill & WS indicator, documented `netlify.toml` env vars, and removed tracked legacy `ml/*.py` scripts.
- **2026-12-19:** Initial master edition covering all `[BUILT]` React/Vite/Canvas/WS/Demo code (`config.js`, `useTelemetry.js`, `App.jsx`, `TrackMap.jsx`, `TelemetryPanel.jsx`, `TimingTower.jsx`, `LapTimingTable.jsx`, `PlaybackBar.jsx`, `StatusBar.jsx`, `RaceLauncherModal.jsx`), Netlify↔Cloud Run verification, `[POSTMORTEM]` legacy `ml/` audit & 154-race modal note, and `[PLANNED]` Pit Wall UI integration.
