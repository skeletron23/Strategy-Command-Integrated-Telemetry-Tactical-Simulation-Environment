# 🏎️ S.C.I.T.T.S.E. — Strategy Command Integrated Telemetry Tactical Simulation Environment

[![React 19](https://img.shields.io/badge/React-19-blue.svg)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8-purple.svg)](https://vite.dev/)
[![Netlify](https://img.shields.io/badge/Netlify-Live-00C7B7.svg)](https://scittse.netlify.app/)

A real-time Formula 1 telemetry visualization dashboard ([https://scittse.netlify.app/](https://scittse.netlify.app/)). Connects via REST + WebSockets to [Scittse-Backend](https://github.com/skeletron23/Scittse-Backend) or runs standalone in **Silverstone Demo Mode** when no backend is configured.

---

## Core Features
- **Dual-Layer HTML5 Canvas Track Map (`TrackMap.jsx`)**: Closed-loop circuit outline, corner markers, start/finish line, track-status flag coloring, pit indicators, fading trails, and 60 FPS smoothed multi-driver interpolation with click-to-inspect.
- **60 FPS Telemetry Inspector (`TelemetryPanel.jsx`)**: Speed ring, DRS status badge, gear indicator, RPM, throttle/brake bars, longitudinal G-force, and live scrolling Speed/Throttle/Brake trace.
- **Race Standings & Lap History (`TimingTower.jsx`, `LapTimingTable.jsx`)**: Live sorted 20-driver timing tower (with tire compound/age and pit badges) and per-driver lap timing deltas.
- **Race Control & Playback (`RaceLauncherModal.jsx`, `PlaybackBar.jsx`)**: Select pre-baked/cached races, live OpenF1 feeds, or driver subsets; pause/resume, adjust playback speed (`0.5×–10×`), and jump to any lap.
- **Standalone Demo Mode**: Runs 20 simulated drivers at Silverstone completely in-browser when `VITE_API_BASE_URL` is unset.

---

## Tech Stack
- **Frontend**: React 19, Vite, JavaScript (JSX), HTML5 Canvas API, CSS3
- **Backend (Separate Repo)**: [Scittse-Backend](https://github.com/skeletron23/Scittse-Backend) (FastAPI + WebSockets on Google Cloud Run + GCS)
- **ML Pipeline (Sidetracked for Future Re-Integration)**: `ml/` (XGBoost tire degradation model & `StintContext`)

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
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` (local dev) / `""` (prod) | Base URL of `Scittse-Backend`; WebSocket URL (`ws://`/`wss://`) is derived automatically. |
| `VITE_TELEMETRY_WS_URL` | Derived from `VITE_API_BASE_URL` | Optional explicit WebSocket endpoint override. |

`netlify.toml` at the repository root builds `frontend/` into `frontend/dist` automatically.
