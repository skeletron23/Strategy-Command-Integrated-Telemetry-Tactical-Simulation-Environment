# 🏎️ S.C.I.T.T.S.E. — Strategy Command Integrated Telemetry Tactical Simulation Environment

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![React](https://img.shields.io/badge/React-18-blue.svg)](https://reactjs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![Redis](https://img.shields.io/badge/Redis-Pub%2FSub-red.svg)](https://redis.io/)

A real-time Formula 1 telemetry visualization dashboard. Ingests live or historical session data, streams **all 20 drivers** via binary WebSockets, and renders a multi-driver track map with click-to-inspect telemetry gauges — all at 60 FPS on the HTML5 Canvas.

---

## 🧠 System Architecture

The pipeline is fully decoupled:

```
Data Source → Ingestion → Redis Pub/Sub → FastAPI Gateway → WebSocket → React Canvas UI
              (FastF1 or     (MsgPack)                    (JSON)
              OpenF1 WS)
```

**Pluggable Data Sources** — `FastF1` replays cached historical sessions; `OpenF1` subscribes to the live race WebSocket. Both emit identical payloads so the rest of the stack never knows which source is active. Switch by setting a single environment variable.

**Multi-Driver K-Way Merge** — When replaying from FastF1, all 20 drivers' telemetry streams are interleaved in timestamp order via a min-heap, producing natural race-like interleaving.

**Data Bus** — Redis Pub/Sub carries MsgPack-packed frames at the original recording cadence (~5-10 Hz per driver, ~100-200 Hz aggregate).

**Gateway** — FastAPI WebSocket server subscribes to Redis and forwards frames to the browser as JSON.

**Frontend** — React / Vite SPA with two layered HTML5 Canvas elements:
- **Static layer** — track outline drawn once, redrawn only on resize or new data.
- **Dynamic layer** — 20 driver dots cleared and redrawn every frame with smooth lerp interpolation.

**Demo Mode** — If the backend is unreachable, the frontend falls back to a self-contained demo. 20 simulated drivers circulate Silverstone with per-driver phase offsets, distinct colours, and realistic telemetry — no backend required.

**Click-to-Inspect** — Click any driver dot on the track map to select them. The Telemetry Panel shows that driver's live gauges (speed, RPM, gear, throttle, brake, G-force). Click again to deselect.

---

## 🚀 Core Features

- **20-Driver Track Map** — All drivers rendered simultaneously with team colours, abbreviation labels, and smooth lerp interpolation.
- **Click-to-Inspect Telemetry** — Select any driver on the map to view their live gauges. Toggle to deselect.
- **Dual Data Source** — FastF1 replay for historical sessions, OpenF1 WebSocket for live race weekends. Zero frontend changes between sources.
- **K-Way Merge Replay** — Multi-driver FastF1 frames interleaved by timestamp in real-time (min-heap merge).
- **Canvas Rendering** — Two-layer canvas architecture: static track outline + dynamic driver dots. No DOM thrash.
- **Virtual Brake Sensor** — Drag-subtracted, per-session calibrated, moving-average smoothed brake pressure from binary FastF1 brake data.
- **Bandwidth-Efficient** — MsgPack binary serialization reduces payload size ~40% vs. JSON on the Redis bus.
- **Resilient Demo Mode** — Frontend runs standalone with 20 simulated Silverstone drivers when no backend is connected.

---

## 🛠️ Tech Stack

| Domain | Technology |
| :--- | :--- |
| **Frontend** | React 18, Vite, JavaScript (JSX), HTML5 Canvas API, CSS3 |
| **Backend API** | Python, FastAPI, Uvicorn, WebSockets |
| **Data Engine** | Redis (Docker), FastF1, MsgPack, Pandas |
| **Live Data** | OpenF1 WebSocket API |
| **ML (optional)** | Scikit-learn, XGBoost |

---

## 📁 Project Structure

```text
scittse/
├── backend/
│   ├── ingestion.py               # Unified entry point — source factory + Redis publish
│   ├── main.py                    # FastAPI WebSocket gateway
│   └── sources/                   # Pluggable telemetry sources
│       ├── base.py                # Abstract TelemetrySource contract + helpers
│       ├── fastf1_replay.py       # FastF1 multi-driver replay with k-way merge
│       ├── openf1_live.py         # OpenF1 live WebSocket subscriber
│       ├── circuit_bounds.json    # Pre-computed circuit coordinate bounds
│       ├── circuit_corners.json   # Pre-computed corner distance lookups
│       └── generate_circuit_data.py
├── frontend/
│   └── src/
│       ├── App.jsx                # Root component — wires hooks to UI
│       ├── main.jsx               # React entry point
│       ├── index.css              # Global styles
│       ├── hooks/
│       │   ├── useTelemetry.js    # WebSocket client, multi-driver state, demo mode
│       │   └── useInference.js    # ML inference WebSocket + demo projection
│       └── components/
│           ├── TrackMap.jsx       # 20-driver track map (dual-canvas)
│           ├── TelemetryPanel.jsx # Per-driver gauges (conditional on selection)
│           ├── StatusBar.jsx      # Connection status + lap counter
│           ├── StintProjection.jsx # Tire degradation projection chart
│           └── LapTimingTable.jsx  # Lap time history table
├── ml/
│   ├── inference.py               # ML inference service (FastAPI)
│   ├── stint_context.py           # Stint context builder
│   ├── train_tire_model.py        # Model training script
│   ├── dataset_builder.py         # Data preparation
│   └── models/                    # XGBoost tire degradation predictors
├── docker-compose.yml             # Infrastructure (Redis)
├── run_ingestion.bat              # Windows quick-launch for ingestion
├── run_backend.bat                # Windows quick-launch for gateway
└── README.md
```

---

## 🏁 Getting Started

### Prerequisites

- Docker & Docker Compose (for Redis)
- Python 3.11+ (Virtual Environment highly recommended)
- Node.js v18+ & npm

### 1. Infrastructure Setup

```bash
# Start the Redis message broker
docker-compose up -d
```

### 2. Environment Setup

```bash
# Create and activate virtual environment (in project root)
python -m venv venv
# On Windows: venv\Scripts\activate
# On Unix: source venv/bin/activate
pip install -r requirements.txt
```

### 3. (Optional) Start the ML Inference Service

```bash
cd ml
python inference.py
```

### 4. Start the Backend Gateway

On Windows:
```bash
.\run_backend.bat
```
Or manually:
```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 5. Start Data Ingestion

Two data sources are supported — **FastF1 replay** (local cache, historical sessions) and **OpenF1 live** (real-time race data).

#### Option A: FastF1 Replay (default)

Replay a historical session from a local FastF1 cache. All 20 drivers are streamed by default.

```bash
# All 20 drivers (default — driver flag is optional)
python backend/ingestion.py --year 2024 --track Silverstone --session R

# Single driver
python backend/ingestion.py --year 2024 --track Silverstone --session R --driver 4

# Subset of drivers
python backend/ingestion.py --year 2024 --track Silverstone --session R --driver 1,4,44,16,11
```

Windows batch file (driver is optional — defaults to all):
```bash
# All 20 drivers
.\run_ingestion.bat 2024 Silverstone R

# Single driver
.\run_ingestion.bat 2024 Silverstone R 4

# Subset of drivers
.\run_ingestion.bat 2024 Silverstone R "1,4,44,16,11"
```

#### Option B: OpenF1 Live

Subscribe to real-time race telemetry from the OpenF1 WebSocket feed. All drivers are streamed automatically — no CLI arguments needed.

```bash
# Set the environment variable and run
set DATA_SOURCE=openf1
python backend/ingestion.py
```

### 6. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

---

## ⚡ Quick Bootup (After Initial Setup)

Once you've completed the initial setup above, use these commands to start the system for subsequent runs:

### Terminal 1: Infrastructure
```bash
docker-compose up -d
```

### Terminal 2: Backend Gateway (Windows)
```bash
.\run_backend.bat
```
Or manually:
```bash
cd backend
uvicorn main:app --reload --port 8000
```

### Terminal 3: Frontend
```bash
cd frontend
npm run dev
```

### Terminal 4: Data Ingestion (Windows)

**FastF1 Replay — all 20 drivers:**
```bash
.\run_ingestion.bat 2024 Silverstone R
```
**FastF1 Replay — single driver (e.g. Lando Norris):**
```bash
.\run_ingestion.bat 2024 Silverstone R 4
```
**Or manually:**
```bash
# All 20 drivers
python backend/ingestion.py --year 2024 --track Silverstone --session R

# Single driver
python backend/ingestion.py --year 2024 --track Silverstone --session R --driver 4
```

**OpenF1 Live — real-time race feed:**
```bash
set DATA_SOURCE=openf1
python backend/ingestion.py
```

> **Note:** The FastF1 replay streams all 20 drivers by default. Filter with `--driver <num>` or `--driver "1,4,44"`. OpenF1 live streams all drivers automatically. The frontend demo mode runs standalone when no backend is connected — no Redis, Python, or ingestion required.

### (Optional) Terminal 5: ML Inference Service
```bash
cd ml
python inference.py
```