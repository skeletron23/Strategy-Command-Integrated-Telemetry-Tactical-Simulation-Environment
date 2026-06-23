import json
import queue
import threading
import time
from pathlib import Path

from websocket import create_connection

from backend.sources.base import (
    TelemetrySource,
    get_current_turn,
    normalise_coords,
)

# OpenF1 WebSocket endpoint
DEFAULT_WS_URL = "wss://api.openf1.org/v1/ws"

# Paths to pre-computed lookup files (co-located with this source)
_HERE = Path(__file__).resolve().parent
_BOUNDS_PATH = _HERE / "circuit_bounds.json"
_CORNERS_PATH = _HERE / "circuit_corners.json"


class OpenF1LiveSource(TelemetrySource):
    """Live telemetry source backed by the OpenF1 WebSocket feed.

    Subscribes to car_data, position, and lap_count streams and merges them
    per driver.  Coordinates are normalised using pre-computed circuit bounds
    from ``circuit_bounds.json``; turn detection uses ``circuit_corners.json``.

    Parameters
    ----------
    ws_url : str
        OpenF1 WebSocket endpoint (defaults to production).
    driver_number : int or None
        If set, only frames for this driver are yielded.  When ``None``
        (the default) all drivers are streamed.
    """

    def __init__(self, ws_url: str = DEFAULT_WS_URL):
        self.ws_url = ws_url
        self._bounds: dict[str, dict] = {}
        self._corners: dict[str, list[dict]] = {}

        # Per-driver state for g_force computation
        self._prev_speed: dict[int, float] = {}
        self._prev_time: dict[int, float] = {}

        # Latest merged state per driver
        self._car_state: dict[int, dict] = {}

        # Circuit name — detected from the first position tick
        self._circuit: str | None = None
        self._circuit_resolved = False

        # Load pre-computed lookup data
        self._load_lookups()

    @property
    def source_name(self) -> str:
        return "OpenF1 Live"

    # ------------------------------------------------------------------
    # frames() — synchronous generator, driven by a background thread
    # ------------------------------------------------------------------

    def frames(self):
        """Yield telemetry frames as they arrive from the OpenF1 WebSocket."""
        frame_queue: queue.Queue = queue.Queue(maxsize=2048)
        stop_event = threading.Event()

        def _run_ws():
            """Background thread: read from OpenF1 WS, push frames into queue."""
            try:
                ws = create_connection(self.ws_url, timeout=10)
                ws.send(json.dumps({"subscribe": ["car_data", "position", "lap_count"]}))
                print(f"[WS] Connected to OpenF1: {self.ws_url}")
                print("   Subscribed to: car_data, position, lap_count")

                while not stop_event.is_set():
                    try:
                        ws.settimeout(0.5)
                        raw = ws.recv()
                    except Exception:
                        continue  # timeout on idle connection is fine

                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    frame = self._process_message(msg)
                    if frame is not None:
                        try:
                            frame_queue.put(frame, timeout=1)
                        except queue.Full:
                            pass  # drop frame if consumer is too slow

            except Exception as e:
                print(f"[ERR] OpenF1 WebSocket error: {e}")
            finally:
                stop_event.set()
                try:
                    frame_queue.put(None, timeout=1)
                except queue.Full:
                    pass

        thread = threading.Thread(target=_run_ws, daemon=True)
        thread.start()

        # Yield frames from the queue
        while True:
            try:
                frame = frame_queue.get(timeout=1)
            except queue.Empty:
                if stop_event.is_set():
                    break
                continue

            if frame is None:
                break
            yield frame

        thread.join(timeout=2)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_lookups(self):
        """Load circuit_bounds.json and circuit_corners.json from disk."""
        if _BOUNDS_PATH.exists():
            self._bounds = json.loads(_BOUNDS_PATH.read_text())
            print(f"[MAP]  Loaded bounds for {len(self._bounds)} circuit(s)")
        else:
            print(f"[WARN]  No circuit_bounds.json found at {_BOUNDS_PATH}")

        if _CORNERS_PATH.exists():
            self._corners = json.loads(_CORNERS_PATH.read_text())
            print(f"[CORNER] Loaded corners for {len(self._corners)} circuit(s)")
        else:
            print(f"[WARN]  No circuit_corners.json found at {_CORNERS_PATH}")

    def _resolve_circuit(self, driver_state: dict) -> str | None:
        """Heuristic: guess circuit from track dimensions.

        Compares the first-seen position against each known circuit's bounds
        and returns the best-matching circuit name.  Falls back to adaptive
        accumulation if no match is found.
        """
        x = driver_state.get("x")
        y = driver_state.get("y")
        if x is None or y is None:
            return None

        for name, b in self._bounds.items():
            if b["min_x"] <= x <= b["max_x"] and b["min_y"] <= y <= b["max_y"]:
                return name
        return None

    def _process_message(self, msg: dict) -> dict | None:
        """Route an incoming WebSocket message by type and merge driver state."""
        msg_type = msg.get("type", "")

        if msg_type == "car_data":
            return self._on_car_data(msg)
        elif msg_type == "position":
            self._on_position(msg)
        elif msg_type == "lap_count":
            self._on_lap_count(msg)

        return None  # Only emit a frame when car_data arrives

    def _on_car_data(self, msg: dict) -> dict | None:
        """Build and return a frame from incoming car_data."""
        driver = msg.get("driver_number")
        if driver is None:
            return None

        # Update car-specific state
        state = self._car_state.setdefault(driver, {})
        state["rpm"] = msg.get("rpm", 0)
        state["speed"] = msg.get("speed", 0)  # km/h, already int
        state["gear"] = msg.get("n_gear", 0)
        state["throttle"] = msg.get("throttle", 0)
        state["brake"] = msg.get("brake", 0)  # binary: 0 or 100
        state["drs"] = msg.get("drs", 0)

        # Timestamp for g_force computation
        now = time.time()
        prev_speed = self._prev_speed.get(driver)
        prev_time = self._prev_time.get(driver)
        g_force = 0.0

        if prev_speed is not None and prev_time is not None:
            dt = now - prev_time
            if dt > 0 and dt < 1.0:  # sanity cap
                current_speed_ms = state["speed"] / 3.6
                prev_speed_ms = prev_speed / 3.6
                accel_ms2 = (current_speed_ms - prev_speed_ms) / dt
                g_force = accel_ms2 / 9.81

        self._prev_speed[driver] = state["speed"]
        self._prev_time[driver] = now

        # ── Circuit resolution (lazy, once) ──
        if not self._circuit_resolved and state.get("x") is not None:
            candidate = self._resolve_circuit(state)
            if candidate:
                self._circuit = candidate
                self._circuit_resolved = True
                print(f"[CIRCUIT] Detected circuit: {self._circuit}")
            elif state.get("x") is not None:
                # Adaptive: accumulate bounds as we go
                self._circuit_resolved = True  # mark resolved to skip this path
                self._adaptive_bounds = {
                    "min_x": state.get("x", 0),
                    "max_x": state.get("x", 0),
                    "min_y": state.get("y", 0),
                    "max_y": state.get("y", 0),
                }
                self._circuit = "__adaptive__"
                print("[WARN]  Circuit not found in lookup — using adaptive bounds")

        # ── Coordinate normalisation ──
        raw_x = state.get("x", 0)
        raw_y = state.get("y", 0)
        bounds = self._get_bounds()
        norm_x, norm_y = normalise_coords(raw_x, raw_y, bounds)

        # ── Turn detection ──
        car_distance = state.get("distance", 0)
        corners = self._corners.get(self._circuit or "")
        turn = get_current_turn(car_distance, corners)

        return {
            "rpm": int(state.get("rpm", 0)),
            "speed": int(state.get("speed", 0)),
            "gear": int(state.get("gear", 0)),
            "throttle": int(state.get("throttle", 0)),
            "brake": int(state.get("brake", 0)),  # binary×100 — already 0 or 100 from OpenF1
            "g_force": round(g_force, 2),
            "x": norm_x,
            "y": norm_y,
            "lap": int(state.get("lap", 1)),
            "turn": turn,
        }

    def _on_position(self, msg: dict):
        """Merge position data into per-driver state."""
        driver = msg.get("driver_number")
        if driver is None:
            return
        state = self._car_state.setdefault(driver, {})
        state["x"] = msg.get("x", 0)
        state["y"] = msg.get("y", 0)
        state["date"] = msg.get("date", "")

    def _on_lap_count(self, msg: dict):
        """Merge lap count into per-driver state."""
        driver = msg.get("driver_number")
        if driver is None:
            return
        state = self._car_state.setdefault(driver, {})
        state["lap"] = msg.get("current_lap", 1)

    def _get_bounds(self) -> dict:
        """Return the bounds dict for the current circuit."""
        if self._circuit and self._circuit in self._bounds:
            return self._bounds[self._circuit]
        if self._circuit == "__adaptive__" and hasattr(self, "_adaptive_bounds"):
            return self._adaptive_bounds
        # Default: unit square
        return {"min_x": 0, "max_x": 1, "min_y": 0, "max_y": 1}