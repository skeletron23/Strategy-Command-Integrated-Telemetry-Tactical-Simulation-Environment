import heapq
import math
import os
import time

import fastf1

from backend.sources.base import TelemetrySource, safe_cast, get_current_turn


# ── Team colour palette ──
TEAM_COLOURS: dict[str, str] = {
    "Red Bull Racing":  "#3671c6",
    "McLaren":          "#ff8700",
    "Ferrari":          "#e8002d",
    "Mercedes":         "#27f4d2",
    "Aston Martin":     "#229971",
    "Alpine":           "#0993cc",
    "Williams":         "#00a3e0",
    "Racing Bulls":     "#6692ff",
    "Kick Sauber":      "#52e252",
    "Haas F1 Team":     "#b6babd",
}

FALLBACK_COLOURS = [
    "#e10600", "#ff8700", "#f7e300", "#00e676", "#00d4ff",
    "#2979ff", "#651fff", "#ff00ff", "#ff1744", "#ff6d00",
    "#aeea00", "#00e5ff", "#448aff", "#ea80fc", "#ff5252",
    "#e040fb", "#69f0ae", "#40c4ff", "#b2ff59", "#ff4081",
]


def _driver_colour(driver_num: int, team_name: str | None) -> str:
    if team_name and team_name in TEAM_COLOURS:
        return TEAM_COLOURS[team_name]
    idx = (int(driver_num) - 1) % len(FALLBACK_COLOURS)
    return FALLBACK_COLOURS[idx]


class FastF1ReplaySource(TelemetrySource):
    """Replay historical F1 session telemetry from a local FastF1 cache.

    Supports ``"all"``, a single driver number, or a comma-separated list.
    Frames are interleaved in timestamp order via a k-way merge.
    """

    def __init__(self, year: int, track: str, session_type: str, driver: str):
        self.year = year
        self.track = track
        self.session_type = session_type
        self.driver = driver

    @property
    def source_name(self) -> str:
        return f"FastF1 Replay ({self.year} {self.track}, Drivers: {self.driver})"

    # ----------------------------------------------------------------
    # frames()
    # ----------------------------------------------------------------

    def frames(self):
        session, corners, driver_nums, driver_info_map = self._load()
        if not driver_nums:
            return

        # ── Build per-driver telemetry iterators ──
        streams: list[dict] = []
        for dnum in driver_nums:
            try:
                laps = session.laps.pick_drivers(str(dnum))
            except Exception:
                continue
            if laps.empty:
                continue

            telemetry = laps.get_telemetry()
            if telemetry.empty:
                continue

            # Per-driver brake calibration
            d_max_mech_g = _calibrate_brake(telemetry)
            norm = _normalisation_params(telemetry)

            info = driver_info_map.get(int(dnum), None)
            team = info.get("TeamName", None) if info is not None else None
            colour = _driver_colour(int(dnum), team)
            abbrev = info.get("Abbreviation", str(dnum)) if info is not None else str(dnum)

            it = telemetry.iterrows()
            streams.append({
                "it": it,
                "driver_num": int(dnum),
                "colour": colour,
                "abbreviation": abbrev,
                "max_mech_g": d_max_mech_g,
                "norm": norm,
                "corners": corners,
                "brake_history": [],
                "prev_speed_ms": None,
                "prev_time": None,
            })

        if not streams:
            return

        # ── K-way merge by timestamp ──
        heap: list[tuple[float, int, object, int]] = []
        for idx, s in enumerate(streams):
            try:
                _i, row = next(s["it"])
            except StopIteration:
                continue
            heapq.heappush(heap, (_timestamp(row), idx, row, _i))

        prev_emit_ts = None
        last_real = time.time()

        while heap:
            ts, idx, row, _i = heapq.heappop(heap)
            s = streams[idx]

            # Push next from same stream
            try:
                ni, nr = next(s["it"])
                heapq.heappush(heap, (_timestamp(nr), idx, nr, ni))
            except StopIteration:
                pass

            frame = _build_frame(row, s)
            if frame is None:
                continue

            # ── Realtime pacing ──
            if prev_emit_ts is not None:
                elapsed = ts - prev_emit_ts
                now = time.time()
                sleep_dur = elapsed - (now - last_real)
                if sleep_dur > 0:
                    time.sleep(min(sleep_dur, 0.2))
            last_real = time.time()
            prev_emit_ts = ts

            yield frame

    # ----------------------------------------------------------------
    # _load()
    # ----------------------------------------------------------------

    def _load(self):
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        cache_dir = os.path.join(project_root, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        fastf1.Cache.enable_cache(cache_dir)

        session = fastf1.get_session(self.year, self.track, self.session_type)
        session.load(telemetry=True, weather=False, messages=False)

        try:
            corners = session.get_circuit_info().corners
        except Exception:
            corners = None

        # ── Driver list ──
        if self.driver.strip().lower() == "all":
            driver_nums = sorted(
                int(d) for d in session.laps["DriverNumber"].dropna().unique()
            )
        else:
            driver_nums = [
                int(d.strip()) for d in self.driver.split(",") if d.strip()
            ]

        # ── Driver info lookup ──
        driver_info_map = {}
        for dnum in driver_nums:
            try:
                driver_info_map[int(dnum)] = session.get_driver(str(dnum))
            except Exception:
                pass

        print(f"Session loaded: {self.year} {self.track}")
        print(f"   Drivers: {driver_nums}")

        return session, corners, driver_nums, driver_info_map


# ----------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------

def _timestamp(row) -> float:
    t = row.get("Time", None)
    if t is None:
        return 0.0
    if hasattr(t, "total_seconds"):
        return t.total_seconds()
    try:
        return float(t)
    except (ValueError, TypeError):
        return 0.0


_normalisation_cache: dict[int, tuple] = {}


def _normalisation_params(telemetry) -> tuple:
    """(min_x, max_x, min_y, max_y, max_dim, offset_x, offset_y)."""
    tid = id(telemetry)
    if tid not in _normalisation_cache:
        min_x = float(telemetry["X"].min())
        max_x = float(telemetry["X"].max())
        min_y = float(telemetry["Y"].min())
        max_y = float(telemetry["Y"].max())
        tw = max_x - min_x
        th = max_y - min_y
        md = float(max(tw, th))
        ox = (md - tw) / 2.0
        oy = (md - th) / 2.0
        _normalisation_cache[tid] = (min_x, max_x, min_y, max_y, md, ox, oy)
    return _normalisation_cache[tid]


def _calibrate_brake(telemetry, fallback: float = 3.0) -> float:
    try:
        s = telemetry["Speed"] / 3.6
        t = telemetry["Time"].dt.total_seconds()
        a = s.diff() / t.diff()
        g = a / 9.81
        d = (s / 83.33) ** 2
        mg = (g.abs() - d).clip(lower=0)
        v = mg[telemetry["Brake"] > 0]
        return float(v.max()) if not v.empty and not math.isnan(v.max()) else fallback
    except Exception:
        return fallback


def _build_frame(row, s: dict) -> dict | None:
    min_x, max_x, min_y, max_y, max_dim, off_x, off_y = s["norm"]

    speed_kmh = safe_cast(row["Speed"], float, 0.0)
    speed_ms = speed_kmh / 3.6

    # ── Longitudinal G ──
    long_g = 0.0
    time_delta = 0.0
    cur_time = _timestamp(row)

    if s["prev_time"] is not None and s["prev_speed_ms"] is not None:
        time_delta = cur_time - s["prev_time"]
        if time_delta > 0:
            long_g = (speed_ms - s["prev_speed_ms"]) / time_delta / 9.81

    s["prev_time"] = cur_time
    s["prev_speed_ms"] = speed_ms

    # ── Virtual Brake Sensor ──
    brake_binary = safe_cast(row["Brake"], int, 0)
    if brake_binary > 0 and long_g < 0:
        drag_g = (speed_ms / 83.33) ** 2
        mech_g = max(0.0, abs(long_g) - drag_g)
        raw_brake = (mech_g / s["max_mech_g"]) * 100.0
        raw_brake = max(0.0, min(100.0, raw_brake))
    else:
        raw_brake = 0.0

    s["brake_history"].append(raw_brake)
    if len(s["brake_history"]) > 9:
        s["brake_history"].pop(0)
    smooth = sum(s["brake_history"]) / len(s["brake_history"]) if s["brake_history"] else 0.0

    # ── Normalised coords ──
    raw_x = safe_cast(row["X"], float, 0.0)
    raw_y = safe_cast(row["Y"], float, 0.0)
    norm_x = (raw_x - min_x + off_x) / max_dim if max_dim > 0 else 0.0
    norm_y = (raw_y - min_y + off_y) / max_dim if max_dim > 0 else 0.0

    car_distance = safe_cast(row["Distance"], float, 0.0)
    turn = get_current_turn(car_distance, s["corners"])

    return {
        "driver": s["driver_num"],
        "colour": s["colour"],
        "abbreviation": s["abbreviation"],
        "rpm": safe_cast(row["RPM"], int, 0),
        "speed": int(speed_kmh),
        "gear": safe_cast(row["nGear"], int, 0),
        "throttle": safe_cast(row["Throttle"], int, 0),
        "brake": int(smooth),
        "g_force": round(long_g, 2),
        "x": norm_x,
        "y": norm_y,
        "lap": safe_cast(row.get("LapNumber", row.get("Lap", 1)), int, 1),
        "turn": turn,
    }