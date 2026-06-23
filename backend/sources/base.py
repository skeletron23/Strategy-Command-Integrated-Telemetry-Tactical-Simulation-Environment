import math
from abc import ABC, abstractmethod
from typing import Iterator


class TelemetrySource(ABC):
    """Every source yields dicts matching the Redis payload contract.

    Each frame must contain:
        driver: int    — driver number (e.g. 4 for Norris)
        rpm: int       — engine RPM
        speed: int     — km/h
        gear: int      — current gear (0 = neutral)
        throttle: int  — 0–100%
        brake: int     — 0–100% (virtual pressure for FastF1, binary×100 for live)
        g_force: float — longitudinal G, rounded to 2 decimal places
        x: float       — normalised 0–1
        y: float       — normalised 0–1
        lap: int       — current lap number (≥1)
        turn: str      — "Straight" or digit string ("1", "2", …)
    """

    @abstractmethod
    def frames(self) -> Iterator[dict]:
        """Yield telemetry frames indefinitely."""
        ...

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable label for logging."""
        ...


def safe_cast(val, cast_type, default):
    """Cast a value, returning *default* if the value is NaN or the cast fails."""
    try:
        if isinstance(val, float) and math.isnan(val):
            return default
        return cast_type(val)
    except (ValueError, TypeError):
        return default


def get_current_turn(car_distance, corners):
    """Return the corner number string if within 100 m of a corner, else 'Straight'.

    *corners* may be a DataFrame (FastF1 circuit_info.corners) or a list of
    dicts with ``distance`` and ``number`` keys (JSON lookup).
    """
    if corners is None or car_distance is None:
        return "Straight"
    if isinstance(car_distance, float) and math.isnan(car_distance):
        return "Straight"

    if hasattr(corners, "iterrows"):
        # FastF1 DataFrame path
        for _, corner in corners.iterrows():
            if abs(corner["Distance"] - car_distance) < 100:
                return str(corner["Number"])
    else:
        # list-of-dicts path (from circuit_corners.json)
        for corner in corners:
            if abs(corner["distance"] - car_distance) < 100:
                return str(corner["number"])

    return "Straight"


def normalise_coords(raw_x: float, raw_y: float, bounds: dict) -> tuple[float, float]:
    """Normalise raw track coordinates to 0–1 using pre-computed circuit bounds.

    *bounds* dict must have keys: min_x, max_x, min_y, max_y.
    Aspect ratio is preserved (square mapping) to avoid canvas stretching.
    """
    min_x = bounds["min_x"]
    max_x = bounds["max_x"]
    min_y = bounds["min_y"]
    max_y = bounds["max_y"]

    track_width = max_x - min_x
    track_height = max_y - min_y
    max_dim = max(track_width, track_height)

    if max_dim <= 0:
        return 0.0, 0.0

    offset_x = (max_dim - track_width) / 2
    offset_y = (max_dim - track_height) / 2

    norm_x = (raw_x - min_x + offset_x) / max_dim
    norm_y = (raw_y - min_y + offset_y) / max_dim
    return norm_x, norm_y