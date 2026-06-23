"""StintContext — stateful accumulator that feeds the tire degradation model.

On each lap completion, ``add_lap()`` computes the full 16-feature vector,
runs the XGBoost model, and returns the prediction alongside rolling
diagnostics (EWMA degradation rate, delta to stint best).
"""

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import xgboost as xgb


# ---------------------------------------------------------------------------
# Named constants
# ---------------------------------------------------------------------------

COMPOUND_TO_ORDINAL = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}

# These features were deliberately excluded from model training to prevent
# target leakage, but are computed as diagnostics for strategy display.
DIAGNOSTIC_FEATURES = {"DegradationRate_s_per_lap", "DeltaToStintBest_s"}

# Default paths relative to this file
_HERE = Path(__file__).resolve().parent
_DEFAULT_MODEL_DIR = _HERE / "models"


class StintContext:
    """Stateful lap-by-lap accumulator for the tire degradation model.

    Parameters
    ----------
    compound : str
        "SOFT", "MEDIUM", or "HARD".
    circuit : str
        Circuit name as it appears in ``circuit_encoding.json`` (e.g. "British").
    year : int
        Season year.  Used to derive ``EraEncoded``.
    total_race_laps : int
        Total laps in the race (for ``SessionProgressPct``).
    model_dir : str or Path
        Directory containing ``tire_degradation_model.ubj``,
        ``circuit_encoding.json``, and ``model_config.json``.
    """

    def __init__(
        self,
        compound: str,
        circuit: str,
        year: int,
        total_race_laps: int,
        model_dir: str | Path = _DEFAULT_MODEL_DIR,
    ):
        # ── Static config ──
        self.compound = compound.strip().upper()
        if self.compound not in COMPOUND_TO_ORDINAL:
            raise ValueError(f"Unknown compound '{compound}'. Use SOFT, MEDIUM, or HARD.")
        self.compound_ordinal = COMPOUND_TO_ORDINAL[self.compound]

        self.circuit = circuit
        self.year = year
        self.total_race_laps = total_race_laps

        # ── Load model artifacts ──
        model_dir = Path(model_dir)
        self._model = self._load_model(model_dir / "tire_degradation_model.ubj")
        self._circuit_map = self._load_json(model_dir / "circuit_encoding.json")
        self._model_config = self._load_json(model_dir / "model_config.json")
        self._feature_cols: list[str] = self._model_config["feature_cols"]
        # Features the model expects (excludes diagnostics)
        self._model_features = [f for f in self._feature_cols if f not in DIAGNOSTIC_FEATURES]

        self.circuit_encoded = self._circuit_map.get(
            self.circuit, self._circuit_map.get("__global_mean__", 0.0)
        )
        self.era_encoded = 1 if self.year >= 2022 else 0

        # ── Rolling state ──
        self.tyre_life: int = 0        # laps completed in this stint
        self.lap_number: int = 0       # absolute race lap counter
        self.lap_times: list[float] = []   # all lap times in this stint (s)
        self.stint_best_s: Optional[float] = None
        self._ewma_span: int = 5       # span for EWMA degradation rate
        self._fresh_tyre: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_stint(self, fresh_tyre: bool = False):
        """Reset stint-scoped rolling state.  Absolute ``lap_number`` is preserved."""
        self.tyre_life = 0
        self.lap_times.clear()
        self.stint_best_s = None
        self._fresh_tyre = fresh_tyre

    def add_lap(
        self,
        lap_time_s: float,
        track_temp: float,
        air_temp: float,
        humidity: float,
        pressure: float,
        wind_speed: float,
    ) -> dict:
        """Record a completed lap, compute features, and run inference.

        Returns a dict with ``predicted_lap_time_s``, the full ``features``
        vector, and rolling ``diagnostics``.
        """
        # ── Update rolling state ──
        self.tyre_life += 1
        self.lap_number += 1
        self.lap_times.append(lap_time_s)

        # Stint best
        if self.stint_best_s is None or lap_time_s < self.stint_best_s:
            self.stint_best_s = lap_time_s

        # ── Build feature vector ──
        fresh_tyre = 1 if (self._fresh_tyre and self.tyre_life == 1) else 0

        computed = {
            "TyreLife": float(self.tyre_life),
            "TyreLifeSquared": float(self.tyre_life ** 2),
            "CompoundOrdinal": float(self.compound_ordinal),
            "FreshTyre": float(fresh_tyre),
            "FreshTyre_x_TyreLife": float(fresh_tyre * self.tyre_life),
            "LapNumber": float(self.lap_number),
            "SessionProgressPct": min(1.0, self.lap_number / self.total_race_laps),
            "CircuitEncoded": float(self.circuit_encoded),
            "TrackTemp": float(track_temp),
            "AirTemp": float(air_temp),
            "Humidity": float(humidity),
            "Pressure": float(pressure),
            "WindSpeed": float(wind_speed),
            "EraEncoded": float(self.era_encoded),
        }

        # ── Run model ──
        feature_row = [computed[f] for f in self._model_features]
        feature_df = pd.DataFrame([feature_row], columns=self._model_features)
        predicted = float(self._model.predict(feature_df)[0])

        # ── Diagnostics ──
        degradation_rate = self._compute_ewma_degradation()
        delta_to_best = lap_time_s - self.stint_best_s if self.stint_best_s is not None else 0.0

        return {
            "predicted_lap_time_s": round(predicted, 3),
            "features": computed,
            "diagnostics": {
                "tyre_life": self.tyre_life,
                "lap_number": self.lap_number,
                "degradation_rate_s_per_lap": round(degradation_rate, 4),
                "delta_to_stint_best_s": round(delta_to_best, 3),
                "session_progress_pct": computed["SessionProgressPct"],
            },
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_model(path: Path) -> xgb.XGBRegressor:
        model = xgb.XGBRegressor()
        model.load_model(str(path))
        return model

    @staticmethod
    def _load_json(path: Path) -> dict:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _compute_ewma_degradation(self) -> float:
        """EWMA(span=5) of lap-to-lap time deltas.

        Returns 0.0 until at least 2 laps are recorded.
        """
        n = len(self.lap_times)
        if n < 2:
            return 0.0

        alpha = 2.0 / (self._ewma_span + 1.0)  # span → alpha for EWMA
        # Walk forward through deltas, applying EWMA
        emwa = 0.0
        for i in range(1, n):
            delta = self.lap_times[i] - self.lap_times[i - 1]
            if i == 1:
                emwa = delta
            else:
                emwa = alpha * delta + (1 - alpha) * emwa
        return emwa