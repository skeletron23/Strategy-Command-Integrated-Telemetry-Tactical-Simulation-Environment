"""Quick smoke test for StintContext."""
import sys
sys.path.insert(0, ".")

from ml.stint_context import StintContext

ctx = StintContext(
    compound="MEDIUM", circuit="British", year=2024,
    total_race_laps=52, model_dir="ml/models",
)
print(f"Compound: {ctx.compound} (ordinal={ctx.compound_ordinal})")
print(f"Circuit encoded: {ctx.circuit_encoded:.4f}")
print(f"Era encoded: {ctx.era_encoded}")
print(f"Model features ({len(ctx._model_features)}): {ctx._model_features}")
print()

# Simulate 10 laps with realistic Silverstone times around 92s
lap_times = [93.2, 92.8, 92.5, 92.3, 92.1, 92.0, 92.2, 92.4, 92.8, 93.1]
for t in lap_times:
    result = ctx.add_lap(
        lap_time_s=t,
        track_temp=35.0, air_temp=26.0, humidity=45.0,
        pressure=1013.0, wind_speed=3.0,
    )
    d = result["diagnostics"]
    print(
        f"Lap {d['lap_number']:2d} | TyreLife {d['tyre_life']:2d} | "
        f"Observed {t:.1f}s | Predicted {result['predicted_lap_time_s']:.3f}s | "
        f"EWMA deg {d['degradation_rate_s_per_lap']:+.4f} | "
        f"Delta to best {d['delta_to_stint_best_s']:+.3f}"
    )

print()

# Test stint reset
ctx.start_stint(fresh_tyre=True)
r = ctx.add_lap(94.0, 36.0, 26.0, 45.0, 1013.0, 3.0)
d = r["diagnostics"]
print(f"After reset: TyreLife={d['tyre_life']}, LapNumber={d['lap_number']}")

# Verify features
print(f"\nFeature vector ({len(r['features'])} features):")
for k, v in r["features"].items():
    print(f"  {k:<30} = {v}")

print("\n[OK] StintContext smoke test passed.")