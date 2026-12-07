"""A small synthetic Milestone 1 artifact folder (same files and keys as the export cell) for offline tests."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURES = ["grid_pos", "grid_is_zero", "field_size", "drv_podium_last10", "drv_finish_last5", "drv_podium_career",
            "drv_races_before", "con_podium_last10", "con_races_before", "drv_std_pos", "drv_std_points_share",
            "con_std_pos", "con_std_points_share", "quali_pos", "quali_gap_pct", "grid_drop", "has_quali"]
OPTIONAL = ["quali_pos", "quali_gap_pct", "drv_podium_last10", "drv_finish_last5", "drv_podium_career",
            "drv_races_before", "con_podium_last10", "con_races_before", "drv_std_pos", "drv_std_points_share",
            "con_std_pos", "con_std_points_share"]


def build(path):
    rng = np.random.default_rng(1)
    n = 1500
    grid = rng.integers(1, 21, n)
    df = pd.DataFrame({
        "raceId": np.repeat(np.arange(75) + 1000, 20), "driverId": np.tile(np.arange(20) + 800, 75),
        "constructorId": np.tile(np.arange(10) + 1, 150), "circuitId": 9,
        "year": np.repeat(np.arange(2010, 2025), 100), "round": 1, "date": "2019-07-28", "name": "Fake GP",
        "non_starter": False, "is_indy500": False, "grid": grid, "field_size": 20,
        "quali_pos": grid, "quali_gap_pct": rng.random(n) * 3,
        "drv_podium_last10": rng.random(n), "drv_finish_last5": rng.random(n) * 15 + 1,
        "drv_podium_career": rng.random(n) * 0.5, "drv_races_before": rng.integers(0, 300, n),
        "con_podium_last10": rng.random(n) * 0.6, "con_races_before": rng.integers(0, 900, n),
        "drv_std_pos": rng.integers(1, 21, n), "drv_std_points_share": rng.random(n),
        "con_std_pos": rng.integers(1, 11, n), "con_std_points_share": rng.random(n)})
    df["grid_pos"] = df["grid"]
    df["grid_is_zero"] = 0
    df["grid_drop"] = df["grid_pos"] - df["quali_pos"]
    df["has_quali"] = 1
    y = ((df["grid"] <= 3) & (rng.random(n) < 0.8)) | (rng.random(n) < 0.03)
    X = df[FEATURES].astype(float)
    model = HistGradientBoostingClassifier(random_state=42).fit(X, y)
    path.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "model_name": "synthetic", "features": FEATURES, "feature_groups": {},
              "threshold": 0.34, "quali_gap_cap": 11.54, "required_inputs": ["grid", "field_size"],
              "optional_inputs": OPTIONAL, "post_race_names": [], "train_medians": X.median().to_dict(),
              "shap_base_value": 0.0,
              "lime_settings": {"num_features": 8, "num_samples": 500, "random_state": 42,
                                "class_names": ["no podium", "podium"]}, "train_seasons": [1950, 2019]}
    joblib.dump(bundle, path / "podium_model.joblib")
    X.to_csv(path / "lime_training_rows.csv.gz", index=False)
    df.to_csv(path / "prerace_features.csv.gz", index=False)
    ranges = {c: {"min": float(df[c].min()), "max": float(df[c].max()), "p01": float(df[c].quantile(0.01)),
                  "p99": float(df[c].quantile(0.99)), "median": float(df[c].median()), "missing_pct": 0.0}
              for c in ["grid", "field_size"] + OPTIONAL}
    ranges["grid"]["min"] = 0.0
    (path / "input_ranges.json").write_text(json.dumps(ranges))
    gi = pd.DataFrame({"feature": FEATURES, "rank_SHAP": range(1, 18), "rank_perm": range(1, 18)})
    gi.to_csv(path / "global_importance.csv", index=False)
    (path / "reference_cases.json").write_text(json.dumps([]))
    (path / "versions.json").write_text(json.dumps({"scikit-learn": ""}))
    return path
