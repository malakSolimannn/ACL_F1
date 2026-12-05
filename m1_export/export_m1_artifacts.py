# =============================================================================
# Milestone 3 - export cell for the Milestone 1 notebook
#
# HOW TO USE
#   1. Open the Milestone 1 notebook on Kaggle (same data input as before).
#   2. Paste this whole file as ONE new code cell at the very end.
#   3. Run All. The cell needs these notebook variables:
#        gb, FEATURES, GROUPS, cap, GB_THRESHOLD, X_tr, X_te, m, compare,
#        explainer, picks, p_gb, REQUIRED, OPTIONAL, POST_RACE_NAMES, OUT_DIR
#   4. Download the folder /kaggle/working/m1_artifacts (Output tab) and put it
#      in the Milestone 3 repo as  artifacts/m1/
#
# Nothing is trained or refitted here. We only save what Milestone 1 already
# fitted, then reload it and check that it gives exactly the same numbers.
# =============================================================================
import json
import sys
from importlib.metadata import version as _pkg_version
from datetime import date as _date

import joblib
import lime
import numpy as np
import pandas as pd
import shap
import sklearn

ART = OUT_DIR / "m1_artifacts"
ART.mkdir(parents=True, exist_ok=True)

# The LIME setup used in Milestone 1 (Section 10.2), so Milestone 3 rebuilds it identically
LIME_SETTINGS = {"num_features": 8, "num_samples": 5000, "random_state": 42,
                 "class_names": ["no podium", "podium"]}

train_medians = X_tr.median()

# -----------------------------------------------------------------------------
# 1) The model bundle: model + every preprocessing value it depends on
# -----------------------------------------------------------------------------
bundle = {
    "model": gb,                                    # HistGradientBoostingClassifier (handles NaN itself)
    "model_name": "gradient boosting (learning_rate=0.05, max_leaf_nodes=31, early stopping)",
    "features": list(FEATURES),                     # exact column order the model expects
    "feature_groups": {g: list(fs) for g, fs in GROUPS.items()},
    "threshold": float(GB_THRESHOLD),               # chosen on validation in Milestone 1 (0.34)
    "quali_gap_cap": float(cap),                    # training 99th percentile (11.54)
    "required_inputs": list(REQUIRED),              # grid, field_size
    "optional_inputs": list(OPTIONAL),
    "post_race_names": sorted(POST_RACE_NAMES),     # refused by the inference function
    "train_medians": {k: float(v) for k, v in train_medians.items()},  # LIME fills NaN with these
    "shap_base_value": float(np.ravel(explainer.expected_value)[0]),   # log-odds starting point
    "lime_settings": LIME_SETTINGS,
    "train_seasons": [1950, 2019],
}
joblib.dump(bundle, ART / "podium_model.joblib")

# LIME needs the training rows it was built on (Milestone 1: X_tr with medians filled in)
X_tr.reset_index(drop=True).to_csv(ART / "lime_training_rows.csv.gz", index=False)

# -----------------------------------------------------------------------------
# 2) Global importance from Milestone 1 (fed to the explanation prompt)
# -----------------------------------------------------------------------------
glob = compare.sort_values("rank_SHAP").reset_index().rename(columns={"index": "feature"})
glob.to_csv(ART / "global_importance.csv", index=False)

# -----------------------------------------------------------------------------
# 3) Pre-race feature table for every driver in every race (1950-2024)
#    Built in Milestone 1 with shift(1) / previous-race joins, so it is leakage-safe.
#    Used by the chat mode of the prediction view to pre-fill the form.
#    No post-race column is exported (the actual finish comes from the KG).
# -----------------------------------------------------------------------------
RAW_INPUTS = ["grid", "field_size"] + list(OPTIONAL)         # what predict_podium() takes
ID_COLS = ["raceId", "driverId", "constructorId", "circuitId", "year", "round", "date", "name",
           "non_starter", "is_indy500"]
export_cols = list(dict.fromkeys(ID_COLS + RAW_INPUTS + list(FEATURES)))   # keep order, no duplicates
feature_table = m[export_cols].copy()
feature_table["date"] = pd.to_datetime(feature_table["date"]).dt.date.astype(str)

forbidden = {"positionOrder", "positionText", "points", "statusId", "podium", "position"}
assert not forbidden & set(feature_table.columns), "post-race column in the feature table"
assert not feature_table.duplicated(["raceId", "driverId"]).any()
feature_table.to_csv(ART / "prerace_features.csv.gz", index=False)

# -----------------------------------------------------------------------------
# 4) Valid input ranges for the manual form (justified from the data)
#    Population = modelling population (starters, no Indianapolis 500), all seasons.
# -----------------------------------------------------------------------------
pop_rows = feature_table[~feature_table["non_starter"] & ~feature_table["is_indy500"]]
ranges = {}
for col in RAW_INPUTS:
    s = pop_rows[col].dropna()
    ranges[col] = {"min": float(s.min()), "max": float(s.max()),
                   "p01": float(s.quantile(0.01)), "p99": float(s.quantile(0.99)),
                   "median": float(s.median()), "missing_pct": round(100 * pop_rows[col].isna().mean(), 1)}
ranges["_notes"] = {
    "grid_above_field_size_rows": int((pop_rows["grid"] > pop_rows["field_size"]).sum()),
    "quali_gap_pct_cap": float(cap),
    "population": "starters only, Indianapolis 500 removed, 1950-2024",
}
(ART / "input_ranges.json").write_text(json.dumps(ranges, indent=2))

# -----------------------------------------------------------------------------
# 5) Reference cases: the three Milestone 1 local-explanation drivers
#    The app's self-test must reproduce these probabilities exactly.
# -----------------------------------------------------------------------------
ref_cases = []
for label, c in picks.items():
    r = int(c["row"])
    t = X_te.iloc[r]
    record = {"grid": 0 if t["grid_is_zero"] == 1 else float(t["grid_pos"]),
              "field_size": float(t["field_size"])}
    record.update({k: (None if pd.isna(t[k]) else float(t[k])) for k in OPTIONAL})
    ref_cases.append({"label": label, "raceId": int(c["raceId"]), "driverId": int(c["driverId"]),
                      "race": f"{int(c['year'])} {c['name']}",
                      "driver": f"{c['forename']} {c['surname']}",
                      "record": record, "expected_probability": float(p_gb[r])})
(ART / "reference_cases.json").write_text(json.dumps(ref_cases, indent=2))

# -----------------------------------------------------------------------------
# 6) Library versions: the app MUST install the same scikit-learn version,
#    otherwise joblib may refuse to load the model or give different numbers.
# -----------------------------------------------------------------------------
versions = {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
            "shap": shap.__version__, "lime": _pkg_version("lime"),
            "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__,
            "exported_on": str(_date.today())}
(ART / "versions.json").write_text(json.dumps(versions, indent=2))

# -----------------------------------------------------------------------------
# 7) Verify: reload from disk and reproduce Milestone 1 exactly
# -----------------------------------------------------------------------------
loaded = joblib.load(ART / "podium_model.joblib")
m2 = loaded["model"]
X_check = X_te[loaded["features"]]
assert np.allclose(m2.predict_proba(X_check)[:, 1], p_gb), "reloaded model gives different probabilities"

expl2 = shap.TreeExplainer(m2)
r0 = int(picks["confident correct podium"]["row"])
assert np.allclose(expl2(X_check.iloc[[r0]]).values, explainer(X_te.iloc[[r0]]).values), "SHAP differs"

ft = pd.read_csv(ART / "prerace_features.csv.gz")
for case in ref_cases:                       # the saved table must give the same features as X_te
    row = ft[(ft.raceId == case["raceId"]) & (ft.driverId == case["driverId"])].iloc[0]
    X_row = row[loaded["features"]].astype(float).to_frame().T
    X_row["quali_gap_pct"] = X_row["quali_gap_pct"].clip(upper=loaded["quali_gap_cap"])
    p = m2.predict_proba(X_row)[0, 1]
    assert abs(p - case["expected_probability"]) < 1e-9, f"feature table mismatch for {case['label']}"
    print(f"OK  {case['driver']:<18} {case['race']:<32} p = {p:.3f}")

print("\nSaved to", ART)
for f in sorted(ART.iterdir()):
    print(f"  {f.name:<28} {f.stat().st_size / 1024:8.1f} KB")
print("\nVersions:", versions)
