"""
Check the Milestone 1 artifacts after copying them into artifacts/m1/:

    python -m scripts.check_m1_artifacts

* the installed scikit-learn matches the one the model was saved with,
* the model loads from file (no training),
* the three Milestone 1 reference drivers get exactly the same probability,
* SHAP and LIME can be rebuilt with the Milestone 1 setup.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
from lime.lime_tabular import LimeTabularExplainer

ART = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts/m1")


def build_row(record, bundle):
    """Raw pre-race inputs -> the 17 model features (same recipe as Milestone 1's predict_podium)."""
    r = {k: np.nan if record.get(k) is None else float(record[k])
         for k in bundle["required_inputs"] + bundle["optional_inputs"]}
    grid_pos = r["field_size"] + 1 if r["grid"] == 0 else r["grid"]
    x = {"grid_pos": grid_pos, "grid_is_zero": float(r["grid"] == 0), "field_size": r["field_size"],
         "quali_pos": r["quali_pos"],
         "quali_gap_pct": np.minimum(r["quali_gap_pct"], bundle["quali_gap_cap"]),
         "grid_drop": grid_pos - r["quali_pos"], "has_quali": float(not np.isnan(r["quali_pos"]))}
    for k in bundle["optional_inputs"]:
        x.setdefault(k, r[k])
    return pd.DataFrame([x])[bundle["features"]]


def main():
    versions = json.loads((ART / "versions.json").read_text())
    if versions["scikit-learn"] != sklearn.__version__:
        print(f"WARNING: model saved with scikit-learn {versions['scikit-learn']}, installed "
              f"{sklearn.__version__}. Run: pip install scikit-learn=={versions['scikit-learn']}")

    bundle = joblib.load(ART / "podium_model.joblib")
    model = bundle["model"]
    print(f"Loaded {bundle['model_name']} | {len(bundle['features'])} features | "
          f"threshold {bundle['threshold']} | quali cap {bundle['quali_gap_cap']:.2f}")

    explainer = shap.TreeExplainer(model)
    lime_rows = pd.read_csv(ART / "lime_training_rows.csv.gz")[bundle["features"]]
    medians = pd.Series(bundle["train_medians"])[bundle["features"]]
    ls = bundle["lime_settings"]
    lime_explainer = LimeTabularExplainer(lime_rows.fillna(medians).values, feature_names=bundle["features"],
                                          class_names=ls["class_names"], mode="classification",
                                          random_state=ls["random_state"])

    ok = True
    for case in json.loads((ART / "reference_cases.json").read_text()):
        X = build_row(case["record"], bundle)
        p = float(model.predict_proba(X)[0, 1])
        same = abs(p - case["expected_probability"]) < 1e-9
        ok &= same
        contrib = pd.Series(explainer(X).values[0], index=bundle["features"])
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:3].round(2).to_dict()
        exp = lime_explainer.explain_instance(X.fillna(medians).values[0],
                                              lambda a: model.predict_proba(pd.DataFrame(a, columns=bundle["features"])),
                                              num_features=ls["num_features"], num_samples=ls["num_samples"])
        print(f"{'OK  ' if same else 'DIFF'} {case['driver']:<18} {case['race']:<30} "
              f"p={p:.3f} (M1 {case['expected_probability']:.3f}) "
              f"class={'podium' if p >= bundle['threshold'] else 'no podium'} | SHAP top {top} | LIME R2 {exp.score:.2f}")

    ft = pd.read_csv(ART / "prerace_features.csv.gz")
    print(f"Pre-race feature table: {len(ft)} driver-race rows, seasons {ft.year.min()}-{ft.year.max()}")
    print("ALL GOOD" if ok else "MISMATCH: check the scikit-learn version")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
