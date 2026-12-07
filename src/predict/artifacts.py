"""
Load the saved Milestone 1 model and everything it depends on (Section 4.b: no new model is fitted).

artifacts/m1/
  podium_model.joblib        model + feature order + threshold (0.34) + quali-gap cap + LIME setup
  lime_training_rows.csv.gz  the training rows LIME was built on in Milestone 1
  prerace_features.csv.gz    pre-race inputs of every driver in every race (leakage-safe, from the CSVs)
  input_ranges.json          observed range of every input -> the form's valid ranges
  global_importance.csv      Milestone 1 SHAP / permutation ranking -> the explanation prompt
  reference_cases.json       3 Milestone 1 drivers with their expected probability (self-test)
  versions.json              library versions the model was saved with
"""
import json
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

ART = Path("artifacts/m1")


@dataclass
class M1Artifacts:
    bundle: dict
    lime_rows: pd.DataFrame
    features_table: pd.DataFrame
    ranges: dict
    global_importance: pd.DataFrame
    reference_cases: list
    versions: dict

    @property
    def model(self):
        return self.bundle["model"]

    @property
    def features(self):
        return self.bundle["features"]

    @property
    def threshold(self):
        return self.bundle["threshold"]

    def race_row(self, race_id, driver_id):
        """Pre-race inputs of one driver in one race, or None."""
        ft = self.features_table
        hit = ft[(ft["raceId"] == race_id) & (ft["driverId"] == driver_id)]
        return None if hit.empty else hit.iloc[0].to_dict()


@lru_cache(maxsize=2)
def load_artifacts(path=str(ART)):
    p = Path(path)
    if not (p / "podium_model.joblib").exists():
        raise FileNotFoundError(f"{p}/podium_model.joblib not found - run the export cell of Milestone 1 "
                                f"(m1_export/export_m1_artifacts.py) and copy its output to {p}/")
    versions = json.loads((p / "versions.json").read_text())
    try:
        import sklearn
        if versions.get("scikit-learn") and versions["scikit-learn"] != sklearn.__version__:
            warnings.warn(f"model saved with scikit-learn {versions['scikit-learn']}, installed {sklearn.__version__}")
    except ImportError:
        pass
    bundle = joblib.load(p / "podium_model.joblib")
    return M1Artifacts(
        bundle=bundle,
        lime_rows=pd.read_csv(p / "lime_training_rows.csv.gz")[bundle["features"]],
        features_table=pd.read_csv(p / "prerace_features.csv.gz"),
        ranges=json.loads((p / "input_ranges.json").read_text()),
        global_importance=pd.read_csv(p / "global_importance.csv"),
        reference_cases=json.loads((p / "reference_cases.json").read_text()),
        versions=versions,
    )
