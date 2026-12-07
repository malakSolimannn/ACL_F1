"""
Podium prediction with a live local explanation (Section 4.b).

    p = Predictor(load_artifacts())
    errors = validate(record, art.ranges, not_available)        # refuse first, no probability
    pred = p.predict(record)
    pred.probability, pred.predicted_podium, pred.threshold
    pred.contributions    SHAP per feature for THIS row (log-odds) + rough effect in percentage points
    pred.lime             LIME weights with the Milestone 1 setup (training rows, medians, seed 42)
    fig = p.plot(pred)    SHAP bar chart (+ LIME) for the interface
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import build_model_row, feature_label


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return np.log(p / (1 - p))


@dataclass
class Prediction:
    probability: float
    predicted_podium: bool
    threshold: float
    features: dict                      # model feature -> value (NaN = not available)
    contributions: list                 # sorted by |shap|: feature, label, value, shap, effect_pp, direction
    base_probability: float             # SHAP starting point (average model output) as a probability
    lime: list = field(default_factory=list)       # (condition, weight)
    lime_r2: float = None
    missing_inputs: list = field(default_factory=list)

    @property
    def label(self):
        return "podium" if self.predicted_podium else "no podium"

    def top(self, k=3, sign=None):
        rows = [c for c in self.contributions if sign is None or (c["shap"] > 0) == (sign > 0)]
        return rows[:k]


class Predictor:
    def __init__(self, art, with_lime=True):
        import shap                                   # same explainer as Milestone 1
        self.art = art
        self.bundle = art.bundle
        self.model = art.bundle["model"]
        self.explainer = shap.TreeExplainer(self.model)
        self.with_lime = with_lime
        self._lime = None

    def _lime_explainer(self):
        if self._lime is None:
            from lime.lime_tabular import LimeTabularExplainer
            ls = self.bundle["lime_settings"]
            med = pd.Series(self.bundle["train_medians"])[self.bundle["features"]]
            self._medians = med
            self._lime = LimeTabularExplainer(self.art.lime_rows.fillna(med).values,
                                              feature_names=self.bundle["features"],
                                              class_names=ls["class_names"], mode="classification",
                                              random_state=ls["random_state"])
        return self._lime

    def predict(self, record):
        X = build_model_row(record, self.bundle)
        prob = float(self.model.predict_proba(X)[0, 1])
        sv = self.explainer(X)
        values = np.asarray(sv.values)
        values = values[0, :, -1] if values.ndim == 3 else values[0]      # (1, features[, classes])
        base = float(np.ravel(sv.base_values)[0])
        out_logit = _logit(prob)
        contribs = []
        for f, v in zip(self.bundle["features"], values):
            x = X.iloc[0][f]
            effect = 100 * (prob - _sigmoid(out_logit - v))          # rough: this feature alone, in points
            contribs.append({"feature": f, "label": feature_label(f),
                             "value": None if pd.isna(x) else float(x),
                             "shap": round(float(v), 4), "effect_pp": round(float(effect), 1),
                             "direction": "up" if v > 0 else "down"})
        contribs.sort(key=lambda c: abs(c["shap"]), reverse=True)
        missing = [k for k, v in record.items() if v in (None, "")]
        pred = Prediction(prob, prob >= self.bundle["threshold"], self.bundle["threshold"],
                          {f: (None if pd.isna(X.iloc[0][f]) else float(X.iloc[0][f])) for f in self.bundle["features"]},
                          contribs, float(_sigmoid(base)), missing_inputs=missing)
        if self.with_lime:
            self._add_lime(pred, X)
        return pred

    def _add_lime(self, pred, X):
        ls = self.bundle["lime_settings"]
        expl = self._lime_explainer()
        row = X.fillna(self._medians).values[0]
        fn = lambda a: self.model.predict_proba(pd.DataFrame(a, columns=self.bundle["features"]))
        e = expl.explain_instance(row, fn, num_features=ls["num_features"], num_samples=ls["num_samples"])
        pred.lime = [(cond, round(float(w), 4)) for cond, w in e.as_list()]
        pred.lime_r2 = round(float(e.score), 3)

    # ------------------------------------------------------------------ plots for the interface
    @staticmethod
    def plot(pred, max_features=10, vertical=False):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n_lime = 1 if pred.lime else 0
        if vertical:                                   # the app: SHAP above LIME, in a half-width column
            fig, axes = plt.subplots(1 + n_lime, 1, figsize=(7, 8.4 if n_lime else 4.2))
        else:
            fig, axes = plt.subplots(1, 1 + n_lime, figsize=(11 if n_lime else 6.5, 4.2))
        axes = np.atleast_1d(axes)
        rows = pred.contributions[:max_features][::-1]
        names = [f"{r['label']} = {_fmt(r['value'])}" for r in rows]
        vals = [r["shap"] for r in rows]
        axes[0].barh(names, vals, color=["#c0392b" if v > 0 else "#2e86c1" for v in vals])
        axes[0].axvline(0, color="#555", lw=0.8)
        axes[0].set_xlabel("SHAP contribution (log-odds)  -  right = pushes the podium estimate up")
        axes[0].set_title(f"SHAP for this prediction: {100 * pred.probability:.1f}% ({pred.label})", fontsize=10)
        axes[0].tick_params(axis="y", labelsize=8)
        if n_lime:
            lr = pred.lime[::-1]
            axes[1].barh([c for c, _ in lr], [w for _, w in lr],
                         color=["#c0392b" if w > 0 else "#2e86c1" for _, w in lr])
            axes[1].axvline(0, color="#555", lw=0.8)
            axes[1].set_xlabel("LIME weight (probability)")
            axes[1].set_title(f"LIME (local fit R² = {pred.lime_r2})", fontsize=10)
            axes[1].tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        return fig


def _fmt(v):
    if v is None:
        return "n/a"
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.3g}"
