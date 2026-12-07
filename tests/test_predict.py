"""Prediction path tests on a synthetic model with the same artifact files as Milestone 1."""
import numpy as np
import pytest

from src.eval.explain_metrics import explanation_fidelity
from src.predict.artifacts import load_artifacts
from src.predict.explain import build_messages, context_text, fallback_explanation
from src.predict.features import FIELDS, prefill, record_from_prefill, valid_range, validate
from src.predict.model import Predictor
from tests import m1_fixture


@pytest.fixture(scope="module")
def art(tmp_path_factory):
    load_artifacts.cache_clear()
    return load_artifacts(str(m1_fixture.build(tmp_path_factory.mktemp("m1"))))


@pytest.fixture(scope="module")
def predictor(art):
    return Predictor(art)


def full_record(**kw):
    r = {"grid": 2, "field_size": 20, "quali_pos": 2, "quali_gap_pct": 0.2, "drv_podium_last10": 0.6,
         "drv_finish_last5": 3.0, "drv_podium_career": 0.3, "drv_races_before": 120, "con_podium_last10": 0.5,
         "con_races_before": 500, "drv_std_pos": 2, "drv_std_points_share": 0.9, "con_std_pos": 1,
         "con_std_points_share": 1.0}
    r.update(kw)
    return r


def test_every_field_has_label_unit_help_and_a_data_range(art):
    for f in FIELDS:
        lo, hi = valid_range(f.key, art.ranges, cap=11.54)
        assert f.label and f.help and f.unit and lo is not None and hi is not None and lo <= hi


def test_refusals_return_messages(art):
    assert validate(full_record(), art.ranges) == []
    assert any("outside the valid range" in e for e in validate(full_record(grid=99), art.ranges))
    assert any("outside the valid range" in e for e in validate(full_record(drv_podium_last10=1.4), art.ranges))
    assert any("whole number" in e for e in validate(full_record(grid=2.5), art.ranges))
    assert any("required" in e for e in validate(full_record(field_size=None), art.ranges))
    r = full_record(drv_std_pos=None)
    assert any("missing" in e for e in validate(r, art.ranges))
    assert validate(r, art.ranges, not_available={"drv_std_pos"}) == []          # explicitly "not available"


def test_prefill_from_race_data_and_from_the_message(art):
    row = art.race_row(1000, 800)
    fields = prefill({"grid": 5}, row, art.ranges)
    assert fields["grid"] == {"value": 5, "source": "you"}
    assert fields["field_size"]["source"] == "race data"
    fields = prefill({}, None, art.ranges)
    assert all(v["source"] == "default" for v in fields.values())


def test_prediction_threshold_and_additive_shap(predictor):
    pred = predictor.predict(full_record())
    assert 0 <= pred.probability <= 1 and pred.predicted_podium == (pred.probability >= 0.34)
    logit = np.log(pred.probability / (1 - pred.probability))
    base = np.log(pred.base_probability / (1 - pred.base_probability))
    assert abs(base + sum(c["shap"] for c in pred.contributions) - logit) < 1e-3       # SHAP adds up
    assert pred.contributions[0]["feature"] in ("grid_pos", "quali_pos", "grid_drop")
    assert pred.lime and pred.lime_r2 is not None


def test_back_of_the_grid_scores_lower(predictor):
    assert predictor.predict(full_record(grid=18, quali_pos=18)).probability < predictor.predict(full_record()).probability


def test_plot(predictor):
    fig = Predictor.plot(predictor.predict(full_record()))
    assert len(fig.axes) == 2


def test_explanation_prompt_and_fallback(predictor, art):
    from src.predict.explain import explanation_context
    pred = predictor.predict(full_record())
    fields = prefill({"grid": 2}, art.race_row(1000, 800), art.ranges)
    ctx = explanation_context(pred, fields, "Max Verstappen", "2019 Fake GP", "2019-07-28", art.global_importance)
    text = context_text(ctx)
    for part in ("PREDICTION:", "INPUTS", "LOCAL CONTRIBUTIONS", "WHAT THE MODEL RELIES ON OVERALL", "GRAPH FACTS"):
        assert part in text
    assert "[you]" in text and "[race data]" in text
    msgs = build_messages(ctx, "few")
    assert len(msgs) == 4 and "REAL PREDICTION" in msgs[-1]["content"]
    fb = fallback_explanation(ctx)
    assert "not causes" in fb and f"{100 * pred.probability:.1f}%" in fb


def test_fidelity_metric(predictor):
    pred = predictor.predict(full_record())
    top = [c for c in pred.contributions if abs(c["shap"]) >= 0.01][:3]
    good = " ".join(f"The {c['label'].lower()} pushed the estimate {'up' if c['shap'] > 0 else 'down'}." for c in top)
    good += f" The model gives {100 * pred.probability:.1f}%."
    m = explanation_fidelity(good, pred)
    assert m["fidelity"] == 1.0 and m["coverage"] == 1.0 and m["probability_stated"]
    wrong = " ".join(f"The {c['label'].lower()} pushed the estimate {'down' if c['shap'] > 0 else 'up'}." for c in top)
    assert explanation_fidelity(wrong, pred)["fidelity"] == 0.0
    assert explanation_fidelity("He will win because he starts on pole.", pred)["causal"] == "because"


def test_explanation_eval_dry_run(tmp_path, monkeypatch, art):
    import json
    import re
    import shutil
    import scripts.eval_explanations as ev
    from src.llm.client import LLMResult
    from src.llm.config import ModelSpec
    from src.nlp import Preprocessor, RuleIntentClassifier
    from tests.fakes import FakeKG
    from tests.helpers import extractor, gazetteer

    cases = ev.CASES.resolve()
    m1 = tmp_path / "artifacts" / "m1"
    shutil.copytree(_fixture_dir(art), m1)
    p = Predictor(load_artifacts(str(m1)))
    refs = []
    for label, (race_id, drv) in {"confident correct podium": (1000, 800), "missed podium (false negative)": (1001, 805),
                                  "false alarm (false positive)": (1002, 810)}.items():
        row = load_artifacts(str(m1)).race_row(race_id, drv)
        rec = {k: row[k] for k in m1_fixture.OPTIONAL + ["grid", "field_size"]}
        refs.append({"label": label, "raceId": race_id, "driverId": drv, "race": "2019 Fake GP", "driver": "Test Driver",
                     "record": rec, "expected_probability": p.predict(rec).probability})
    (m1 / "reference_cases.json").write_text(json.dumps(refs))
    load_artifacts.cache_clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ev, "CASES", cases)

    class ExplainLLM:
        def chat(self, spec, messages, **kw):
            text = messages[-1]["content"]
            parts = [f"The {lab.strip().lower()} pushed the estimate {d.lower()} ({pp} points)."
                     for d, lab, pp in re.findall(r"(UP|DOWN)\s+- (.+?) = .*?: about ([+-][\d.]+) points", text)]
            prob = re.search(r"PREDICTION: ([\d.]+%)", text).group(1)
            return LLMResult(spec.id, True, text=f"The model gives {prob}. " + " ".join(parts), latency_ms=5.0,
                             input_tokens=100, output_tokens=40)

    specs = [ModelSpec("fake", "groq", "f")]
    monkeypatch.setattr(ev.KGClient, "from_config", classmethod(lambda cls, path: FakeKG()))
    monkeypatch.setattr(ev, "build_preprocessor", lambda kind, kg: (Preprocessor(extractor(), RuleIntentClassifier()), gazetteer()))
    monkeypatch.setattr(ev, "LLMClient", lambda *a, **k: ExplainLLM())
    monkeypatch.setattr(ev, "load_models", lambda only_enabled=True: specs)
    ev.main(["--modes", "zero,few"])
    out = tmp_path / "docs" / "llm_eval" / "explanations"
    summary = (out / "summary.md").read_text()
    assert "| fake | zero | 100.0% |" in summary                 # the fake names the top features correctly
    rows = list(__import__("csv").DictReader((out / "explanations.csv").open()))
    assert len({r["id"] for r in rows}) == 6 and (out / "plots" / "ex01.png").exists()
    assert len(list(__import__("csv").reader((out / "qualitative_sheet_explanations.csv").open()))) == 1 + 4


def _fixture_dir(art):
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp()) / "m1"
    return m1_fixture.build(d)


def test_explanation_metrics_on_a_real_gpt_oss_answer():
    """The gpt-oss-120b explanation of Norris, Miami 2024 from P3 (first live run), with its unicode."""
    from types import SimpleNamespace
    from src.eval.explain_metrics import (explanation_causal, explanation_fidelity,
                                          explanation_unsupported_numbers, probability_stated)
    text = ("The model gives Lando Norris about a 46 % chance of a podium at the 2024 Miami Grand Prix, which is "
            "above its 34 % threshold, so it predicts a podium. The estimate was pushed up mainly by his grid "
            "position of 3 (about +36.4 percentage points) and by McLaren’s recent team podium rate of 0.2 over the "
            "last ten races (about +9.3 points), with a smaller boost from his qualifying gap to pole (+4.4 points) and "
            "his championship position (+3.4 points). It was weighed against a lower career podium rate of 0.1376 "
            "(about ‑1.5 points) and the size of the field (‑0.4 points). Before this race, Norris had already "
            "collected two podiums in the 2024 season, averaging a 4.8‑place finish over his last five races. "
            "This reflects what the model relies on, not a guarantee of the outcome.")
    contribs = [{"feature": f, "label": f, "shap": s} for f, s in
                [("grid_pos", 2.076), ("con_podium_last10", 0.384), ("quali_gap_pct", 0.178), ("drv_std_pos", 0.137),
                 ("drv_podium_career", -0.06)]]
    pred = SimpleNamespace(contributions=contribs, probability=0.461)
    m = explanation_fidelity(text, pred, team="McLaren")
    assert m["fidelity"] == 1.0 and m["coverage"] == 1.0, m["detail"]
    assert m["probability_stated"] and m["causal"] == ""
    assert probability_stated("a 85.9 % chance", 0.859) and not probability_stated("a 60% chance", 0.859)
    assert explanation_causal("His grid slot caused the high estimate.") != ""      # real causal wording
    down = explanation_fidelity("It was weighed against a lower career podium rate (‑1.5 points).",
                                SimpleNamespace(contributions=[contribs[-1]], probability=0.461))
    assert down["fidelity"] == 1.0
    ctx = {"probability": 0.461, "threshold": 0.34, "base": 0.12,
           "up": [{"label": "Grid position", "value": 3.0, "effect_pp": 36.42}], "inputs": {"career": 0.1376}}
    assert explanation_unsupported_numbers("about +36 points; 46 %; 13.76%; 34 %", ctx) == []
    assert explanation_unsupported_numbers("about +52 points", ctx) == ["52"]          # a new number is still caught
