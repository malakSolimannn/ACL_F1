"""Qualitative sheet: validation, agreement statistics and the summary report."""
import csv

import pytest

from src.eval.qualitative import disagreements, load_sheets, report, summarize, validate, weighted_kappa

FIELDS = ["sheet_id", "intent", "question_type", "question", "model", "answer", "rater1_fluency_1to5",
          "rater2_fluency_1to5", "rater1_causal_YN", "rater2_causal_YN", "auto_causal_hint"]


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, (model, qt, f1, f2, c1, c2) in enumerate(rows, 1):
            w.writerow({"sheet_id": i, "intent": "x", "question_type": qt, "question": f"q{i}", "model": model,
                        "answer": f"a{i}", "rater1_fluency_1to5": f1, "rater2_fluency_1to5": f2,
                        "rater1_causal_YN": c1, "rater2_causal_YN": c2, "auto_causal_hint": ""})
    return str(path)


def test_weighted_kappa():
    assert weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert weighted_kappa([5, 4, 3], [5, 4, 2]) < 1.0
    assert weighted_kappa([1, 5, 1, 5], [5, 1, 5, 1]) < 0                   # systematic disagreement
    assert weighted_kappa([], []) is None


def test_validate_lists_missing_and_invalid(tmp_path):
    p = write(tmp_path / "s.csv", [("m", "t", "5", "", "N", "N"), ("m", "t", "7", "4", "maybe", "Y")])
    problems = validate(load_sheets([p]))
    assert any("rater 2 fluency must be 1-5, found ''" in x for x in problems)
    assert any("found '7'" in x for x in problems) and any("found 'MAYBE'" in x for x in problems)


def test_summary_per_model_and_overall(tmp_path):
    a = write(tmp_path / "a.csv", [("m1", "t", 5, 5, "N", "N"), ("m1", "t", 4, 3, "N", "N"),
                                   ("m2", "t", 3, 5, "Y", "N")])
    e = write(tmp_path / "e.csv", [("m1", "explanation", 4, 4, "N", "N"), ("m2", "explanation", 5, 5, "N", "N")])
    rows = load_sheets([a, e])
    assert validate(rows) == []
    s = summarize(rows)
    assert s["m1"]["n"] == 3 and s["m1"]["fluency_r1"] == 4.33 and s["m1"]["fluency_r2"] == 4.0
    assert s["m1"]["fluency_explanations"] == 4.0 and s["m1"]["exact_agreement"] == round(2 / 3, 3)
    assert s["m2"]["causal_r1"] == 1 and s["m2"]["causal_r2"] == 0 and s["All models"]["n"] == 5
    d = disagreements(rows)
    assert len(d) == 1 and d[0]["model"] == "m2"                          # 3 vs 5, and Y vs N
    text = report(s, rows, "Two raters.")
    assert "| m1 | 3 |" in text and "Disagreements (1" in text and "Causal language flagged by at least one rater (1)" in text


def test_script_refuses_incomplete_sheet(tmp_path, monkeypatch):
    import scripts.qualitative_summary as qs
    p = write(tmp_path / "s.csv", [("m", "t", "5", "", "N", "N")])
    monkeypatch.setattr(qs, "SHEETS", [p])
    monkeypatch.setattr(qs, "OUT", tmp_path / "out.md")
    with pytest.raises(SystemExit):
        qs.main([])
    assert not (tmp_path / "out.md").exists()
