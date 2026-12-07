"""
Prediction explanations: model comparison and explanation fidelity (Sections 4 and 6).

    python -m scripts.eval_explanations
    python -m scripts.eval_explanations --models gpt-oss-20b --modes zero

For each case of data/explanation_cases.json: build the inputs (Milestone 1 reference row, chat message
or manual form), predict with the saved model, compute SHAP/LIME live, fetch pre-race graph facts, then let
every model explain it (zero- and few-shot, same context). Metrics: fidelity, coverage, probability stated,
invented numbers, causal wording, latency, tokens.
Writes docs/llm_eval/explanations/: summary.md, explanations.csv, qualitative_sheet_explanations.csv,
and one SHAP/LIME plot per case (plots/<case>.png).
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from src.eval.explain_metrics import explanation_fidelity, explanation_unsupported_numbers
from src.kg.db import KGClient
from src.kg.router import retrieve
from src.llm.client import LLMClient
from src.llm.config import load_keys, load_models
from src.nlp.factory import build_preprocessor
from src.nlp.session import SessionState
from src.predict.explain import explain
from src.predict.features import FIELD, RAW_INPUTS
from src.predict.model import Predictor
from src.predict.service import PredictionService

CASES = Path("data/explanation_cases.json")
OUT = Path("docs/llm_eval/explanations")


def case_inputs(case, svc, pre, kg, gaz):
    """-> (fields, info) for one case."""
    if "manual" in case:
        return {k: {"value": case["manual"].get(k), "source": "you"} for k in RAW_INPUTS}, {"who": "", "race_label": ""}
    if "ref" in case:
        ref = next(r for r in svc.art.reference_cases if r["label"] == case["ref"])
        year, name = ref["race"].split(" ", 1)
        race = kg.run("resolve_race", {"raceName": name, "year": int(year)}).rows[0]
        row = svc.art.race_row(ref["raceId"], ref["driverId"])
        fields = {k: ({"value": None, "source": "not available"} if row.get(k) is None or row.get(k) != row.get(k)
                      else {"value": int(row[k]) if FIELD[k].kind == "int" else float(row[k]), "source": "race data"})
                  for k in RAW_INPUTS}
        info = {"driverId": ref["driverId"], "who": ref["driver"], "race": race, "race_label": ref["race"],
                "constructorId": int(row["constructorId"]), "circuitId": int(row["circuitId"]),
                "expected_probability": ref["expected_probability"]}
        return fields, info
    state = SessionState()
    p = pre.process(case["message"], state)
    r = retrieve(kg, p.intent, p.slots, p.keyword_text) if p.status == "ok" else None
    if p.intent != "podium_prediction" or r is None or r.status != "prediction":
        raise RuntimeError(f"{case['id']}: chat did not route to the prediction view ({p.status}, {p.intent})")
    return svc.prefill_from_chat(p, r)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models")
    ap.add_argument("--modes", default="zero,few")
    ap.add_argument("--sheet-mode", default="few")
    args = ap.parse_args(argv)
    kg = KGClient.from_config("config.txt")
    pre, gaz = build_preprocessor("rules", kg)
    svc = PredictionService(kg, gaz)
    llm = LLMClient(load_keys(), timeout=90, max_retries=8, max_wait=60, cache_path="logs/llm_cache.jsonl")
    specs = load_models()
    if args.models:
        specs = [s for s in load_models(only_enabled=False) if s.id in args.models.split(",")]
    modes = args.modes.split(",")
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    (OUT / "plots").mkdir(parents=True, exist_ok=True)

    rows, preds = [], []
    for case in cases:
        fields, info = case_inputs(case, svc, pre, kg, gaz)
        out = svc.run(fields, info)
        if out.errors:
            print(f"[{case['id']}] REFUSED: {out.errors}")
            continue
        pred = out.prediction
        actual = out.actual
        exp_p = info.get("expected_probability")
        check = "" if exp_p is None else (" | matches Milestone 1" if abs(exp_p - pred.probability) < 1e-6
                                          else f" | MISMATCH vs Milestone 1 {exp_p:.4f}")
        preds.append({"id": case["id"], "label": case["label"], "probability": pred.probability,
                      "class": pred.label, "actual": (actual or {}).get("Position_Text"), "facts": len(out.facts)})
        team = next((f.rows[0].get("Constructor", "") for f in out.facts if f.template == "constructor_stats"
                     and f.rows), "")
        fig = Predictor.plot(pred)
        fig.savefig(OUT / "plots" / f"{case['id']}.png", dpi=130)
        print(f"\n[{case['id']}] {case['label']}: {100 * pred.probability:.1f}% -> {pred.label}"
              f"{'' if actual is None else ' | actual finish ' + str(actual.get('Position_Text'))}{check}")
        print("   top: " + "; ".join(f"{c['label']} {c['effect_pp']:+.1f}pp" for c in pred.contributions[:4]))
        for spec in specs:
            for mode in modes:
                a = explain(llm, spec, out.context, mode=mode)
                m = explanation_fidelity(a.text, pred, team=team) if a.ok else {}
                bad = explanation_unsupported_numbers(a.text, out.context) if a.ok else []
                rows.append({"id": case["id"], "case": case["label"], "model": spec.id, "mode": mode, "ok": a.ok,
                             "probability": round(pred.probability, 4), "class": pred.label,
                             "fidelity": m.get("fidelity"), "coverage": m.get("coverage"),
                             "probability_stated": m.get("probability_stated"), "causal_hint": m.get("causal", ""),
                             "unsupported_numbers": " ".join(bad), "detail": m.get("detail", ""),
                             "latency_ms": a.latency_ms, "input_tokens": a.input_tokens,
                             "output_tokens": a.output_tokens, "explanation": a.text, "error": a.error_detail})
                print(f"   {spec.id:<18} {mode:<4} fid={m.get('fidelity')} "
                      f"{'API ERROR: ' + a.error_detail[:80] if not a.ok else m.get('detail', '')}"
                      f"{' | numbers not in context: ' + ' '.join(bad) if bad else ''}")
    write(rows, preds, specs, modes, args.sheet_mode)


def write(rows, preds, specs, modes, sheet_mode):
    with (OUT / "explanations.csv").open("w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    mean = lambda xs: round(statistics.mean(xs), 4) if xs else None
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["mode"])].append(r)
    classes = {p["class"] for p in preds}
    L = ["# Prediction explanations", "",
         f"{len(preds)} cases; predicted classes present: {sorted(classes)} "
         f"({'OK' if {'podium', 'no podium'} <= classes else 'MISSING one class - add a case'}).", "",
         "| Case | Probability | Predicted | Actual finish | Graph facts |", "|---|---|---|---|---|"]
    L += [f"| {p['label']} | {100 * p['probability']:.1f}% | {p['class']} | {p['actual'] or '-'} | {p['facts']} |" for p in preds]
    L += ["", "| Model | Mode | Explanation fidelity | Coverage of top-3 | Probability stated | Invented numbers | Causal wording | Mean latency (ms) | Mean input tok | Mean output tok | API failures |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (m, mode), g in sorted(groups.items()):
        ok = [r for r in g if r["ok"]]
        pct = lambda x: "-" if x is None else f"{x:.1%}"
        L.append(f"| {m} | {mode} | {pct(mean([r['fidelity'] for r in ok]))} | {pct(mean([r['coverage'] for r in ok]))} | "
                 f"{pct(mean([1.0 if r['probability_stated'] else 0.0 for r in ok]))} | "
                 f"{pct(mean([1.0 if r['unsupported_numbers'] else 0.0 for r in ok]))} | "
                 f"{pct(mean([1.0 if r['causal_hint'] else 0.0 for r in ok]))} | "
                 f"{mean([r['latency_ms'] for r in ok]) or '-'} | {mean([r['input_tokens'] for r in ok]) or '-'} | "
                 f"{mean([r['output_tokens'] for r in ok]) or '-'} | {len(g) - len(ok)} |")
    L += ["", "Fidelity = share of the 3 strongest local contributions that the explanation names with the right "
              "direction (up / down). Coverage = share it names at all."]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    picked = [r for r in rows if r["mode"] == sheet_mode and r["id"] in {p["id"] for p in preds[:4]}]
    with (OUT / "qualitative_sheet_explanations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet_id", "intent", "question_type", "question", "model", "answer", "rater1_fluency_1to5",
                    "rater2_fluency_1to5", "rater1_causal_YN", "rater2_causal_YN", "auto_causal_hint"])
        for i, r in enumerate(picked, 1):
            w.writerow([f"E{i}", "podium_prediction", "explanation", r["case"], r["model"], r["explanation"],
                        "", "", "", "", r["causal_hint"]])
    print("\n" + "\n".join(L))
    print(f"\nQualitative sheet: {len(picked)} explanation items ({sheet_mode}-shot) -> "
          f"{OUT}/qualitative_sheet_explanations.csv (4 per model; with the 36 answers = 40 per model)")


if __name__ == "__main__":
    main()
