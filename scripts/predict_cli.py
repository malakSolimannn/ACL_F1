"""
Run the prediction path from the terminal.

    python -m scripts.predict_cli "Predict Norris at the 2024 Miami Grand Prix starting from P3"
    python -m scripts.predict_cli --manual grid=14 field_size=20 quali_pos=14 ...   (missing ones = not available)
    python -m scripts.predict_cli --spec           # the manual form: labels, units, valid ranges, help

Shows the form values and where each came from, refusals, the probability and class, the actual finish,
the strongest contributions, LIME, pre-race graph facts and the explanation; saves the plot to logs/.
"""
import argparse
from pathlib import Path

from src.kg.db import KGClient
from src.kg.router import retrieve
from src.llm.client import LLMClient
from src.llm.config import default_pair, load_keys, load_models
from src.nlp.factory import build_preprocessor
from src.nlp.session import SessionState
from src.predict.explain import explain
from src.predict.features import FIELD, RAW_INPUTS
from src.predict.model import Predictor
from src.predict.service import PredictionService


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("message", nargs="?")
    ap.add_argument("--manual", nargs="*")
    ap.add_argument("--spec", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--mode", default="few")
    args = ap.parse_args()
    kg = KGClient.from_config("config.txt")
    pre, gaz = build_preprocessor("rules", kg)
    svc = PredictionService(kg, gaz)
    if args.spec:
        for f in svc.form_spec():
            print(f"{f['label']:<40} {f['kind']:<6} {f['min']}–{f['max']} {f['unit']:<20} "
                  f"{'REQUIRED' if f['required'] else ''}\n      {f['help']}\n      range: {f['justification']}")
        return
    if args.manual is not None:
        given = dict(kv.split("=", 1) for kv in args.manual)
        fields = {k: ({"value": float(given[k]), "source": "you"} if k in given else {"value": None, "source": "not available"})
                  for k in RAW_INPUTS}
        info = {}
    else:
        p = pre.process(args.message, SessionState())
        r = retrieve(kg, p.intent, p.slots, p.keyword_text) if p.status == "ok" else None
        if p.intent != "podium_prediction" or r is None or r.status != "prediction":
            print(f"Not a prediction request ({p.status} / {p.intent}): {p.message or (r.message if r else '')}")
            return
        fields, info = svc.prefill_from_chat(p, r)
        if info.get("note"):
            print("NOTE:", info["note"])
    print("\nFORM  (gray = not given by you)")
    for k, v in fields.items():
        tag = "" if v["source"] == "you" else f"   [gray: {v['source']}]"
        print(f"  {FIELD[k].label:<40} {v['value']}{tag}")
    out = svc.run(fields, info)
    if out.errors:
        print("\nREFUSED - no probability:")
        for e in out.errors:
            print("  -", e)
        return
    pred = out.prediction
    print(f"\nPODIUM PROBABILITY {100 * pred.probability:.1f}%  ->  {pred.label.upper()}  (threshold {pred.threshold:.2f})")
    if out.actual:
        print(f"ACTUAL FINISH: {out.actual.get('Position_Text')} ({out.actual.get('Status', '')})  - shown only, never used")
    print("Strongest contributions:")
    for c in pred.contributions[:6]:
        print(f"  {c['direction']:<4} {c['label']:<40} = {c['value']}  ({c['effect_pp']:+.1f} pp, SHAP {c['shap']:+.3f})")
    print("LIME:", "; ".join(f"{a} {w:+.3f}" for a, w in pred.lime[:5]), f"(R² {pred.lime_r2})")
    for run in out.facts:
        print(f"Graph fact [{run.template}] {run.params}: {run.rows[0]}")
    Path("logs").mkdir(exist_ok=True)
    Predictor.plot(pred).savefig("logs/prediction_plot.png", dpi=130)
    print("Plot saved to logs/prediction_plot.png")
    ids = [args.model] if args.model else default_pair()[:1]
    spec = next(s for s in load_models(only_enabled=False) if s.id == ids[0])
    a = explain(LLMClient(load_keys()), spec, out.context, mode=args.mode)
    print(f"\n[{spec.id}]{' ' + a.display_error if a.display_error else ''}\n{a.text}")


if __name__ == "__main__":
    main()
