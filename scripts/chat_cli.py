"""
Try the assistant in the terminal: preprocessing + graph retrieval + two language models.

    python -m scripts.chat_cli                                   # default model pair, few-shot
    python -m scripts.chat_cli --models gpt-oss-20b,qwen3.8-27b --mode zero
    python -m scripts.chat_cli --no-llm                          # retrieval only

Shows for every message: status, intent, entities, cache, template, parameters, first rows,
then both models' answers. Every turn is logged to logs/turns.jsonl.
'quit' to stop, 'reset' to clear the cache.
"""
import argparse

from src.app.core import DEPLOYED_PROMPT
from src.kg.db import KGClient
from src.kg.router import retrieve
from src.llm.answer import build_context, generate_answer
from src.llm.client import LLMClient
from src.llm.config import default_pair, load_keys, load_models
from src.llm.turnlog import TurnLogger
from src.predict.explain import explain
from src.predict.features import FIELD
from src.nlp.factory import DEPLOYED_CLASSIFIER, build_preprocessor
from src.nlp.session import SessionState


def show_prediction(p, r, svc, llm, specs, mode):
    """Chat -> prediction view: pre-filled form (gray = not from you), probability, class, actual finish, explanation."""
    fields, info = svc.prefill_from_chat(p, r)
    if info.get("note"):
        print(f"  note   : {info['note']}")
    print("  FORM (gray = not given by you):")
    for k, v in fields.items():
        tag = "" if v["source"] == "you" else f"  [gray: {v['source']}]"
        print(f"     {FIELD[k].label:<40} {v['value']}{tag}")
    out = svc.run(fields, info)
    if out.errors:
        print("  REFUSED (no probability): " + " | ".join(out.errors))
        return out, []
    pred = out.prediction
    print(f"  PODIUM PROBABILITY {100 * pred.probability:.1f}% -> {pred.label.upper()} (threshold {pred.threshold:.2f})"
          + (f" | actual finish {out.actual['Position_Text']}" if out.actual else ""))
    print("  top    : " + "; ".join(f"{c['label']} {c['effect_pp']:+.1f}pp" for c in pred.contributions[:4]))
    answers = []
    for spec in specs:
        a = explain(llm, spec, out.context, mode=mode)
        answers.append(a)
        print(f"\n  [{spec.id}]{' ' + a.display_error if a.display_error else ''}\n  {a.text}")
    return out, answers


def show_turn(message, pre, gaz, client, state, llm=None, specs=(), mode="few", logger=None, svc=None):
    p = pre.process(message, state)
    print(f"  status : {p.status}")
    if p.intent:
        print(f"  intent : {p.intent}  (from {p.intent_source}{', follow-up' if p.followup else ''})")
    if p.extraction is not None and p.extraction.mentions:
        print("  found  : " + "; ".join(f"{m['text']} -> {m['name']} ({m['type']})" for m in p.extraction.mentions))
    for n in p.notes:
        print(f"  note   : {n}")
    if p.status != "ok":
        print(f"  ASSISTANT: {p.message}")
        print(f"  cache  : {state.readable(gaz)}")
        if logger:
            logger.log(message, p, None, (), gaz)
        return p, None
    r = retrieve(client, p.intent, p.slots, p.keyword_text)
    print(f"  cache  : {state.readable(gaz)}")
    for run in r.runs:
        print(f"  query  : {run.template} {run.params}  ({len(run.rows)} rows, {run.latency_ms} ms)")
        for row in run.rows[:5]:
            print(f"           {row}")
    if r.status in ("clarify", "empty", "out_of_scope"):
        print(f"  ASSISTANT: {r.message}")
    elif r.status == "prediction":
        if svc is None:
            print(f"  ASSISTANT: (prediction view opens with {p.slots}; race: {r.race}) - artifacts/m1 not loaded")
        else:
            out, pans = show_prediction(p, r, svc, llm, specs, mode)
            if logger:
                ctx = out.context or {}
                logger.log(message, p, r, pans, gaz, extra={"prediction": {
                    "errors": out.errors, "probability": ctx.get("probability"), "class": ctx.get("predicted"),
                    "actual": out.actual, "inputs": ctx.get("inputs"), "up": ctx.get("up"), "down": ctx.get("down"),
                    "facts": [{"template": f.template, "params": f.params, "rows": f.rows} for f in out.facts]}})
            return p, r
    for n in r.notes:
        print(f"  scope  : {n}")
    answers = []
    if r.status == "ok" and llm is not None:
        ctx = build_context(message, p, r, gaz)
        for spec in specs:
            a = generate_answer(llm, spec, ctx, mode=mode, version=DEPLOYED_PROMPT)
            answers.append(a)
            head = f"[{spec.id}]" + (f" {a.display_error}" if a.display_error else f" {a.latency_ms:.0f} ms, {a.input_tokens} in / {a.output_tokens} out tokens")
            print(f"\n  {head}\n  {a.text}")
    if logger:
        logger.log(message, p, r, answers, gaz)
    return p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", default=DEPLOYED_CLASSIFIER, choices=["rules", "embedding"])
    ap.add_argument("--models", help="two model ids from config/models.json (default: default_pair)")
    ap.add_argument("--mode", default="few", choices=["zero", "few"])
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()
    client = KGClient.from_config("config.txt")
    pre, gaz = build_preprocessor(args.classifier, client)
    state = SessionState()
    llm, specs = None, []
    if not args.no_llm:
        llm = LLMClient(load_keys())
        ids = args.models.split(",") if args.models else default_pair()
        specs = [s for s in load_models(only_enabled=False) if s.id in ids]
        print("Models:", ", ".join(s.id for s in specs), f"({args.mode}-shot)")
    logger = TurnLogger()
    try:
        from src.predict.service import PredictionService
        svc = PredictionService(client, gaz)
    except FileNotFoundError as e:
        svc = None
        print("Prediction view disabled:", e)
    print(f"F1 assistant - preprocessing + retrieval ({args.classifier} classifier). 'quit' to exit, 'reset' to clear.")
    while True:
        try:
            msg = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() in ("quit", "exit"):
            break
        if msg.lower() == "reset":
            state = SessionState()
            print("  cache cleared")
            continue
        if msg:
            show_turn(msg, pre, gaz, client, state, llm, specs, args.mode, logger, svc)
    client.close()


if __name__ == "__main__":
    main()
