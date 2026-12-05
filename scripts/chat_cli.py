"""
Try the assistant in the terminal (no LLM yet): preprocessing + graph retrieval.

    python -m scripts.chat_cli                  # deployed classifier
    python -m scripts.chat_cli --classifier embedding

Shows for every message: status, intent (and where it came from), entities, the cache,
the template, its parameters and the first rows. Type 'quit' to stop, 'reset' to clear the cache.
"""
import argparse

from src.kg.db import KGClient
from src.kg.router import retrieve
from src.nlp.factory import DEPLOYED_CLASSIFIER, build_preprocessor
from src.nlp.session import SessionState


def show_turn(message, pre, gaz, client, state):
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
        return p, None
    r = retrieve(client, p.intent, p.slots, message)
    print(f"  cache  : {state.readable(gaz)}")
    for run in r.runs:
        print(f"  query  : {run.template} {run.params}  ({len(run.rows)} rows, {run.latency_ms} ms)")
        for row in run.rows[:5]:
            print(f"           {row}")
    if r.status in ("clarify", "empty", "out_of_scope"):
        print(f"  ASSISTANT: {r.message}")
    elif r.status == "prediction":
        print(f"  ASSISTANT: (prediction view opens with {p.slots}; race: {r.race})")
    for n in r.notes:
        print(f"  scope  : {n}")
    return p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", default=DEPLOYED_CLASSIFIER, choices=["rules", "embedding"])
    args = ap.parse_args()
    client = KGClient.from_config("config.txt")
    pre, gaz = build_preprocessor(args.classifier, client)
    state = SessionState()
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
            show_turn(msg, pre, gaz, client, state)
    client.close()


if __name__ == "__main__":
    main()
