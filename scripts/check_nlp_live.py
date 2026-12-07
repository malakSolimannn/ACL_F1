"""
Scripted conversations through preprocessing + retrieval on YOUR graph (Section 1 of the brief).

    python -m scripts.check_nlp_live
    python -m scripts.check_nlp_live --classifier embedding

Each turn checks the status, the intent, the slots kept or replaced, and (where the answer is
well known) the first row. Ends with the number of problems; exit code 1 if any.
"""
import argparse
import sys

from src.kg.db import KGClient
from src.kg.router import retrieve
from src.nlp.factory import DEPLOYED_CLASSIFIER, build_preprocessor
from src.nlp.session import SessionState

FAILS = []

# (message, expected status, expected intent, check on slots / first row)
CONVERSATIONS = {
    "Brief follow-up examples": [
        ("How many wins did Hamilton have at Silverstone before 2020?", "ok", "driver_performance",
         lambda s, rows: rows and rows[0]["Wins"] == 6),
        ("And in 2020?", "ok", "driver_performance", lambda s, rows: s.get("year") == 2020 and "yearTo" not in s),
        ("What about Norris?", "ok", "driver_performance",
         lambda s, rows: s.get("year") == 2020 and rows and rows[0]["Driver"] == "Lando Norris"),
        ("2021?", "ok", "driver_performance", lambda s, rows: s.get("year") == 2021),
        ("What's the weather in Monza?", "out_of_scope", None, None),
        ("How many points did he score in 2019?", "ok", "driver_performance",
         lambda s, rows: rows and rows[0]["Driver"] == "Lando Norris"),
    ],
    "Ambiguous name": [
        ("How many points did Schumacher score in his career?", "clarify", "driver_performance", None),
        ("Michael", "ok", "driver_performance", lambda s, rows: rows and rows[0]["Driver"] == "Michael Schumacher"),
        ("And Mick?", "ok", "driver_performance", lambda s, rows: rows and rows[0]["Driver"] == "Mick Schumacher"),
    ],
    "Race facts and a follow-up": [
        ("Who won the 2019 German Grand Prix?", "ok", "race_results",
         lambda s, rows: rows and rows[0]["Driver"] == "Max Verstappen"),
        ("And 2018?", "ok", "race_results", lambda s, rows: rows and rows[0]["Driver"] == "Lewis Hamilton"),
        ("Who took pole?", "ok", "qualifying_grid", lambda s, rows: s.get("year") == 2018),
        ("What was the fastest pit stop?", "ok", "pit_stops", lambda s, rows: s.get("year") == 2018),
    ],
    "Missing entity -> clarification by the router": [
        ("Who won the race?", "clarify_router", "race_results", None),
        ("The 2021 Abu Dhabi Grand Prix", "ok", "race_results",
         lambda s, rows: rows and rows[0]["Driver"] == "Max Verstappen"),
    ],
    "Teams, comparisons, seasons": [
        ("How reliable was Williams between 2014 and 2021?", "ok", "constructor_performance",
         lambda s, rows: rows and rows[0]["Entries"] == 320),
        ("redbull points in 2022", "ok", "constructor_performance", lambda s, rows: rows and rows[0]["Constructor"] == "Red Bull"),
        ("Who finished ahead more often, Norris or Ricciardo at McLaren?", "ok", "head_to_head",
         lambda s, rows: rows and rows[0]["Shared_Races"] == 44),
        ("Which drivers changed teams between 2020 and 2021?", "ok", "season_history",
         lambda s, rows: rows and rows[0]["Drivers_Changed"] == 6),
        ("Where is the Hungaroring?", "ok", "circuit_facts", lambda s, rows: rows and rows[0]["Country"] == "Hungary"),
        ("When was Fernando Alonso born?", "ok", "driver_profile", lambda s, rows: rows and rows[0]["Date_Of_Birth"] == "1981-07-29"),
    ],
    "Refusals, empty results, prediction": [
        ("How much does Verstappen earn?", "out_of_scope", None, None),
        ("Who won the 2023 Brazilian sprint?", "out_of_scope", None, None),
        ("How many wins did Norris have at Monaco in 1990?", "empty", "driver_performance", None),
        ("Predict Norris at the 2024 Miami Grand Prix starting from P3", "prediction", "podium_prediction",
         lambda s, rows: s.get("grid") == 3),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", default=DEPLOYED_CLASSIFIER, choices=["rules", "embedding"])
    args = ap.parse_args()
    client = KGClient.from_config("config.txt")
    pre, gaz = build_preprocessor(args.classifier, client)

    for title, turns in CONVERSATIONS.items():
        print(f"\n=== {title}")
        state = SessionState()
        for msg, exp_status, exp_intent, check in turns:
            before = state.snapshot()
            p = pre.process(msg, state)
            status, rows = p.status, []
            if p.status == "ok":
                r = retrieve(client, p.intent, p.slots, p.keyword_text)
                status = {"ok": "ok", "clarify": "clarify_router"}.get(r.status, r.status)
                runs = [x for x in r.runs if x.template != "resolve_race"]
                rows = runs[0].rows if runs else []
                tmpl = runs[0].template if runs else "-"
            else:
                tmpl = "-"
            ok = status == exp_status and (exp_intent is None or p.intent == exp_intent)
            if ok and check is not None:
                ok = bool(check(p.slots, rows))
            if status == "out_of_scope":
                ok = ok and state.snapshot()["slots"] == before["slots"]       # cache untouched
            print(f"  {'PASS' if ok else 'FAIL'}  {msg}")
            print(f"        {status} | {p.intent} ({p.intent_source}) | {tmpl} | cache {state.readable(gaz)}")
            if rows:
                print(f"        {rows[0]}")
            if p.message:
                print(f"        assistant: {p.message[:110]}")
            if not ok:
                FAILS.append(f"{title}: {msg}")
    client.close()
    print(f"\n{len(FAILS)} problem(s).")
    for f in FAILS:
        print("  -", f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
