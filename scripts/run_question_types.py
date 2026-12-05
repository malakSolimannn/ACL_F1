"""
Run the 4 question types of every intent end to end (router -> template -> Neo4j) and write
the report table "Question types and examples" to docs/question_types_results.md.

    python -m scripts.run_question_types

Slots are written by hand here (refs, resolved to ids from the graph), so this tests
retrieval on its own. Once entity extraction exists, the same questions go through it instead.
"""
import json
from pathlib import Path

from src.kg.db import KGClient
from src.kg.intents import INTENTS, QUESTION_TYPES
from src.kg.router import retrieve
from scripts._ids import load_ids

# question text -> slots ("d:" driverRef, "t:" constructorRef, "c:" circuitRef)
SLOTS = {
    "How many podiums did Leclerc get in 2022?": {"driverId": "d:leclerc", "year": 2022},
    "How many races did Vettel win in his career?": {"driverId": "d:vettel"},
    "How many wins did Hamilton have at Silverstone before 2020?": {"driverId": "d:hamilton", "circuitId": "c:silverstone", "yearTo": 2019},
    "Show Verstappen's points per season from 2019 to 2023": {"driverId": "d:max_verstappen", "yearFrom": 2019, "yearTo": 2023},
    "How reliable was Williams between 2014 and 2021?": {"constructorId": "t:williams", "yearFrom": 2014, "yearTo": 2021},
    "How many points did Ferrari score in 2022?": {"constructorId": "t:ferrari", "year": 2022},
    "How many races has McLaren won since 2010?": {"constructorId": "t:mclaren", "yearFrom": 2010},
    "Show Red Bull's points per season from 2010 to 2014": {"constructorId": "t:red_bull", "yearFrom": 2010, "yearTo": 2014},
    "Who finished ahead more often, Norris or Ricciardo at McLaren?": {"driverId": "d:norris", "driverId2": "d:ricciardo", "constructorId": "t:mclaren"},
    "Compare Hamilton and Bottas as teammates": {"driverId": "d:hamilton", "driverId2": "d:bottas"},
    "Did Vettel or Leclerc finish ahead more often in 2020?": {"driverId": "d:vettel", "driverId2": "d:leclerc", "year": 2020},
    "Hamilton vs Verstappen head to head": {"driverId": "d:hamilton", "driverId2": "d:max_verstappen"},
    "Who won the 2019 German Grand Prix?": {"raceName": "German Grand Prix", "year": 2019},
    "Who was on the podium at the 2021 Abu Dhabi Grand Prix?": {"raceName": "Abu Dhabi Grand Prix", "year": 2021},
    "Who finished fifth at Monza in 2020?": {"circuitId": "c:monza", "year": 2020, "position": 5},
    "Who set the fastest lap in the 2023 British Grand Prix?": {"raceName": "British Grand Prix", "year": 2023},
    "Where is the Hungaroring?": {"circuitId": "c:hungaroring"},
    "How many Grands Prix have been held at Spa?": {"circuitId": "c:spa"},
    "When was the first race at Suzuka?": {"circuitId": "c:suzuka"},
    "Who has won the most races at Monaco?": {"circuitId": "c:monaco"},
    "Which driver gained the most places from the grid at Monza in 2021?": {"circuitId": "c:monza", "year": 2021},
    "Who took pole for the 2022 Monaco Grand Prix?": {"raceName": "Monaco Grand Prix", "year": 2022},
    "How many times did Albon reach Q3 in 2023?": {"driverId": "d:albon", "year": 2023},
    "Who had the most poles in 2014?": {"year": 2014},
    "What was the fastest pit stop at the 2023 Qatar Grand Prix?": {"raceName": "Qatar Grand Prix", "year": 2023},
    "How many pit stops did each driver make in the 2021 Hungarian Grand Prix?": {"raceName": "Hungarian Grand Prix", "year": 2021},
    "What was the average number of stops at the 2022 Dutch Grand Prix?": {"raceName": "Dutch Grand Prix", "year": 2022},
    "How many times did Russell pit in 2023?": {"driverId": "d:russell", "year": 2023},
    "Who scored the most points in 2016?": {"year": 2016},
    "Which constructor scored the most points in 2009?": {"year": 2009},
    "How many drivers raced in 2012?": {"year": 2012},
    "Which drivers changed teams between 2020 and 2021?": {"yearFrom": 2020, "yearTo": 2021},
    "What nationality is Hulkenberg?": {"driverId": "d:hulkenberg"},
    "When was Fernando Alonso born?": {"driverId": "d:alonso"},
    "Which teams did Sergio Perez drive for?": {"driverId": "d:perez"},
    "What is Lando Norris's car number?": {"driverId": "d:norris"},
}


def resolve(slots, D, T, C):
    out = {}
    for k, v in slots.items():
        if isinstance(v, str) and v[:2] in ("d:", "t:", "c:"):
            v = {"d:": D, "t:": T, "c:": C}[v[:2]][v[2:]]
        out[k] = v
    return out


def short(rows, n=2):
    return "; ".join(", ".join(f"{k}={v}" for k, v in list(r.items())[:6]) for r in rows[:n])


def main():
    client = KGClient.from_config("config.txt")
    D, T, C = load_ids(client)
    lines = ["| Intent | Question type | Entities needed | Example question | Template(s) | Result (first rows) |",
             "|---|---|---|---|---|---|"]
    dump = []
    for intent, types in QUESTION_TYPES.items():
        needed = ", ".join(INTENTS[intent]["slots_required"])
        for qtype, question, _ in types:
            slots = resolve(SLOTS[question], D, T, C)
            r = retrieve(client, intent, slots, question)
            runs = [x for x in r.runs if x.template != "resolve_race"]
            templates = " + ".join(x.template for x in runs) or "-"
            result = r.message if r.status != "ok" else short(runs[0].rows)
            print(f"[{r.status:<7}] {intent:<24} {question}\n          {templates}: {result}")
            lines.append(f"| {intent} | {qtype} | {needed} | {question} | {templates} | {result} |")
            dump.append({"intent": intent, "type": qtype, "question": question, "slots": slots,
                         "status": r.status, "notes": r.notes,
                         "runs": [{"template": x.template, "params": x.params, "rows": x.rows} for x in runs]})
    Path("docs").mkdir(exist_ok=True)
    Path("docs/question_types_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path("logs").mkdir(exist_ok=True)
    Path("logs/question_types_results.json").write_text(json.dumps(dump, indent=2, default=str))
    client.close()
    print("\nWrote docs/question_types_results.md and logs/question_types_results.json")


if __name__ == "__main__":
    main()
