"""
Build artifacts/gazetteer.json (every driver, team, circuit and race name) from the knowledge graph.

    python -m scripts.build_gazetteer

Run it once (and again only if the graph changes). Commit the JSON: the app then starts
without four lookup queries, and teammates get the same names.
"""
from pathlib import Path

from src.kg.db import KGClient
from src.nlp.entities import EntityExtractor
from src.nlp.gazetteer import Gazetteer

OUT = Path("artifacts/gazetteer.json")


def main():
    client = KGClient.from_config("config.txt")
    g = Gazetteer.from_client(client)
    client.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    g.save(OUT)
    print(f"Saved {OUT}: {len(g.drivers)} drivers, {len(g.constructors)} constructors, "
          f"{len(g.circuits)} circuits, {len(g.races)} race names, {len(g.aliases)} aliases")

    ex = EntityExtractor(Gazetteer.from_json(OUT))
    print("\nSanity checks:")
    for q in ["How many wins did Hamilton have at Silverstone before 2020?",
              "How many points did Schumacher score?",
              "redbull reliability 2014-2021",
              "Who won the 2019 German GP?",
              "Norris or Ricciardo at McLaren",
              "Who won at the Red Bull Ring in 2020?",
              "Brazil GP 2022"]:
        e = ex.extract(q)
        amb = [(a["text"], [c[2] for c in a["candidates"]]) for a in e.ambiguities]
        print(f"  {q}\n     slots={e.slots}{'  ambiguous=' + str(amb) if amb else ''}{'  notes=' + str(e.notes) if e.notes else ''}")


if __name__ == "__main__":
    main()
