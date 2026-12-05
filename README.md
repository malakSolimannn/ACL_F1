# F1 Graph-RAG Assistant (Milestone 3)

Status: **step 1 done** — intents, slot contract, Cypher template library, retrieval router,
Milestone 1 model export. Chat UI, classifiers, LLM layer and prediction view come next.

## Repository layout

```
config.txt                 Neo4j credentials (NOT committed; copy config.example.txt)
artifacts/m1/              saved Milestone 1 model + preprocessing (from the export cell)
m1_export/                 cell to paste at the end of the Milestone 1 notebook
src/kg/intents.py          11 intents, slot contract, 4 question types per intent
src/kg/templates.py        33 parameterised Cypher templates (+ subgraph queries)
src/kg/db.py               Neo4j client: parameter validation, rows, subgraph extraction
src/kg/router.py           intent + slots + message -> template(s), clarifications, fallbacks
scripts/                   live checks against the graph
tests/                     offline tests (no database needed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp config.example.txt config.txt                       # then put the real URI / USERNAME / PASSWORD
```

## Step 1 commands

| What | Command |
|---|---|
| Offline tests (templates + router) | `pytest -q` |
| Every template on the live graph + cross-check vs Milestone 2 | `python -m scripts.check_templates_live --queries scripts/milestone2_queries.txt` |
| 36 question types end to end, writes the report table | `python -m scripts.run_question_types` |
| Saved model loads and reproduces Milestone 1 | `python -m scripts.check_m1_artifacts` |

## Facts for the README the brief asks for (keep these lines in the final README)

* **The graph schema is unchanged.** Same labels, relationship types and properties as Milestone 2.
  All templates are read-only (`MATCH` only); nothing was added to the graph.
* **Pre-race features** are not computed from the graph. Standings are not in the schema, so
  all 17 features come from the Milestone 1 CSV pipeline (`shift(1)` and previous-race joins,
  the same leakage rules as Milestone 1). They are exported once to
  `artifacts/m1/prerace_features.csv.gz` and the app reads that file. The model and its preprocessing
  (quali-gap cap, threshold, feature order) are loaded from `artifacts/m1/podium_model.joblib`
  and never retrained.
* **Refused questions:** anything outside Formula 1, and F1 questions the graph cannot answer:
  sprint races, lap-by-lap times, official standings tables (points here are Grand Prix points only),
  weather, money, opinions, anything after 2024.
