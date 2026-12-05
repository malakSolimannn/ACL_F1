# F1 Graph-RAG Assistant (Milestone 3)

Status: **steps 1-2 done** — retrieval layer (templates, router, M1 model export) and input
preprocessing (entity extraction, two intent classifiers, session cache). LLM layer, prediction
view and the Streamlit app come next.

## Repository layout

```
config.txt                 Neo4j credentials (NOT committed; copy config.example.txt)
artifacts/m1/              saved Milestone 1 model + preprocessing (from the export cell)
m1_export/                 cell to paste at the end of the Milestone 1 notebook
src/kg/intents.py          11 intents, slot contract, 4 question types per intent
src/kg/templates.py        33 parameterised Cypher templates (+ subgraph queries)
src/kg/db.py               Neo4j client: parameter validation, rows, subgraph extraction
src/kg/router.py           intent + slots + message -> template(s), clarifications, fallbacks
src/nlp/gazetteer.py       every driver / team / circuit / race name and alias, built from the graph
src/nlp/entities.py        entity extraction: names, aliases, seasons, positions, ambiguity
src/nlp/intent_rules.py    intent classifier 1: keyword + paraphrase patterns
src/nlp/intent_embed.py    intent classifier 2: embedding similarity (MiniLM), min score + margin
src/nlp/intent_examples.py example phrasings per intent (what the classifiers are built from)
src/nlp/scope.py           out-of-scope rules and follow-up detection (shared by both classifiers)
src/nlp/session.py         session entity cache: follow-ups replace only the slot they name
src/nlp/pipeline.py        message + session -> intent + slots, or a clarifying question
data/intent_test_set.csv   98 labelled questions (>= 4 per intent) for the intent comparison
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

## Step 2 commands

| What | Command |
|---|---|
| Build the name index from the graph (once) | `python -m scripts.build_gazetteer` |
| Compare the two intent classifiers (accuracy + confusion matrices) | `python -m scripts.eval_intents` |
| Scripted conversations on the live graph | `python -m scripts.check_nlp_live` |
| Chat in the terminal (no LLM yet) | `python -m scripts.chat_cli` |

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
