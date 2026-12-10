# F1 Graph-RAG Assistant (Milestone 3)

A Formula 1 assistant that answers questions from the Milestone 2 Neo4j knowledge graph (Graph-RAG with
fixed Cypher templates and two language models side by side) and explains podium predictions of the
saved Milestone 1 model.

**Report:** [`docs/Milestone3_Report.pdf`](docs/Milestone3_Report.pdf) - architecture, question types, intent
comparison, LLM comparison, qualitative sheet, error analysis, before-and-after, improvements, limitations.

## Run the application

```bash
pip install -r requirements.txt          # Streamlit 1.50 or newer: pip install -U streamlit
streamlit run app.py                     # opens http://localhost:8501
```

`config.txt` (not committed) must hold the Neo4j `URI`, `USERNAME`, `PASSWORD` and `GROQ_API_KEY`.
Without a key the app still works: each answer column shows "API connection error" and the facts read
directly from the retrieved results.

* **Chat view** - ask a question; both chosen models answer side by side (labelled by model id).
  Open *Retrieval trace* to see the intent, the extracted entities, the entity cache before / after,
  the subgraph (drawing, node table, edge table, relationship statements) or the value, the Cypher query,
  its parameters and the raw rows. Out-of-domain questions get a refusal and no trace.
  The sidebar shows the entity cache, so "And in 2020?" visibly reuses the previous driver or team.
* **Prediction view** - ask "Predict Norris at the 2024 Miami Grand Prix starting from P3" in the chat
  (the view opens pre-filled: black = your values, gray = race data or typical values), or fill the
  manual form. Press Predict: probability, class, actual finish (when the race is known), the SHAP/LIME
  plot beside the language-model explanations. Missing or out-of-range values are refused with a message
  and no probability.
* Every turn (chat and prediction) is logged to `logs/turns.jsonl`: message, intent, entities, template,
  Cypher, results, prompt, answer, model, latency, tokens.

## Repository layout

```
app.py                     the Streamlit application (chat view + prediction view)
.streamlit/config.toml     the app's theme (colours, fonts)
src/app/core.py            integration: one chat turn / one prediction end to end, trace, logging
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
config/models.json         language models compared (provider, model id, family, size)
src/llm/client.py          one OpenAI-compatible client for Groq / Gemini / OpenRouter / Ollama
src/llm/prompts.py         grounded-answer prompt: persona, context, task; zero-/few-shot; v1 / v2
src/llm/answer.py          answer from one model, "API connection error" + direct reading on failure
src/llm/turnlog.py         logs every turn to logs/turns.jsonl
src/eval/metrics.py        correctness, faithfulness, insufficient-context, causal-wording hint
data/qa_test_set.json      56 QA items: 4 per intent, follow-ups, ambiguous, out of scope, empty, insufficient
src/predict/features.py    the 14 pre-race inputs: labels, units, help, data-justified ranges, validation, chat pre-fill
src/predict/model.py       saved Milestone 1 model: probability, class (0.34), live SHAP + LIME, plots
src/predict/facts.py       pre-race graph facts (races strictly before the scored race) + actual finish
src/predict/explain.py     explanation prompt (no causal wording), fallback
src/predict/service.py     the prediction path end to end (chat or manual)
data/explanation_cases.json 6 driver-and-race explanation cases (both predicted classes)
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
| Chat in the terminal | `python -m scripts.chat_cli` |

## Step 3 commands

| What | Command |
|---|---|
| Which model ids your keys can use | `python -m scripts.list_models` |
| LLM comparison, zero- vs few-shot (first run) | `python -m scripts.eval_llm` |
| Rerun with the improved prompt | `python -m scripts.eval_llm --prompt v2` |
| Before/after table | `python -m scripts.compare_runs v1 v2` |
| Chat with two models side by side | `python -m scripts.chat_cli --models gpt-oss-120b,qwen3.8-27b` |

## Step 4 commands

| What | Command |
|---|---|
| The manual form: labels, units, valid ranges | `python -m scripts.predict_cli --spec` |
| Predict from a chat message | `python -m scripts.predict_cli "Predict Norris at the 2024 Miami Grand Prix starting from P3"` |
| Predict from manual values | `python -m scripts.predict_cli --manual grid=14 field_size=20 quali_pos=14` |
| Explanation comparison + fidelity | `python -m scripts.eval_explanations` |

## Step 5 commands

| What | Command |
|---|---|
| The application | `streamlit run app.py` |
| App tests (core + the Streamlit app run headless) | `pytest -q tests/test_app.py` |
| Qualitative sheet summary (after both raters' scores are in the two sheets) | `python -m scripts.qualitative_summary` |

API keys go in `config.txt` (e.g. `GROQ_API_KEY=...`) or environment variables; `config.txt` is git-ignored.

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
