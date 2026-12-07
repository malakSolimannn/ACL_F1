# Step 5 - Streamlit application: design notes (for the report)

## Structure
* `src/app/core.py` (no Streamlit code): `Assistant.chat()` runs one turn - preprocessing (intent, entities,
  cache, clarification) -> retrieval -> both chosen models on the same prompt and results -> trace + log.
  `Assistant.predict()` runs one prediction - validation -> saved model + live SHAP/LIME -> pre-race facts
  -> both models' explanations -> log. Tested like the rest of the pipeline (tests/test_app.py).
* `app.py` only draws: sidebar (view, two models, zero/few-shot, entity cache, reset), chat view,
  prediction view. The app itself is tested headless with Streamlit's AppTest (chat, follow-up,
  refusal without trace, chat -> prediction, Predict, out-of-range refusal, missing required value).

## Brief checklist (Section 5)
| Requirement | Where |
|---|---|
| History incl. clarifying questions in one thread | chat messages; the clarifying question is an assistant turn |
| Two models, labelled, same question and results | two columns, header = model id; `generate_answer` with the same context |
| Key missing / call fails -> facts + "API connection error" only | `Answer.display_error`; the column shows the direct reading of the rows |
| Trace: intent + entities | *Retrieval trace* expander: intent (+ source, follow-up), entity table |
| Subgraph: drawing, node table, edge table, statements | tabs per graph-shaped query (`run_subgraph`, Graphviz) |
| Value answers -> just the value | *Value* tab (metrics for one row) |
| Cypher + parameters, raw results | *Cypher* and *Raw results* tabs |
| Out-of-domain refusal, no trace | statuses `out_of_scope` / `rephrase` render the refusal only |
| Entity cache visible | sidebar (live) + *cache before / after* and "taken from the entity cache" in the trace |
| Prediction pre-filled from chat, gray defaults, editable, Predict | the chat switches the view; gray = CSS on keyed containers, black once edited |
| Manual input with types, ranges, units, help, refusal | number inputs with unit, help, visible valid range, *not available* tick; validation in `features.validate` |
| Probability, class, actual finish | metrics row; the actual finish is display only |
| Explanation plot beside the LLM explanation | left column SHAP (top) + LIME (bottom), right column both models' explanations |
| Logging | chat turns and prediction turns -> logs/turns.jsonl |

## Design choices
* Deployed prompt v2 + few-shot (step 3 results); the user can switch to zero-shot in the sidebar.
* The form does not clamp values: an out-of-range value is typed, then refused with a message, so the
  validation is visible (the brief asks for refusal, not silent clamping).
* Optional inputs that did not exist before the race (standings in round 1) are ticked *not available*;
  the model handles them as missing, as in Milestone 1.

## Look and feel (`.streamlit/config.toml` + the style block in app.py)
* **Colour carries meaning, as on F1 timing screens.** Purple (fastest lap) is the single accent: actions,
  the intent chip, the podium fill. Green = an input pushed the podium chance up, amber = pushed it down
  (the SHAP/LIME bars use the same two colours as the explanation). Asphalt grey = the sidebar and the
  finishing-position badge.
* **Type:** Titillium Web (the face long used in F1 broadcast graphics) for text and headings,
  JetBrains Mono only for Cypher.
* **One bold element:** the prediction result is a track bar with a chequered *podium line* at the
  Milestone 1 threshold (34%); the fill is purple past the line and grey below it, next to the actual
  finish as a timing-tower badge (P1, DNF...).
* **Your values vs pre-filled:** your values are white fields, pre-filled ones grey with muted text; the
  legend shows a sample of each. Every field shows its valid range under it.
* **Two answers, one shape:** both models get the same card, a letter badge (A / B) and the model id, so the
  comparison reads side by side. "API connection error" is a small red tag above the fallback text.
* Session memory in the sidebar is shown as chips (intent in purple), and the trace shows the cache before
  and after with the reused entries highlighted.
