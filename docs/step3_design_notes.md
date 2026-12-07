# Step 3 - LLM layer: design notes (for the report)

## Grounded-answer prompt (src/llm/prompts.py)
* **Persona**: "Pit Wall", the statistics engineer of an F1 fan assistant - friendly with fans, strict about facts.
* **Context**: the question, the detected intent, the extracted entities (names, not ids), the SCOPE of the
  figures (the template's description: e.g. "points exclude sprints"), router notes (e.g. "they were never
  teammates, rows compare all shared races") and the retrieved rows (max 10 per template, one JSON row per line).
* **Task**: only the context; quote numbers exactly (no rounding, no arithmetic); no count or name outside the
  context; say when the context is insufficient; state the scope; 1-3 conversational sentences.
* **Few-shot**: three worked examples before the real context - a single value (Raikkonen 2005), a list
  (2009 Brazilian GP podium) and a question the rows cannot answer (lap time) - entities not in the QA test set.
* **v2 (the improvement, chosen from the first run)**: v1's weakest metric was insufficient-context handling
  (GPT-OSS 120B 0% few-shot / 33% zero-shot, GPT-OSS 20B 0% zero-shot / 33% few-shot; Qwen 100%).
  The GPT-OSS models answered the part of a question the rows covered and silently skipped the rest.
  v2 changes ONLY the task: a mandatory COVERAGE CHECK - split the question into what it asks, map each part
  to a RESULTS column, never let one column stand in for another quantity (Wins is not laps led,
  Avg_Stops_Per_Race is not a duration), and open with "The knowledge graph results don't include ..." when a
  part is not covered. Context and examples are identical, so the change is attributable.

## Models (config/models.json)
Groq free tier (Dec 2026): the Llama 3.x models were retired in August 2026, so the comparison mixes
* OpenAI GPT-OSS 120B (MoE, large) and GPT-OSS 20B (MoE, small) - same family, two sizes,
* Alibaba Qwen 27B (dense) - a second family.
Optional fourth family: Meta Llama 3.2 3B run locally with Ollama, or Google Gemini Flash-Lite (free key).
Reasoning is kept low / off (`reasoning_effort`) so latency stays chat-like; the hidden reasoning is still
counted in the output tokens Groq reports.

## Failure behaviour
A missing key, network error, HTTP error or empty answer never raises. The UI shows only
"API connection error" and the answer falls back to a direct reading of the retrieved rows (the facts
without a language model). The real error is written to the log only.

## Logging (src/llm/turnlog.py -> logs/turns.jsonl)
message, status, intent (+ source, classifier scores), entities, slots, cache before/after, template,
Cypher, parameters, rows, prompt (all messages), answer, model, mode, prompt version, latency, input /
output / reasoning tokens.

## Evaluation (scripts/eval_llm.py)
* QA set: 51 items - 36 (4 question types x 9 retrieval intents), 4 follow-ups, 2 ambiguous-name,
  4 out-of-scope, 2 empty-result, 3 insufficient-context. Gold facts = rows of the correct template at
  evaluation time.
* Same prompt and same retrieved context for every model; zero-shot and few-shot on the same rows.
* Metrics: correctness (gold key numbers/names quoted in their original form), faithfulness (no number
  and no driver/team/circuit/race outside the context), insufficient-context handled, out-of-scope refusal
  (system), mean latency, mean input/output tokens. Explanation fidelity: step 4.
* Error analysis by stage: intent, entity, query (pipeline), model misread the rows, hallucination, api.
* Qualitative sheet: every model's answer to the 36 question-type items (+4 prediction explanations in
  step 4 = 40), 1-5 fluency for two raters and a causal-language flag; an automatic causal hint helps.
* Before/after: run v1, pick the weakest metric, run v2 (or another fix), `compare_runs v1 v2`.
* Answers are cached (logs/llm_cache.jsonl) so reruns do not spend the free-tier quota.

## Fix found while building step 3
A bare follow-up ("And 2018?" after "Who won the 2019 German Grand Prix?") reached the router without the
words "who won", so it returned the podium instead of the winner. The pipeline now keeps the wording of the
question the cached intent came from (`keyword_text`), and the router reads its keywords from that.

## Fixes after the first run (v1)
* Latency included rate-limit waits (Qwen few-shot showed 9.9 s): the timer now covers only the answered
  request; waits are recorded separately (`waited_s`). `--refresh` re-measures cached answers.
* "Insufficient" had only 3 items, so one answer moved the metric by 33 points: 5 more items were added
  (8 in total), and v1 was re-run on them before v2, so both runs use the same 56 items.
* QA item "Hamilton vs Verstappen head to head" was ambiguous by design (Max or Jos Verstappen, no season):
  the system correctly asked which one; the item now says "Lewis Hamilton vs Max Verstappen".
* Lists inside rows (race names of a circuit, stop laps, teams) are now ordered in Cypher, so the gold run
  and the pipeline run always return identical rows.

## Fixes found by reading the v1 / v2 answers (applied to BOTH runs, then both re-run)
* **Metric**: "don’t include" (curly apostrophe, typical of GPT-OSS) was not recognised as an
  insufficient-context answer, so GPT-OSS was under-scored. Fixed; re-scoring cached answers costs nothing.
* **Entity (pipeline)**: the word "driver" matched the surname of Paddy Driver (1963-1974).
  "Which driver gained the most places..." put "Paddy Driver" in the prompt (models answered about him) and
  "...did each driver make..." filtered the pit stops to him (empty result, the only pipeline failure).
  Ordinary F1 words (driver, stuck, winner, lap, ...) now only match together with a first name.
* **Prompt context**: a bare follow-up ("And in 2020?") reached the model alone, and few-shot models took the
  worked examples for the earlier conversation ("results don't include lap times"); "Michael" (answer to
  "which Schumacher?") reached the model as the question. Now the context carries FOLLOW-UP TO: <earlier
  question>, a clarification passes the original question, and few-shot examples are labelled
  "WORKED EXAMPLE - not part of the fan's conversation".
* **New metric - needless caveat**: v2 makes models say "the results don't include ..." even on questions
  the rows answer fully (e.g. a nationality). It is measured on answerable items so the trade-off is visible.
