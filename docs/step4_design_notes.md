# Step 4 - podium prediction explainer: design notes (for the report)

## Input (Section 4.a) - src/predict/features.py
Two modes, one form of the 14 raw inputs of Milestone 1's predict_podium():
* **Chat**: the podium-prediction intent opens the prediction view. The router resolves the race; the form is
  filled from the message ("starting from P3" -> grid 3 [you]) and, for every other field, from that driver's
  **pre-race row of that race** in artifacts/m1/prerace_features.csv.gz [gray: race data]. If the race or the
  driver is not in the data (e.g. a future race), the training median is used [gray: default]. Values that did
  not exist before that race (standings in round 1) are [gray: not available]. The user edits, then presses Predict.
* **Manual**: every field has an input type (whole number, decimal, share 0-1), a unit, help text and a valid
  range justified from the data: the range observed over all starters 1950-2024 (input_ranges.json, written
  by the export cell), intersected with the logical range (shares 0-1, positions >= 1). Exception: the
  qualifying gap goes up to its 99th percentile (or the model's 11.54% cap if higher) - the observed maximum
  is a 1950s outlier and the model treats every gap above the cap as the cap.
* A required value (grid, cars on the grid) that is missing, an optional value that is missing and not ticked
  "not available", a non-whole number where one is needed, or a value outside its range is **refused with a
  clear message, and no probability is returned**.

## Prediction (Section 4.b) - src/predict/model.py
* The Milestone 1 gradient-boosting model and its preprocessing are loaded from podium_model.joblib (no new
  model is fitted). Derived features follow predict_podium() exactly (grid 0 -> field_size + 1, quali-gap cap,
  grid_drop, has_quali). Class = probability >= 0.34 (Milestone 1 threshold).
* SHAP: TreeExplainer on the loaded model, computed live for the row (log-odds; the contributions add up to the
  model output - tested). For fans, each contribution is also given as a rough size in percentage points
  (probability now minus probability without that feature's push).
* LIME: the Milestone 1 setup - LimeTabularExplainer on the Milestone 1 training rows with medians filled in,
  class names, random_state 42, 8 features, 5000 samples.
* The reference drivers of Milestone 1 are re-predicted by scripts/eval_explanations.py and must match.

## Explanation (Section 4.c) - src/predict/explain.py, facts.py
The prompt (persona / context / task) receives: inputs with their source, probability, class, threshold, the
model's average starting point, the strongest positive and negative local contributions (with rough size),
LIME's top weights, the Milestone 1 global SHAP ranking, and **pre-race graph facts** from the same Cypher
templates as the chat with `$beforeDate` = the race date (strictly before): driver at this circuit, driver's
season so far, team's season so far incl. reliability. The actual finish is fetched for the interface only and
is never given to the model or the explanation. Rules: say what pushed the estimate up / down and roughly how
much, plain words for fans, "the model relies on" - never a cause, no invented feature/value/fact, no jargon.
On an API failure the interface shows "API connection error" and a plain-wording fallback built from the numbers.

## Evaluation - scripts/eval_explanations.py
6 cases (3 Milestone 1 reference drivers incl. a false negative and a false positive, 2 chat requests, 1 manual
form) -> both predicted classes present. Per model and mode: **explanation fidelity** (share of the 3 strongest
local contributions named with the right direction), coverage, probability stated, invented numbers, causal
wording, latency, tokens. 4 explanations per model go to the qualitative sheet (36 answers + 4 = 40 per model).
