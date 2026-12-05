# Step 2 - input preprocessing: design notes (for the report)

## Pipeline order (same for both classifiers)
1. Answer to a pending clarification ("Michael" after "which Schumacher?").
2. Entity extraction (gazetteer built from the graph; the cache breaks ties).
3. Explicit out-of-scope rules (sprints, money, lap times, tyres, opinions, "why", other topics).
4. Intent: the classifier, or the cached intent when the message is a follow-up that names no new intent
   ("And in 2020?", "What about Norris?", "2021?").
5. No intent: no F1 word and no entity -> out of scope (rule), otherwise "please rephrase".
   Out of scope is never decided by low similarity alone.
6. Seasons outside 1950-2024 -> refused (questions only; the prediction form accepts any race).
7. Ambiguous name -> clarifying question; the rest of the message is remembered.
8. Merge with the session cache: only the named slots are replaced (season and place are families).

## Entity extraction decisions
* Accepted forms: full name, surname, capitalised code (HAM), driverRef, a few nicknames (Checo);
  team name, short name, compact alias (redbull), hand-made aliases (mercedes amg); circuit name,
  city, circuitRef, aliases (COTA, Interlagos); Grand Prix name, "<country> GP"; seasons as one year,
  ranges, since / after / before / until.
* A name matching several entities is resolved only by evidence: (1) the cached entity, (2) the season
  in the question, (3) one candidate with >= 10x more races than every other (Lewis vs Duncan Hamilton,
  recorded as a note). Otherwise the user is asked (Schumacher, Verstappen without a season, Hill, Lotus).
* Surnames that are ordinary words (May, Love, Pace...) only match with the first name.
* Team vs surname (McLaren, Williams, Brabham, Prost): the name with clearly more races wins
  (2x), "at/for <name>" means the team, comparable counts -> ask.
* "And Mick?" after Michael Schumacher: a first name alone counts only for a driver sharing the
  surname of a cached driver.

## Classifier development (record of attempts, for "Improvements")
* Rule-based, first run on the test set: 90/98 = 91.8% (development gazetteer).
  Failures: stats words ("points", "win total") too weak to name an intent; "won in <city>",
  "how many times", "yearly", "money", "Champions League" not covered.
* Fix 1: generic stats words count as naming an intent (weight 2) + missing paraphrase patterns.
* Fix 2: the ENTITY SHAPE decides whose performance: "points" with a team and no driver is constructor
  performance; with two drivers it is head-to-head (before: "Ferrari points" -> driver performance).
  Result: test set 98/98; the 140 example phrasings 139/140 (development gazetteer).
  Because the test set was looked at between the runs, report both runs honestly.
  The official numbers are the ones scripts/eval_intents.py writes with the full gazetteer.
* Embedding classifier improvement: entity MASKING ("how many wins did driver have at circuit before
  year") so similarity is about the question type, not the names. eval_intents.py reports the
  ablation (embedding vs embedding_nomask).
* Embedding thresholds are tuned by leave-one-out on the example phrasings plus 15 vague messages
  that should be refused - never on the test set.
