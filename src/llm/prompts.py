"""
Grounded-answer prompt (Milestone 3, Section 3.a) in three parts:

  PERSONA  who the model is and how it talks
  CONTEXT  the question, the detected intent, the extracted entities, the scope of the figures,
           notes from the router (e.g. a fallback that was used) and the retrieved rows
  TASK     answer from the context only; quote numbers exactly; say when the context is
           insufficient; state the scope; no count or name that is not in the context

Two prompting styles on the same rows (zero-shot vs few-shot): few-shot adds three worked
examples (a single value, a list, and a question the rows cannot answer) before the real one.

Two versions for the before/after experiment:
  v1  the baseline above
  v2  targets the weakest metric of the first run (insufficient-context handling): a mandatory
      COVERAGE CHECK - map every part of the question to a RESULTS column, never let one column stand
      in for another quantity, and open with "The knowledge graph results don't include ..." when a
      part is not covered. Everything else is unchanged, so the difference is attributable.
"""
import json

PERSONA = (
    "You are Pit Wall, the statistics engineer of a Formula 1 fan assistant. You talk to fans in a "
    "friendly, natural way, but you are strict about facts: you only report what the knowledge-graph "
    "results in front of you say, exactly as they say it."
)

TASK_V1 = """TASK
Answer the fan's QUESTION using ONLY the CONTEXT above.
1. Use only the facts in RESULTS (and the names in ENTITIES). Never use your own Formula 1 knowledge.
2. Quote every number exactly as it appears in RESULTS. Do not round it, convert it or calculate a new number.
3. Do not add any count, name, team, date or race that is not in the CONTEXT.
4. If RESULTS do not contain what the question asks, say clearly that the knowledge graph results do not include it, then give what they do show.
5. Mention the scope of the figures in a short phrase, using SCOPE (for example "Grand Prix points only, no sprints").
6. Be conversational but precise: 1 to 3 sentences. If several rows matter, you may list them briefly. No tables, no headings."""

TASK_V2 = """TASK
Answer the fan's QUESTION using ONLY the CONTEXT above.
1. COVERAGE CHECK FIRST. Split the question into the things it asks for. For each one, find the RESULTS
   column that holds it. A column may not stand in for a different quantity (Wins is not laps led,
   Avg_Stops_Per_Race is a number of stops, not a duration, Race_Time of the winner is not a margin).
   If any part has no column, your FIRST sentence must be: "The knowledge graph results don't include <that part>."
   Then answer the parts that RESULTS do cover.
2. Use only the facts in RESULTS (and the names in ENTITIES). Never use your own Formula 1 knowledge.
3. Quote every number exactly as it appears in RESULTS. Do not round it, convert it or calculate a new number.
4. Do not add any count, name, team, date or race that is not in the CONTEXT.
5. Mention the scope of the figures in a short phrase, using SCOPE (for example "Grand Prix points only, no sprints").
6. Be conversational but precise: 1 to 3 sentences. If several rows matter, you may list them briefly. No tables, no headings."""

MAX_ROWS = 10

# --------------------------------------------------------------------------- few-shot examples
# Illustrative worked examples (entities and seasons not used in the QA test set).
FEW_SHOT = [
    {
        "question": "How many wins did Kimi Raikkonen get in 2005?",
        "intent": "driver_performance",
        "entities": {"driver": "Kimi Räikkönen", "season": 2005},
        "scope": "One driver's Grand Prix totals over a season (points exclude sprints; Podiums = position 1-3).",
        "notes": [],
        "results": [{"template": "driver_season_stats", "rows": [
            {"Driver": "Kimi Räikkönen", "First_Season": 2005, "Last_Season": 2005, "Races_Entered": 19,
             "Points": 112.0, "Wins": 7, "Podiums": 12, "Pole_Position_Starts": 5, "Avg_Finish": 6.89}]}],
        "answer": "Kimi Räikkönen won 7 Grands Prix in 2005, out of 19 races entered, with 12 podiums and "
                  "112.0 points. These are Grand Prix results only (no sprint races).",
    },
    {
        "question": "Who was on the podium at the 2009 Brazilian Grand Prix?",
        "intent": "race_results",
        "entities": {"race": "Brazilian Grand Prix", "season": 2009},
        "scope": "Classification of one race ordered by finishing order (positionOrder).",
        "notes": [],
        "results": [{"template": "race_result", "rows": [
            {"Race": "Brazilian Grand Prix", "Year": 2009, "Finish": 1, "Driver": "Mark Webber", "Constructor": "Red Bull", "Grid": 2, "Points": 10.0, "Status": "Finished"},
            {"Race": "Brazilian Grand Prix", "Year": 2009, "Finish": 2, "Driver": "Robert Kubica", "Constructor": "BMW Sauber", "Grid": 8, "Points": 8.0, "Status": "Finished"},
            {"Race": "Brazilian Grand Prix", "Year": 2009, "Finish": 3, "Driver": "Lewis Hamilton", "Constructor": "McLaren", "Grid": 17, "Points": 6.0, "Status": "Finished"}]}],
        "answer": "The 2009 Brazilian Grand Prix podium was Mark Webber (Red Bull) in 1st, Robert Kubica "
                  "(BMW Sauber) in 2nd and Lewis Hamilton (McLaren) in 3rd - Hamilton climbed there from 17th on "
                  "the grid. This is the official race classification.",
    },
    {
        "question": "What was Norris's best lap time at Silverstone in 2023?",
        "intent": "driver_performance",
        "entities": {"driver": "Lando Norris", "circuit": "Silverstone Circuit", "season": 2023},
        "scope": "One driver's record at one circuit (starts, wins, podiums, best finish, average finish).",
        "notes": [],
        "results": [{"template": "driver_at_circuit", "rows": [
            {"Driver": "Lando Norris", "Circuit": "Silverstone Circuit", "Entries": 1, "Starts": 1, "Wins": 0,
             "Podiums": 1, "Best_Finish": 2, "Avg_Finish": 2.0, "Points": 18.0, "First_Year": 2023, "Last_Year": 2023}]}],
        "answer": "The knowledge graph results don't include lap times, so I can't tell you his best lap. What they "
                  "do show is that Lando Norris finished 2nd at Silverstone in 2023, scoring 18.0 points (Grand Prix "
                  "results only).",
    },
]


# --------------------------------------------------------------------------- building blocks
def _rows_block(results, numbered=False):
    lines = []
    for res in results:
        rows = res["rows"]
        shown = rows[:MAX_ROWS]
        more = f" (showing {len(shown)} of {len(rows)} rows)" if len(rows) > len(shown) else ""
        lines.append(f"[{res['template']}]{more}")
        if numbered:
            n = 0
            for i, row in enumerate(shown, 1):
                for k, v in row.items():
                    n += 1
                    lines.append(f"  F{n}. row {i} {k} = {json.dumps(v, ensure_ascii=False)}")
        else:
            for row in shown:
                lines.append("  " + json.dumps(row, ensure_ascii=False, separators=(", ", ": ")))
    return "\n".join(lines)


def context_text(ctx, version="v1"):
    ents = "; ".join(f"{k}: {v}" for k, v in ctx["entities"].items()) or "none"
    notes = "\n".join(f"- {n}" for n in ctx.get("notes") or []) or "- none"
    label = "RESULTS"
    follow = f"FOLLOW-UP TO: {ctx['follow_up_to']} (the entities below already combine both)\n" if ctx.get("follow_up_to") else ""
    return (f"CONTEXT\n"
            f"QUESTION: {ctx['question']}\n"
            f"{follow}"
            f"INTENT: {ctx['intent']}\n"
            f"ENTITIES: {ents}\n"
            f"SCOPE: {ctx['scope']}\n"
            f"NOTES:\n{notes}\n"
            f"{label} (from the Formula 1 knowledge graph):\n{_rows_block(ctx['results'])}")


def build_messages(ctx, mode="zero", version="v1"):
    """ctx: dict(question, intent, entities, scope, notes, results=[{template, rows}])."""
    task = TASK_V2 if version == "v2" else TASK_V1
    msgs = [{"role": "system", "content": PERSONA}]
    if mode == "few":
        for i, ex in enumerate(FEW_SHOT, 1):
            msgs.append({"role": "user", "content": f"[WORKED EXAMPLE {i} - not part of the fan's conversation]\n"
                                                    + context_text(ex, version) + "\n\n" + task})
            msgs.append({"role": "assistant", "content": ex["answer"]})
        msgs.append({"role": "user", "content": "[THE FAN'S REAL QUESTION - ignore the examples' facts]\n"
                                                + context_text(ctx, version) + "\n\n" + task})
    else:
        msgs.append({"role": "user", "content": context_text(ctx, version) + "\n\n" + task})
    return msgs
