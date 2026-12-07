"""
Explanation of one prediction by a language model (Section 4.c).

The prompt receives:
  * the feature values (with where each came from: you / race data / default / not available),
  * the prediction (probability, class, threshold) and the model's average starting point,
  * the strongest positive and negative LOCAL contributions (SHAP for this row, with a rough size
    in percentage points), and LIME's top weights,
  * the GLOBAL SHAP findings of Milestone 1 (which features the model relies on most overall),
  * pre-race graph facts from the Cypher templates, restricted to races before the scored race.
The explanation must say what pushed the estimate up / down and roughly by how much, be readable by a
fan, never present a contribution as a cause, and add nothing that is not in the context.
"""
import json

from ..llm.answer import API_ERROR, Answer
from .features import FIELD, feature_label

PERSONA = (
    "You are Pit Wall, the statistics engineer of a Formula 1 fan assistant. You explain what a "
    "podium-prediction model estimated, in plain words for a fan with no data-science background. "
    "You are careful: a model estimate is not a fact, and what the model relies on is not a cause."
)

TASK = """TASK
Explain this prediction to the fan using ONLY the CONTEXT above.
1. Start with the estimate in plain words: the probability and whether the model predicts a podium (threshold given).
2. Name the features that pushed the estimate UP and those that pushed it DOWN, using their LABELS from
   LOCAL CONTRIBUTIONS, with the rough size given (about +N or -N percentage points). Mention at least the
   top two in each direction when they exist.
3. Never present a feature as a cause of a podium. Write "the model relies on", "pushed the estimate up",
   "weighed against"; never "because he starts on pole he will finish on the podium", never "caused", "led to", "guarantees".
4. If GRAPH FACTS are given, you may add one sentence of context from them ("Before this race, ..."), quoting numbers exactly.
5. Do not invent a feature, a value or a fact that is not in the CONTEXT. Do not use the words SHAP, LIME or log-odds.
6. 3 to 5 sentences, friendly and clear. No lists, no headings."""

EXAMPLE_CONTEXT = {
    "who": "Example Driver (illustration only)", "race": "Example Grand Prix", "date": "2000-01-01",
    "probability": 0.62, "predicted": "podium", "threshold": 0.34, "base": 0.13,
    "inputs": [("Grid position", 2, "you"), ("Cars on the grid", 20, "race data"),
               ("Driver's podium rate, last 10 races", 0.5, "race data"),
               ("Team's championship position", 6, "race data")],
    "up": [("Grid position", 2, "+31"), ("Driver's podium rate, last 10 races", 0.5, "+9")],
    "down": [("Team's championship position", 6, "-7")],
    "lime": [], "global": ["Grid position", "Qualifying position", "Driver's podium rate, last 10 races"],
    "facts": [],
}
EXAMPLE_ANSWER = (
    "The model gives Example Driver about a 62% chance of a podium here, above its 34% threshold, so it "
    "predicts a podium. The estimate was pushed up most by the grid position 2 (about +31 points) and by a "
    "podium rate of 0.5 over the last 10 races (about +9 points). The team's championship position of 6 "
    "weighed against it (about -7 points). This shows what the model relies on, not what will cause the result."
)


def explanation_context(pred, fields, who="", race="", date="", global_importance=None, facts=()):
    """Plain dict, also stored in the log."""
    inputs = [(FIELD[k].label, v["value"], v["source"]) for k, v in fields.items()]
    up = [(c["label"], c["value"], f"{c['effect_pp']:+.1f}") for c in pred.top(4, +1) if abs(c["shap"]) >= 0.01]
    down = [(c["label"], c["value"], f"{c['effect_pp']:+.1f}") for c in pred.top(4, -1) if abs(c["shap"]) >= 0.01]
    glob = []
    if global_importance is not None and len(global_importance):
        g = global_importance.sort_values("rank_SHAP")
        glob = [feature_label(f) for f in g["feature"].head(5)]
    return {"who": who, "race": race, "date": date,
            "probability": round(pred.probability, 4), "predicted": pred.label,
            "threshold": pred.threshold, "base": round(pred.base_probability, 4),
            "inputs": inputs, "up": up, "down": down,
            "lime": pred.lime[:5], "global": glob,
            "facts": [{"template": r.template, "rows": r.rows} for r in facts]}


def context_text(c):
    def val(v):
        return "not available" if v is None else (f"{v:g}" if isinstance(v, (int, float)) else str(v))
    lines = ["CONTEXT",
             f"DRIVER: {c['who'] or 'not given'}",
             f"RACE: {c['race'] or 'not given'}{(' on ' + c['date']) if c['date'] else ''}",
             f"PREDICTION: {100 * c['probability']:.1f}% chance of a podium -> predicted: {c['predicted'].upper()} "
             f"(threshold {100 * c['threshold']:.0f}%). The model's average starting point is {100 * c['base']:.1f}%.",
             "INPUTS (label = value [where it came from]):"]
    lines += [f"  - {l} = {val(v)} [{src}]" for l, v, src in c["inputs"]]
    lines.append("LOCAL CONTRIBUTIONS for this prediction (rough size in percentage points):")
    lines += [f"  UP   - {l} = {val(v)}: about {pp} points" for l, v, pp in c["up"]] or ["  UP   - none"]
    lines += [f"  DOWN - {l} = {val(v)}: about {pp} points" for l, v, pp in c["down"]] or ["  DOWN - none"]
    if c["lime"]:
        lines.append("SECOND OPINION (LIME, local linear fit): " + "; ".join(f"{cond}: {w:+.3f}" for cond, w in c["lime"]))
    if c["global"]:
        lines.append("WHAT THE MODEL RELIES ON OVERALL (Milestone 1, most important first): " + ", ".join(c["global"]))
    if c["facts"]:
        lines.append("GRAPH FACTS (knowledge graph, races strictly before this one):")
        for f in c["facts"]:
            for row in f["rows"][:3]:
                lines.append(f"  [{f['template']}] " + json.dumps(row, ensure_ascii=False))
    else:
        lines.append("GRAPH FACTS: none")
    return "\n".join(lines)


def build_messages(c, mode="zero"):
    msgs = [{"role": "system", "content": PERSONA}]
    if mode == "few":
        msgs.append({"role": "user", "content": "[WORKED EXAMPLE - not the fan's driver]\n"
                                                + context_text(EXAMPLE_CONTEXT) + "\n\n" + TASK})
        msgs.append({"role": "assistant", "content": EXAMPLE_ANSWER})
        msgs.append({"role": "user", "content": "[THE FAN'S REAL PREDICTION]\n" + context_text(c) + "\n\n" + TASK})
    else:
        msgs.append({"role": "user", "content": context_text(c) + "\n\n" + TASK})
    return msgs


def fallback_explanation(c):
    """Plain wording from the numbers, used when the language model call fails."""
    up = ", ".join(f"{l} ({pp} points)" for l, _, pp in c["up"][:3]) or "nothing"
    down = ", ".join(f"{l} ({pp} points)" for l, _, pp in c["down"][:3]) or "nothing"
    return (f"The model estimates a {100 * c['probability']:.1f}% chance of a podium (predicted: {c['predicted']}, "
            f"threshold {100 * c['threshold']:.0f}%). Pushed the estimate up: {up}. Pushed it down: {down}. "
            f"These are what the model relies on, not causes.")


def explain(client, spec, c, mode="zero", max_tokens=700):
    msgs = build_messages(c, mode)
    r = client.chat(spec, msgs, max_tokens=max_tokens)
    if r.ok:
        return Answer(spec.id, r.text, True, mode=mode, prompt_version="explain", messages=msgs,
                      latency_ms=r.latency_ms, input_tokens=r.input_tokens, output_tokens=r.output_tokens,
                      reasoning_tokens=r.reasoning_tokens, cached=r.cached)
    return Answer(spec.id, fallback_explanation(c), False, display_error=API_ERROR, error_detail=r.error,
                  mode=mode, prompt_version="explain", messages=msgs, latency_ms=r.latency_ms)
