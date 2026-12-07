"""
Turn a retrieval result into an answer from one model, with the brief's failure behaviour.

    ctx = build_context(message, pre, retrieval, gazetteer)
    ans = generate_answer(client, spec, ctx, mode="few")
    ans.text            the model's answer, or the direct reading of the rows if the call failed
    ans.display_error   "API connection error" when the call failed or the key is missing, else ""
"""
from dataclasses import dataclass, field

from ..kg.templates import TEMPLATES
from ..nlp.session import readable_slots
from .prompts import build_messages

API_ERROR = "API connection error"


def build_context(message, pre, retrieval, gaz):
    runs = [r for r in retrieval.runs if r.template != "resolve_race"]
    scope = " ".join(dict.fromkeys(TEMPLATES[r.template].description for r in runs))
    question, follow_up_to = message, ""
    kt = getattr(pre, "keyword_text", "") or ""
    if pre.intent_source == "clarification" and kt:
        question = kt                                   # "Michael" answers "which Schumacher?" -> ask the original
    elif pre.intent_source == "cache" and kt.endswith(message) and kt != message:
        follow_up_to = kt[: -len(message)].strip()      # "And in 2020?" follows "How many wins did ..."
    return {
        "question": question,
        "follow_up_to": follow_up_to,
        "intent": pre.intent,
        "entities": readable_slots(pre.slots, gaz),
        "scope": scope,
        "notes": list(retrieval.notes) + list(pre.notes),
        "results": [{"template": r.template, "rows": r.rows} for r in runs],
    }


def direct_reading(ctx, max_rows=10):
    """The facts without a language model: used when a call fails or no key is set."""
    parts = []
    for res in ctx["results"]:
        rows = res["rows"]
        if not rows:
            continue
        if len(rows) == 1:
            parts.append("; ".join(f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in rows[0].items()))
        else:
            for i, row in enumerate(rows[:max_rows], 1):
                parts.append(f"{i}) " + "; ".join(f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in row.items()))
            if len(rows) > max_rows:
                parts.append(f"... and {len(rows) - max_rows} more rows")
    body = "\n".join(parts) if parts else "The knowledge graph has no data for that question."
    return f"From the knowledge graph:\n{body}\n(Scope: {ctx['scope']})"


def _fmt(v):
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    return str(v)


@dataclass
class Answer:
    model_id: str
    text: str
    ok: bool
    display_error: str = ""
    error_detail: str = ""             # for the log only, never shown in the UI
    mode: str = "zero"
    prompt_version: str = "v1"
    messages: list = field(default_factory=list)
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached: bool = False


def generate_answer(client, spec, ctx, mode="zero", version="v1", max_tokens=700):
    msgs = build_messages(ctx, mode, version)
    r = client.chat(spec, msgs, max_tokens=max_tokens)
    if r.ok:
        return Answer(spec.id, r.text, True, mode=mode, prompt_version=version, messages=msgs,
                      latency_ms=r.latency_ms, input_tokens=r.input_tokens, output_tokens=r.output_tokens,
                      reasoning_tokens=r.reasoning_tokens, cached=r.cached)
    return Answer(spec.id, direct_reading(ctx), False, display_error=API_ERROR, error_detail=r.error,
                  mode=mode, prompt_version=version, messages=msgs, latency_ms=r.latency_ms,
                  input_tokens=r.input_tokens, output_tokens=r.output_tokens)
