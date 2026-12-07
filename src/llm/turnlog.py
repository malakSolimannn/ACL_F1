"""
Log every turn (Milestone 3, Section 3.b) as one JSON line in logs/turns.jsonl:
the user message, the intent, the entities, the template, the Cypher, the retrieved results,
the prompt, the answer, the model, the latency and the token counts.
"""
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from ..nlp.session import readable_slots

LOG_PATH = Path("logs/turns.jsonl")


class TurnLogger:
    def __init__(self, path=LOG_PATH, session_id=None):
        self.path = Path(path)
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, message, pre, retrieval=None, answers=(), gaz=None, extra=None):
        ex = pre.extraction
        rec = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "session": self.session_id,
            "message": message,
            "status": retrieval.status if (retrieval is not None and pre.status == "ok") else pre.status,
            "system_message": (retrieval.message if retrieval is not None and retrieval.message else pre.message),
            "intent": pre.intent,
            "intent_source": pre.intent_source,
            "classifier": pre.classifier,
            "entities": ex.mentions if ex is not None else [],
            "slots": pre.slots,
            "slots_readable": readable_slots(pre.slots, gaz) if gaz else None,
            "cache_before": pre.cache_before,
            "cache_after": pre.cache_after,
            "notes": pre.notes + (retrieval.notes if retrieval is not None else []),
            "retrieval": [{"template": r.template, "cypher": r.cypher, "params": r.params,
                           "rows": r.rows, "latency_ms": r.latency_ms} for r in (retrieval.runs if retrieval else [])],
            "answers": [{"model": a.model_id, "ok": a.ok, "answer": a.text, "display_error": a.display_error,
                         "error_detail": a.error_detail, "mode": a.mode, "prompt_version": a.prompt_version,
                         "prompt": a.messages, "latency_ms": a.latency_ms, "input_tokens": a.input_tokens,
                         "output_tokens": a.output_tokens, "reasoning_tokens": a.reasoning_tokens,
                         "cached": a.cached} for a in answers],
        }
        if extra:
            rec.update(extra)
        return self._write(rec)

    def log_prediction(self, fields, info, outcome, answers=()):
        """A prediction-view turn: inputs with their source, refusal or probability, facts, explanations."""
        ctx = outcome.context or {}
        rec = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "session": self.session_id,
            "message": "[prediction view] " + (info.get("who") or "manual input")
                       + (" - " + info["race_label"] if info.get("race_label") else ""),
            "status": "refused" if outcome.errors else "prediction",
            "intent": "podium_prediction",
            "inputs": {k: v for k, v in fields.items()},
            "errors": outcome.errors,
            "probability": ctx.get("probability"), "class": ctx.get("predicted"), "actual": outcome.actual,
            "up": ctx.get("up"), "down": ctx.get("down"),
            "retrieval": [{"template": r.template, "cypher": r.cypher, "params": r.params, "rows": r.rows,
                           "latency_ms": r.latency_ms} for r in outcome.facts],
            "answers": [{"model": a.model_id, "ok": a.ok, "answer": a.text, "display_error": a.display_error,
                         "error_detail": a.error_detail, "mode": a.mode, "prompt": a.messages,
                         "latency_ms": a.latency_ms, "input_tokens": a.input_tokens,
                         "output_tokens": a.output_tokens, "cached": a.cached} for a in answers],
        }
        return self._write(rec)

    def _write(self, rec):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec
