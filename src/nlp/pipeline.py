"""
Input preprocessing pipeline: message + session -> intent + slots, or a clarifying question.

    pre = Preprocessor(extractor, classifier)
    state = SessionState()
    p = pre.process("How many wins did Hamilton have at Silverstone before 2020?", state)
    p.status   ok | clarify | out_of_scope | rephrase
    p.intent, p.slots      -> pass to src.kg.router.retrieve()

Order of decisions (identical for the rule-based and the embedding classifier):
  0. answer to a pending "which Schumacher?" question
  1. entity extraction (uses the cache to resolve "Verstappen" when Max is cached)
  2. explicit out-of-scope rules                     -> refuse, cache untouched
  3. intent: classifier, or the cached intent for a follow-up that names no new intent
  4. no intent: not about F1 (rules) -> refuse; about F1 -> ask to rephrase
  5. seasons outside 1950-2024 (questions only)       -> refuse
  6. ambiguous name                                   -> ask, remember the question
  7. merge with the cache, replacing only the named slots
"""
from dataclasses import dataclass, field

from .intent_examples import INTENT_DESCRIPTIONS
from .scope import explicit_oos, in_domain, is_bare_followup, is_followup
from .session import SessionState, merge_slots

OUT_OF_SCOPE_TEXT = ("I don't have the knowledge to answer that. I can answer questions about Formula 1 "
                     "drivers, teams, races, circuits, qualifying, pit stops and seasons from 1950 to 2024 "
                     "(Grand Prix data only), and predict podium chances.")
REPHRASE_TEXT = ("I'm not sure which kind of question that is. Could you rephrase it? For example: "
                 "\"How many wins did Hamilton have at Silverstone?\" or \"Who won the 2019 German Grand Prix?\"")


@dataclass
class Preprocessed:
    status: str
    intent: str = None
    slots: dict = field(default_factory=dict)
    message: str = ""
    intent_source: str = ""          # classifier | cache | clarification
    keyword_text: str = ""           # text the router reads keywords from ("And 2018?" keeps "Who won ...")
    followup: bool = False
    extraction: object = None
    classifier: dict = field(default_factory=dict)   # name, scores, best/second, matched patterns
    notes: list = field(default_factory=list)
    cache_before: dict = field(default_factory=dict)
    cache_after: dict = field(default_factory=dict)


class Preprocessor:
    def __init__(self, extractor, classifier):
        self.ex = extractor
        self.clf = classifier

    def process(self, message, state: SessionState) -> Preprocessed:
        before = state.snapshot()
        out = self._process(message, state)
        out.cache_before, out.cache_after = before, state.snapshot()
        state.turns += 1
        return out

    # ------------------------------------------------------------------
    def _process(self, message, state):
        # 0. the user answers our clarifying question about an ambiguous name
        if state.pending:
            pend = state.pending
            choice = self.ex.resolve_choice(message, pend["candidates"])
            if choice is not None:
                etype, eid, label = choice
                slot = {"driver": "driverId", "constructor": "constructorId", "circuit": "circuitId"}[etype]
                if slot == "driverId" and pend.get("driver_slot") == "driverId2":
                    slot = "driverId2"
                new = dict(pend["new_slots"])
                new[slot] = eid
                state.pending = None
                slots = merge_slots(state.slots, new, pend["followup"], pend["intent"], state.intent)
                state.intent, state.slots = pend["intent"], slots
                state.last_text = pend.get("text_before", "")
                return Preprocessed("ok", pend["intent"], dict(slots), intent_source="clarification",
                                    followup=pend["followup"], keyword_text=state.last_text,
                                    notes=[f"'{pend['text']}' = {label}"])
            state.pending = None                      # not an answer: treat as a new message

        ex = self.ex.extract(message, cache=state.slots)

        # 2. explicit out-of-scope topics (rules)
        reason = explicit_oos(message)
        if reason:
            return Preprocessed("out_of_scope", message=OUT_OF_SCOPE_TEXT, extraction=ex,
                                notes=[f"out of scope: {reason}"], classifier={"name": self.clf.name})

        # 3. intent
        res = self.clf.classify(message, ex)
        info = {"name": self.clf.name, **_describe(res)}
        bare = is_bare_followup(ex.masked)
        followup = is_followup(message) or bare
        if state.intent and (bare or (followup and res.intent is None)):
            intent, source = state.intent, "cache"
        elif res.intent:
            intent, source = res.intent, "classifier"
        elif state.intent and ex.has_entity:
            intent, source, followup = state.intent, "cache", True
        elif not in_domain(message, ex):
            return Preprocessed("out_of_scope", message=OUT_OF_SCOPE_TEXT, extraction=ex, classifier=info,
                                notes=["out of scope: no Formula 1 word or entity in the message"])
        else:
            return Preprocessed("rephrase", message=REPHRASE_TEXT, extraction=ex, classifier=info)

        # 5. seasons outside the data (the prediction form handles any race separately)
        if intent != "podium_prediction" and ex.year_out_of_range:
            return Preprocessed("out_of_scope", intent=intent, extraction=ex, classifier=info,
                                message="I only have data for the 1950-2024 seasons, so I can't answer that.",
                                notes=[f"season(s) out of range: {ex.year_out_of_range}"])

        # 6. ambiguous names -> ask, remember everything else from this message
        if ex.ambiguities:
            amb = ex.ambiguities[0]
            options = [c[2] for c in amb["candidates"]]
            question = (f"'{amb['text'].title()}' could mean " + ", ".join(options[:-1]) +
                        f" or {options[-1]}. Which one do you mean?")
            driver_slot = "driverId2" if "driverId" in ex.slots else "driverId"
            state.pending = {"text": amb["text"], "candidates": amb["candidates"], "intent": intent,
                             "new_slots": dict(ex.slots), "followup": followup, "driver_slot": driver_slot,
                             "text_before": message}
            state.intent = intent
            return Preprocessed("clarify", intent, message=question, intent_source=source,
                                followup=followup, extraction=ex, classifier=info)

        # 7. merge with the cache
        slots = merge_slots(state.slots, ex.slots, followup, intent, state.intent)
        keyword_text = f"{state.last_text} {message}".strip() if source == "cache" else message
        state.intent, state.slots, state.last_text = intent, slots, keyword_text
        return Preprocessed("ok", intent, dict(slots), intent_source=source, followup=followup,
                            keyword_text=keyword_text, extraction=ex, classifier=info, notes=list(ex.notes))


def _describe(res):
    """Classifier output in a JSON-friendly form for the retrieval trace / logs."""
    d = {"intent": res.intent}
    for k in ("best_intent", "best", "second_intent", "second", "status", "nearest_example"):
        if hasattr(res, k):
            d[k] = getattr(res, k)
    if hasattr(res, "scores"):
        d["scores"] = dict(sorted(res.scores.items(), key=lambda kv: -kv[1])[:4])
    if hasattr(res, "matched"):
        d["matched"] = {k: [p for p, _ in v] for k, v in res.matched.items()}
    return d


def describe_intent(intent):
    return INTENT_DESCRIPTIONS.get(intent, "")
