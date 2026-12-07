"""
The prediction path end to end (used by the chat CLI, the evaluation and, in step 5, Streamlit).

    svc = PredictionService(kg, gazetteer)              # loads artifacts/m1 once
    fields, info = svc.prefill_from_chat(pre, retrieval)   # chat path: form values + where they came from
    out = svc.run(fields, info)                         # validate -> predict -> facts -> (explain later)
    out.errors        non-empty = refused, no probability
    out.prediction    probability, class, contributions, LIME
    out.actual        the real result, when the race is in the data
    out.context       what the explanation prompt receives
"""
from dataclasses import dataclass, field

from .artifacts import load_artifacts
from .facts import actual_finish, pre_race_facts
from .features import (not_available_from_prefill, prefill, record_from_prefill, validate)
from .explain import explanation_context
from .model import Predictor


@dataclass
class PredictionOutcome:
    errors: list = field(default_factory=list)
    prediction: object = None
    actual: dict = None
    facts: list = field(default_factory=list)
    context: dict = None
    info: dict = field(default_factory=dict)


class PredictionService:
    def __init__(self, kg, gaz, art=None, with_lime=True):
        self.kg, self.gaz = kg, gaz
        self.art = art or load_artifacts()
        self.predictor = Predictor(self.art, with_lime=with_lime)

    @property
    def cap(self):
        return self.art.bundle["quali_gap_cap"]

    # ---------------------------------------------------------------- chat path
    def prefill_from_chat(self, pre, retrieval):
        slots = pre.slots
        race = retrieval.race if retrieval is not None else None
        driver_id = slots.get("driverId")
        row = self.art.race_row(race["raceId"], driver_id) if (race and driver_id is not None) else None
        info = {"driverId": driver_id, "who": self.gaz.driver_name(driver_id) if driver_id is not None else "",
                "race": race, "race_label": f"{race['Year']} {race['Race']}" if race else "",
                "constructorId": int(row["constructorId"]) if row else None,
                "circuitId": int(row["circuitId"]) if row else slots.get("circuitId"),
                "in_data": row is not None}
        if race and driver_id is not None and row is None:
            info["note"] = (f"{info['who']} has no entry in the {info['race_label']} data, so the form uses "
                            "default values (gray). Edit them before predicting.")
        elif not race:
            info["note"] = "No known race in the message: the form uses default values (gray). Edit them before predicting."
        return prefill(slots, row, self.art.ranges), info

    # ---------------------------------------------------------------- both paths
    def run(self, fields, info=None):
        info = info or {}
        record = record_from_prefill(fields)
        errors = validate(record, self.art.ranges, not_available_from_prefill(fields), cap=self.cap)
        if errors:
            return PredictionOutcome(errors=errors, info=info)            # refused: no probability
        pred = self.predictor.predict(record)
        facts, actual = [], None
        race = info.get("race")
        if race and info.get("driverId") is not None:
            facts = pre_race_facts(self.kg, info["driverId"], race, info.get("constructorId"), info.get("circuitId"))
            if info.get("in_data", True):                                  # the driver raced there
                actual = actual_finish(self.kg, race["raceId"], info["driverId"])
        ctx = explanation_context(pred, fields, info.get("who", ""), info.get("race_label", ""),
                                  (race or {}).get("Date", ""), self.art.global_importance, facts)
        return PredictionOutcome(prediction=pred, actual=actual, facts=facts, context=ctx, info=info)

    def form_spec(self):
        from .features import form_spec
        return form_spec(self.art.ranges, self.cap)
