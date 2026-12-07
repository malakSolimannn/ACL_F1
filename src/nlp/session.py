"""
Session entity cache (Milestone 3, Section 1.b).

The cache stores the last intent and the last identified entities. A follow-up reuses it and
replaces ONLY the slot the new message names:
  "And in 2020?"                       keeps driver / team, replaces the season
  "What about Norris?"                 keeps the season, replaces the driver
  "2021?" / "points did he score in 2019?"   reuse the cached driver
  an out-of-domain question            leaves the cache untouched

Slot families (a new value replaces the whole family, so no stale half remains):
  seasons  year | yearFrom | yearTo           ("2020" after "2014-2021" removes the range)
  place    raceName | circuitId               ("the British GP" after "Monza" drops Monza)
"""
from copy import deepcopy
from dataclasses import dataclass, field

YEAR_SLOTS = ("year", "yearFrom", "yearTo")
PLACE_SLOTS = ("raceName", "circuitId")
DETAIL_SLOTS = ("position", "limit", "grid", "quali_pos")

# when a NEW question (not a follow-up) lacks these, they are taken from the cache
REQUIRED_FROM_CACHE = {
    "driver_performance": [("driverId",)],
    "constructor_performance": [("constructorId",)],
    "head_to_head": [("driverId", "driverId2")],
    "race_results": [PLACE_SLOTS, YEAR_SLOTS],
    "circuit_facts": [("circuitId",)],
    "qualifying_grid": [],
    "pit_stops": [],
    "season_history": [YEAR_SLOTS],
    "driver_profile": [("driverId",)],
    "podium_prediction": [("driverId",), PLACE_SLOTS, YEAR_SLOTS],
}


@dataclass
class SessionState:
    intent: str = None
    slots: dict = field(default_factory=dict)
    pending: dict = None            # an unanswered clarification about an ambiguous name
    turns: int = 0
    last_text: str = ""             # wording of the question the cached intent came from

    def snapshot(self):
        return {"intent": self.intent, "slots": deepcopy(self.slots), "pending": deepcopy(self.pending)}

    def readable(self, gaz):
        """The cache as the UI shows it."""
        out = {"intent": self.intent} if self.intent else {}
        out.update(readable_slots(self.slots, gaz))
        return out


def readable_slots(s, gaz):
    """Slots with names instead of ids (for the UI, the prompt and the logs)."""
    out = {}
    if "driverId" in s:
        out["driver"] = gaz.driver_name(s["driverId"])
    if "driverId2" in s:
        out["driver 2"] = gaz.driver_name(s["driverId2"])
    if "constructorId" in s:
        out["team"] = gaz.constructor_name(s["constructorId"])
    if "circuitId" in s:
        out["circuit"] = gaz.circuit_name(s["circuitId"])
    if "raceName" in s:
        out["race"] = s["raceName"]
    if "year" in s:
        out["season"] = s["year"]
    if "yearFrom" in s or "yearTo" in s:
        out["seasons"] = f"{s.get('yearFrom', '…')}–{s.get('yearTo', '…')}"
    for k in DETAIL_SLOTS:
        if k in s:
            out[k] = s[k]
    return out


def merge_slots(cached, new, followup, intent, prev_intent):
    """cached + new -> slots for this turn (pure function, unit-tested)."""
    if followup:
        base = deepcopy(cached)
        if intent != prev_intent:                         # details belong to the old question
            for k in DETAIL_SLOTS:
                base.pop(k, None)
    else:
        base = {}
        for group in REQUIRED_FROM_CACHE.get(intent, []):
            if not any(k in new for k in group):
                for k in group:
                    if k in cached:
                        base[k] = cached[k]
        if intent in ("qualifying_grid", "pit_stops") and not any(
                k in new for k in ("driverId", "raceName", "circuitId", "year", "yearFrom", "yearTo")):
            for k in ("driverId", "raceName", "circuitId") + YEAR_SLOTS:
                if k in cached:
                    base[k] = cached[k]

    if any(k in new for k in YEAR_SLOTS):
        for k in YEAR_SLOTS:
            base.pop(k, None)
    if any(k in new for k in PLACE_SLOTS):
        for k in PLACE_SLOTS:
            base.pop(k, None)

    if "driverId" in new and "driverId2" not in new:
        if (followup and intent == "head_to_head" and "driverId" in base and "driverId2" in base
                and new["driverId"] not in (base["driverId"], base["driverId2"])):
            base["driverId2"] = new["driverId"]           # "What about Sainz?" -> Leclerc vs Sainz
            new = {k: v for k, v in new.items() if k != "driverId"}
        elif intent != "head_to_head":
            base.pop("driverId2", None)

    base.update(new)
    if intent != "podium_prediction":
        base.pop("grid", None)
        base.pop("quali_pos", None)
    return base
