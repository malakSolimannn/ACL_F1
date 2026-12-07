"""
Pre-race inputs of the podium model: what the form shows, how it is validated, how chat pre-fills it.

The model expects the 14 raw inputs of Milestone 1's predict_podium(); the other features are derived
exactly as in Milestone 1 (grid_pos, grid_is_zero, grid_drop, has_quali, quali-gap cap).

Valid ranges are the OBSERVED range over every starter 1950-2024 (artifacts/m1/input_ranges.json,
computed in the export cell), intersected with the logical range of the quantity (a share is 0-1,
a position is >= 1). A value outside its range, or a missing value that the user did not mark as
"not available", is refused - and no probability is returned.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Field:
    key: str
    label: str           # what the fan sees (also used by the explanation and its fidelity check)
    kind: str            # int | float | share
    unit: str
    help: str
    logical_min: float
    logical_max: float = None
    required: bool = False
    group: str = ""
    synonyms: tuple = ()


FIELDS = [
    Field("grid", "Grid position", "int", "slot", "Starting slot after penalties. 0 = starts from the pit lane.",
          0, None, True, "Grid", ("grid", "starting position", "starting slot", "starts from", "pit lane", "starting from")),
    Field("field_size", "Cars on the grid", "int", "cars", "How many cars take a grid slot in this race.",
          1, None, True, "Grid", ("field size", "cars on the grid", "number of cars", "size of the field")),
    Field("quali_pos", "Qualifying position", "int", "place", "Classified qualifying position (1 = pole).",
          1, None, False, "Qualifying", ("qualifying position", "qualified", "qualifying result", "pole")),
    Field("quali_gap_pct", "Gap to pole in qualifying", "float", "% slower than pole",
          "Best qualifying lap vs. the fastest one, in percent (0 = pole). Values above the training cap "
          "are treated as the cap, as in Milestone 1.", 0, None, False, "Qualifying",
          ("gap to pole", "qualifying gap", "off pole", "slower than pole", "off the pace")),
    Field("drv_podium_last10", "Driver's podium rate, last 10 races", "share", "0-1",
          "Share of the driver's last 10 races that ended on the podium (before this race).", 0, 1, False, "Driver form",
          ("podium rate", "last 10 races", "last ten races", "recent podiums", "recent podium")),
    Field("drv_finish_last5", "Driver's average finish, last 5 races", "float", "position",
          "Average finishing position over the driver's last 5 races (lower is better).", 1, None, False, "Driver form",
          ("average finish", "last 5 races", "last five races", "recent finishes", "recent results")),
    Field("drv_podium_career", "Driver's career podium rate", "share", "0-1",
          "Share of all the driver's earlier races that ended on the podium.", 0, 1, False, "Driver form",
          ("career podium", "career record", "podium record over his career")),
    Field("drv_races_before", "Driver's races before this one", "int", "races",
          "Number of earlier race entries of the driver (experience).", 0, None, False, "Driver form",
          ("experience", "races before", "career starts", "races so far", "earlier races")),
    Field("con_podium_last10", "Team's podium rate, last 10 races", "share", "0-1",
          "Podiums per car entered by the team over its last 10 races.", 0, 1, False, "Team form",
          ("team's podium rate", "team podium", "team's recent podiums", "constructor's recent", "car's recent")),
    Field("con_races_before", "Team's races before this one", "int", "races",
          "Number of earlier races of the team.", 0, None, False, "Team form",
          ("team's experience", "team's races", "team history")),
    Field("drv_std_pos", "Driver's championship position", "int", "place",
          "Driver's position in the championship after the previous race of the season (empty in round 1).",
          1, None, False, "Standings", ("championship position", "drivers' championship", "driver standings", "standings position")),
    Field("drv_std_points_share", "Driver's points vs. the leader", "share", "0-1",
          "Driver's championship points divided by the leader's points, before this race (1 = leader).",
          0, 1, False, "Standings", ("points share", "points compared with the leader", "vs. the leader", "share of the leader")),
    Field("con_std_pos", "Team's championship position", "int", "place",
          "Team's position in the constructors' championship before this race (empty in round 1).",
          1, None, False, "Standings", ("constructors' championship", "team's championship", "team standings", "team's position")),
    Field("con_std_points_share", "Team's points vs. the leading team", "share", "0-1",
          "Team's points divided by the leading team's points, before this race (1 = leader).",
          0, 1, False, "Standings", ("team's points", "leading team", "team's share")),
]
FIELD = {f.key: f for f in FIELDS}
RAW_INPUTS = [f.key for f in FIELDS]

# derived model features -> the input they come from (for labels in explanations)
DERIVED_LABELS = {
    "grid_pos": ("Grid position", ("grid", "starting position", "starting slot", "starts from", "starting from")),
    "grid_is_zero": ("Pit-lane start", ("pit lane", "pit-lane")),
    "grid_drop": ("Places lost from qualifying to grid", ("penalty", "grid drop", "places lost", "dropped")),
    "has_quali": ("Qualifying data available", ("qualifying data", "no qualifying")),
}


def feature_label(name):
    if name in FIELD:
        return FIELD[name].label
    return DERIVED_LABELS.get(name, (name, ()))[0]


def feature_synonyms(name):
    if name in FIELD:
        return (FIELD[name].label.lower(),) + FIELD[name].synonyms
    label, syn = DERIVED_LABELS.get(name, (name, ()))
    return (label.lower(),) + syn


# --------------------------------------------------------------------------- valid ranges
def valid_range(key, ranges, cap=None):
    """[min, max] allowed in the form, justified from the data:
    shares 0-1; counts and positions = the range observed over starters 1950-2024;
    the qualifying gap = up to its 99th percentile (or the model's cap if higher) - the observed maximum
    is a 1950s outlier, and Milestone 1 treats every gap above the cap as the cap anyway."""
    f = FIELD[key]
    obs = ranges.get(key, {})
    if f.kind == "share":
        return 0.0, 1.0
    lo = max(f.logical_min, obs.get("min", f.logical_min))
    if key == "quali_gap_pct":
        hi = max(obs.get("p99", 0) or 0, cap or 0) or obs.get("max")
        hi = float(np.ceil(hi)) if hi else None
    else:
        hi = obs.get("max", f.logical_max)
        if f.logical_max is not None and hi is not None:
            hi = min(hi, f.logical_max)
    if f.kind == "int":
        lo = int(np.ceil(lo))
        hi = int(np.floor(hi)) if hi is not None else None
    return lo, hi


def form_spec(ranges, cap=None):
    """Everything the Streamlit form needs per input (Section 4.a, manual mode)."""
    spec = []
    for f in FIELDS:
        lo, hi = valid_range(f.key, ranges, cap)
        obs = ranges.get(f.key, {})
        spec.append({"key": f.key, "label": f.label, "kind": f.kind, "unit": f.unit, "help": f.help,
                     "min": lo, "max": hi, "required": f.required, "group": f.group,
                     "default": obs.get("median"), "step": 1 if f.kind == "int" else 0.01,
                     "justification": f"observed {obs.get('min')}–{obs.get('max')} over starters 1950-2024"
                                      f" (median {obs.get('median')}, {obs.get('missing_pct')}% missing)"})
    return spec


def validate(record, ranges, not_available=(), cap=None):
    """Returns a list of clear messages; empty list = valid. No message = a probability may be computed."""
    errors = []
    for f in FIELDS:
        v = record.get(f.key)
        if v is None or (isinstance(v, float) and np.isnan(v)) or v == "":
            if f.required:
                errors.append(f"{f.label} is required ({f.help})")
            elif f.key not in not_available:
                errors.append(f"{f.label} is missing: enter a value or tick 'not available'.")
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            errors.append(f"{f.label} must be a number, got {v!r}.")
            continue
        if f.kind == "int" and not float(x).is_integer():
            errors.append(f"{f.label} must be a whole number, got {v}.")
            continue
        lo, hi = valid_range(f.key, ranges, cap)
        if x < lo or (hi is not None and x > hi):
            errors.append(f"{f.label} = {v} is outside the valid range {lo:g} to {hi:g} "
                          f"(range seen in the data, 1950-2024).")
    unknown = set(record) - set(RAW_INPUTS)
    if unknown:
        errors.append(f"Unknown inputs: {sorted(unknown)}")
    if not errors and record.get("grid") not in (None, 0) and record.get("field_size") is not None:
        if float(record["grid"]) > float(record["field_size"]) + 10:
            errors.append(f"Grid position {record['grid']} cannot be far behind the {record['field_size']} cars on the grid.")
    return errors


# --------------------------------------------------------------------------- model row (Milestone 1 recipe)
def build_model_row(record, bundle):
    """Raw inputs -> the model's feature row, exactly as Milestone 1's predict_podium()."""
    r = {k: np.nan if record.get(k) in (None, "") else float(record[k]) for k in RAW_INPUTS}
    grid_pos = r["field_size"] + 1 if r["grid"] == 0 else r["grid"]
    x = {"grid_pos": grid_pos, "grid_is_zero": float(r["grid"] == 0), "field_size": r["field_size"],
         "quali_pos": r["quali_pos"],
         "quali_gap_pct": np.minimum(r["quali_gap_pct"], bundle["quali_gap_cap"]),
         "grid_drop": grid_pos - r["quali_pos"], "has_quali": float(not np.isnan(r["quali_pos"]))}
    for k in RAW_INPUTS:
        x.setdefault(k, r[k])
    return pd.DataFrame([x])[bundle["features"]]


# --------------------------------------------------------------------------- chat pre-fill
def prefill(slots, race_row, ranges):
    """Form values for the chat path (Section 4.a.1).
    source: 'you'        -> the user said it in the message (shown normally)
            'race data'  -> the pre-race value of that driver in that race (shown in gray)
            'default'    -> training median, the race or driver is not in the data (shown in gray)
            'not available' -> the value did not exist before that race (e.g. standings in round 1)."""
    out = {}
    for f in FIELDS:
        if race_row is not None:
            v = race_row.get(f.key)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                out[f.key] = {"value": None, "source": "not available"}
            else:
                out[f.key] = {"value": int(v) if f.kind == "int" else round(float(v), 4), "source": "race data"}
        else:
            med = ranges.get(f.key, {}).get("median")
            v = None if med is None else (int(round(med)) if f.kind == "int" else round(float(med), 4))
            out[f.key] = {"value": v, "source": "default"}
    if slots.get("grid") is not None:
        out["grid"] = {"value": int(slots["grid"]), "source": "you"}
    if slots.get("quali_pos") is not None:
        out["quali_pos"] = {"value": int(slots["quali_pos"]), "source": "you"}
    return out


def record_from_prefill(fields):
    return {k: v["value"] for k, v in fields.items()}


def not_available_from_prefill(fields):
    return {k for k, v in fields.items() if v["source"] == "not available"}
