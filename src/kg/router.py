"""
Retrieval router: (intent, slots, message) -> which template(s) run, with which parameters.

    result = retrieve(client, "race_results", {"raceName": "German Grand Prix", "year": 2019},
                      "Who won the 2019 German Grand Prix?")
    result.status   'ok' | 'empty' | 'clarify' | 'out_of_scope' | 'prediction'
    result.message  the clarifying question / the empty or out-of-scope message
    result.runs     list of TemplateRun (template, cypher, params, rows, latency) for the trace
    result.notes    scope notes for the LLM (e.g. a fallback that was used)

Choosing among the templates of one intent is deterministic:
  1. which slots are present (a circuit turns driver stats into "driver at a circuit"),
  2. a few keyword patterns in the message ("fastest", "gained", "per season", ...).
The language model is never asked to pick or write a query.
"""
import re
from dataclasses import dataclass, field

from .intents import EMPTY_RESULT_MESSAGE, OUT_OF_SCOPE_MESSAGE

# --------------------------------------------------------------------------- keyword patterns
BY_SEASON = r"\b(each|every|per)\s+(season|year)\b|\bseason[- ]by[- ]season\b|\byear[- ]by[- ]year\b|\bby (season|year)\b|\bbreakdown\b"
FASTEST_LAP = r"\bfastest lap\b"
WIN = r"\b(won|win|winner|victor|victory)\b"
FULL = r"\b(full|whole|complete|all)\b.*\b(result|results|classification|order|grid)\b|\bclassification\b"
MOST_WINS = r"\b(most|record|most successful|winners|who (has |have )?won)\b"
GAINS = r"\b(gain\w*|places|climb\w*|moved up|made up|overtak\w*|grid (vs|versus|to) (finish|result))\b"
POLE = r"\bpole\b"
FASTEST = r"\b(fastest|quickest|shortest|slowest)\b"
PER_DRIVER = r"\b(each|every|per)\s+driver\b|\bwho (stopped|pitted)\b|\bmost (stops|pit ?stops)\b|\bstopped the most\b"
AVERAGE = r"\b(average|mean|total|altogether|in total|overall)\b"
CHANGES = r"\b(chang\w*|switch\w*|mov\w* (to|from|team)|swap\w*|new team)\b"
OVERVIEW = r"\bhow many (drivers|races|grands? prix|constructors|teams|different winners|rounds)\b|\b(calendar|overview)\b"
CONSTRUCTOR = r"\b(constructor\w*|teams?)\b"


def _has(message, pattern):
    return re.search(pattern, message or "", flags=re.IGNORECASE) is not None


# --------------------------------------------------------------------------- results
@dataclass
class Step:
    template: str
    params: dict
    fallback: tuple = ()          # (template, params, note) tried when this step returns no rows


@dataclass
class RetrievalResult:
    status: str
    message: str = ""
    runs: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    race: dict = None             # the resolved race, if the question named one
    slots: dict = field(default_factory=dict)


class Clarify(Exception):
    """Raised while planning when a slot is missing or ambiguous."""


# --------------------------------------------------------------------------- planning helpers
def _period(slots):
    y, yf, yt = slots.get("year"), slots.get("yearFrom"), slots.get("yearTo")
    if y is not None and yf is None and yt is None:
        return {"yearFrom": y, "yearTo": y}
    return {"yearFrom": yf, "yearTo": yt}


def _is_range(slots):
    p = _period(slots)
    return p["yearFrom"] is None or p["yearTo"] is None or p["yearFrom"] != p["yearTo"]


def _need(slots, key, question):
    if slots.get(key) is None:
        raise Clarify(question)


def _race_named(slots):
    return slots.get("raceName") is not None or slots.get("circuitId") is not None


def _single_year(slots):
    if slots.get("year") is not None:
        return slots["year"]
    if slots.get("yearFrom") is not None and slots.get("yearFrom") == slots.get("yearTo"):
        return slots["yearFrom"]
    return None


# --------------------------------------------------------------------------- planning
def plan(intent, slots, message):
    """Return (steps, needs_race). Raises Clarify when the user must be asked first.
    Steps that need a race carry raceId=None; retrieve() fills it after resolving the race."""
    s = slots
    per = _period(s)

    if intent == "driver_performance":
        _need(s, "driverId", "Which driver do you mean?")
        if s.get("circuitId") is not None:
            return [Step("driver_at_circuit", {"driverId": s["driverId"], "circuitId": s["circuitId"], **per})], False
        if _has(message, BY_SEASON) and _is_range(s):
            return [Step("driver_stats_by_season", {"driverId": s["driverId"], **per})], False
        return [Step("driver_season_stats", {"driverId": s["driverId"], **per})], False

    if intent == "constructor_performance":
        _need(s, "constructorId", "Which team do you mean?")
        if _has(message, BY_SEASON) and _is_range(s):
            return [Step("constructor_stats_by_season", {"constructorId": s["constructorId"], **per})], False
        return [Step("constructor_stats", {"constructorId": s["constructorId"], **per})], False

    if intent == "head_to_head":
        if s.get("driverId") is None or s.get("driverId2") is None:
            raise Clarify("Which two drivers should I compare?")
        if s["driverId"] == s["driverId2"]:
            raise Clarify("Those are the same driver. Which second driver should I compare with?")
        base = {"driverId": s["driverId"], "driverId2": s["driverId2"], **per}
        step = Step("head_to_head_teammates", {**base, "constructorId": s.get("constructorId")})
        if s.get("constructorId") is None:
            step.fallback = ("head_to_head_all_races", base,
                             "The two drivers were never teammates in the selected period, so the "
                             "rows compare every race they both entered, whatever their teams.")
        return [step], False

    if intent == "race_results":
        _race_slots(s)
        if _has(message, FASTEST_LAP):
            return [Step("race_fastest_lap", {"raceId": None})], True
        params = {"raceId": None, "position": s.get("position"), "driverId": s.get("driverId")}
        if s.get("position") is not None or s.get("driverId") is not None or _has(message, FULL):
            params["maxPosition"] = 25
        elif s.get("limit") is not None:
            params["maxPosition"] = s["limit"]
        elif _has(message, WIN) and not _has(message, r"\bpodium\b"):
            params["maxPosition"] = 1
        else:
            params["maxPosition"] = 3
        return [Step("race_result", params)], True

    if intent == "circuit_facts":
        _need(s, "circuitId", "Which circuit do you mean?")
        if _has(message, MOST_WINS):
            return [Step("circuit_top_winners", {"circuitId": s["circuitId"], **per})], False
        return [Step("circuit_info", {"circuitId": s["circuitId"], **per})], False

    if intent == "qualifying_grid":
        if _race_named(s):
            _race_slots(s)
            if _has(message, GAINS):
                return [Step("race_grid_gains", {"raceId": None, "limit": s.get("limit") or 5})], True
            if s.get("driverId") is not None:
                max_pos = 25
            elif _has(message, POLE):
                max_pos = 1
            else:
                max_pos = s.get("limit") or 10
            p = {"raceId": None, "maxPosition": max_pos, "driverId": s.get("driverId")}
            return [Step("race_qualifying", p, fallback=(
                "race_grid_order", dict(p),
                "This race has no qualifying records in the graph (qualifying data starts in 1994), "
                "so the rows show the starting grid from the race results."))], True
        if s.get("driverId") is not None:
            if _has(message, GAINS):
                return [Step("driver_grid_vs_finish", {"driverId": s["driverId"], **per})], False
            return [Step("driver_qualifying_summary", {"driverId": s["driverId"], **per})], False
        year = _single_year(s)
        if year is not None:
            return [Step("season_poles", {"year": year}, fallback=(
                "season_pole_starts", {"year": year},
                "This season has no qualifying records in the graph, so the rows count starts "
                "from grid slot 1 instead of qualifying poles."))], False
        raise Clarify("Which race, driver or season do you mean?")

    if intent == "pit_stops":
        if _race_named(s):
            _race_slots(s)
            if _has(message, FASTEST):
                return [Step("race_fastest_pitstops", {"raceId": None, "driverId": s.get("driverId"),
                                                       "limit": s.get("limit") or 5})], True
            if s.get("driverId") is not None or _has(message, PER_DRIVER):
                return [Step("race_stops_per_driver", {"raceId": None, "driverId": s.get("driverId")})], True
            if _has(message, AVERAGE):
                return [Step("race_pitstop_summary", {"raceId": None})], True
            return [Step("race_pitstop_summary", {"raceId": None}),
                    Step("race_fastest_pitstops", {"raceId": None, "limit": 3})], True
        if s.get("driverId") is not None:
            return [Step("driver_pitstop_summary", {"driverId": s["driverId"], **per})], False
        raise Clarify("Which race (Grand Prix and year) or which driver do you mean?")

    if intent == "season_history":
        if _has(message, CHANGES):
            yf, yt = s.get("yearFrom"), s.get("yearTo")
            if (yf is None or yt is None or yf == yt) and s.get("year") is not None:
                yf, yt = s["year"] - 1, s["year"]               # "changed teams in 2021" -> 2020 vs 2021
            if yf is None or yt is None or yf == yt:
                raise Clarify("Between which two seasons should I compare teams?")
            return [Step("team_changes", {"yearFrom": yf, "yearTo": yt})], False
        year = _single_year(s)
        if year is None:
            raise Clarify("Which season do you mean?")
        if _has(message, OVERVIEW):
            return [Step("season_overview", {"year": year})], False
        if _has(message, CONSTRUCTOR):
            return [Step("season_constructor_table", {"year": year, "limit": s.get("limit") or 10})], False
        return [Step("season_driver_table", {"year": year, "limit": s.get("limit") or 10})], False

    if intent == "driver_profile":
        _need(s, "driverId", "Which driver do you mean?")
        return [Step("driver_profile", {"driverId": s["driverId"]})], False

    raise ValueError(f"No retrieval plan for intent {intent!r}")


def _race_slots(s):
    if not _race_named(s):
        raise Clarify("Which race do you mean? Please give the Grand Prix (or circuit) and the year.")
    if s.get("year") is None:
        raise Clarify("Which season? Please give the year of the race.")


def resolve_race(client, slots):
    """Race name / circuit + year -> one race. Returns (race_row | None, clarify_question | None)."""
    run = client.run("resolve_race", {"raceName": slots.get("raceName"),
                                      "circuitId": slots.get("circuitId"), "year": slots.get("year")})
    if len(run.rows) == 1:
        return run.rows[0], None, run
    if len(run.rows) > 1:
        options = "; ".join(f"{r['Race']} ({r['Date']})" for r in run.rows)
        return None, f"There were several races there in {slots.get('year')}: {options}. Which one?", run
    return None, None, run


# --------------------------------------------------------------------------- retrieval
def retrieve(client, intent, slots, message=""):
    slots = {k: v for k, v in (slots or {}).items() if v is not None}

    if intent == "out_of_scope":
        return RetrievalResult("out_of_scope", OUT_OF_SCOPE_MESSAGE, slots=slots)

    if intent == "podium_prediction":
        result = RetrievalResult("prediction", slots=slots)
        if _race_named(slots) and slots.get("year") is not None:
            race, question, run = resolve_race(client, slots)
            result.runs.append(run)
            result.race = race
            if question:
                result.status, result.message = "clarify", question
        return result

    try:
        steps, needs_race = plan(intent, slots, message)
    except Clarify as c:
        return RetrievalResult("clarify", str(c), slots=slots)

    result = RetrievalResult("ok", slots=slots)
    if needs_race:
        race, question, run = resolve_race(client, slots)
        result.runs.append(run)
        if question:
            result.status, result.message = "clarify", question
            return result
        if race is None:
            result.status, result.message = "empty", EMPTY_RESULT_MESSAGE
            result.notes.append("No race in the graph matches that Grand Prix / circuit and season.")
            return result
        result.race = race
        for st in steps:
            st.params["raceId"] = race["raceId"]
            if st.fallback:
                st.fallback = (st.fallback[0], {**st.fallback[1], "raceId": race["raceId"]}, st.fallback[2])

    for st in steps:
        run = client.run(st.template, st.params)
        if run.empty and st.fallback:
            fb_template, fb_params, note = st.fallback
            run = client.run(fb_template, fb_params)
            if not run.empty:
                result.notes.append(note)
        result.runs.append(run)

    answer_runs = [r for r in result.runs if r.template != "resolve_race"]
    if all(r.empty for r in answer_runs):
        result.status, result.message = "empty", EMPTY_RESULT_MESSAGE
    return result
