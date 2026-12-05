"""Router tests with a fake database (no Neo4j needed):  pytest -q"""
from datetime import date

import pytest

from src.kg.db import TemplateError, TemplateRun, prepare_params
from src.kg.router import retrieve
from src.kg.templates import TEMPLATES


class FakeClient:
    """Returns canned rows per template and records every call."""

    def __init__(self, rows=None):
        self.rows = rows or {}
        self.calls = []

    def run(self, name, params=None):
        sent = prepare_params(name, params)          # same validation as the real client
        self.calls.append((name, sent))
        rows = self.rows.get(name, [{"ok": 1}])
        if callable(rows):
            rows = rows(sent)
        return TemplateRun(name, TEMPLATES[name].cypher, sent, rows, list(rows[0]) if rows else [], 1.0)


ONE_RACE = {"resolve_race": [{"raceId": 1010, "Race": "German Grand Prix", "Year": 2019,
                              "Round": 11, "Date": "2019-07-28", "Circuit": "Hockenheimring"}]}


def names(client):
    return [c[0] for c in client.calls]


# ---------------------------------------------------------------- race questions
def test_who_won_resolves_race_then_asks_for_winner_only():
    c = FakeClient(ONE_RACE)
    r = retrieve(c, "race_results", {"raceName": "German Grand Prix", "year": 2019},
                 "Who won the 2019 German Grand Prix?")
    assert r.status == "ok" and names(c) == ["resolve_race", "race_result"]
    assert c.calls[1][1]["raceId"] == 1010 and c.calls[1][1]["maxPosition"] == 1


def test_podium_question_gets_top_three():
    c = FakeClient(ONE_RACE)
    retrieve(c, "race_results", {"raceName": "German Grand Prix", "year": 2019}, "Who was on the podium?")
    assert c.calls[1][1]["maxPosition"] == 3


def test_position_question():
    c = FakeClient(ONE_RACE)
    retrieve(c, "race_results", {"circuitId": 14, "year": 2020, "position": 5}, "Who finished fifth at Monza in 2020?")
    assert c.calls[1][1]["position"] == 5


def test_fastest_lap_template():
    c = FakeClient(ONE_RACE)
    retrieve(c, "race_results", {"raceName": "British Grand Prix", "year": 2023}, "Who set the fastest lap?")
    assert names(c)[-1] == "race_fastest_lap"


def test_missing_year_asks_user():
    c = FakeClient()
    r = retrieve(c, "race_results", {"raceName": "German Grand Prix"}, "Who won the German GP?")
    assert r.status == "clarify" and "year" in r.message.lower() and c.calls == []


def test_two_races_same_circuit_same_year_asks_which():
    c = FakeClient({"resolve_race": [
        {"raceId": 1, "Race": "Austrian Grand Prix", "Year": 2020, "Round": 1, "Date": "2020-07-05", "Circuit": "Red Bull Ring"},
        {"raceId": 2, "Race": "Styrian Grand Prix", "Year": 2020, "Round": 2, "Date": "2020-07-12", "Circuit": "Red Bull Ring"}]})
    r = retrieve(c, "race_results", {"circuitId": 70, "year": 2020}, "Who won at the Red Bull Ring in 2020?")
    assert r.status == "clarify" and "Styrian" in r.message


def test_unknown_race_is_empty_not_invented():
    c = FakeClient({"resolve_race": []})
    r = retrieve(c, "race_results", {"raceName": "Moon Grand Prix", "year": 2019}, "Who won?")
    assert r.status == "empty" and "no data" in r.message


# ---------------------------------------------------------------- driver / team
def test_driver_with_circuit_uses_circuit_template():
    c = FakeClient()
    retrieve(c, "driver_performance", {"driverId": 1, "circuitId": 9, "yearTo": 2019},
             "How many wins did Hamilton have at Silverstone before 2020?")
    assert names(c) == ["driver_at_circuit"] and c.calls[0][1]["yearTo"] == 2019


def test_single_year_becomes_range():
    c = FakeClient()
    retrieve(c, "driver_performance", {"driverId": 844, "year": 2022}, "How many podiums did Leclerc get in 2022?")
    assert c.calls[0][1]["yearFrom"] == 2022 and c.calls[0][1]["yearTo"] == 2022


def test_per_season_breakdown():
    c = FakeClient()
    retrieve(c, "constructor_performance", {"constructorId": 9, "yearFrom": 2010, "yearTo": 2014},
             "Show Red Bull's points per season from 2010 to 2014")
    assert names(c) == ["constructor_stats_by_season"]


def test_missing_driver_asks():
    r = retrieve(FakeClient(), "driver_performance", {"year": 2021}, "How many wins in 2021?")
    assert r.status == "clarify"


# ---------------------------------------------------------------- head-to-head
def test_head_to_head_falls_back_when_never_teammates():
    c = FakeClient({"head_to_head_teammates": []})
    r = retrieve(c, "head_to_head", {"driverId": 1, "driverId2": 830}, "Hamilton vs Verstappen")
    assert names(c) == ["head_to_head_teammates", "head_to_head_all_races"]
    assert r.status == "ok" and "never teammates" in r.notes[0]


def test_head_to_head_named_team_no_fallback():
    c = FakeClient({"head_to_head_teammates": []})
    r = retrieve(c, "head_to_head", {"driverId": 1, "driverId2": 830, "constructorId": 131}, "at Mercedes")
    assert names(c) == ["head_to_head_teammates"] and r.status == "empty"


def test_same_driver_twice_asks():
    r = retrieve(FakeClient(), "head_to_head", {"driverId": 1, "driverId2": 1}, "Hamilton vs Hamilton")
    assert r.status == "clarify"


# ---------------------------------------------------------------- qualifying / pit stops / seasons
def test_grid_gains_at_a_race():
    c = FakeClient(ONE_RACE)
    retrieve(c, "qualifying_grid", {"circuitId": 14, "year": 2021},
             "Which driver gained the most places from the grid at Monza in 2021?")
    assert names(c) == ["resolve_race", "race_grid_gains"]


def test_old_race_without_qualifying_uses_grid():
    c = FakeClient({**ONE_RACE, "race_qualifying": []})
    r = retrieve(c, "qualifying_grid", {"raceName": "Monaco Grand Prix", "year": 1988}, "Who took pole?")
    assert names(c)[-1] == "race_grid_order" and "1994" in r.notes[0]


def test_pole_question_asks_only_for_first():
    c = FakeClient(ONE_RACE)
    retrieve(c, "qualifying_grid", {"raceName": "Monaco Grand Prix", "year": 2022}, "Who took pole at Monaco?")
    assert c.calls[1][1]["maxPosition"] == 1


def test_season_poles():
    c = FakeClient()
    retrieve(c, "qualifying_grid", {"year": 2014}, "Who had the most poles in 2014?")
    assert names(c) == ["season_poles"]


def test_pit_default_runs_two_templates():
    c = FakeClient(ONE_RACE)
    retrieve(c, "pit_stops", {"raceName": "Dutch Grand Prix", "year": 2022}, "Tell me about pit stops at Zandvoort 2022")
    assert names(c) == ["resolve_race", "race_pitstop_summary", "race_fastest_pitstops"]


def test_pit_fastest():
    c = FakeClient(ONE_RACE)
    retrieve(c, "pit_stops", {"raceName": "Qatar Grand Prix", "year": 2023}, "What was the fastest pit stop?")
    assert names(c)[-1] == "race_fastest_pitstops"


def test_team_changes_one_year_means_previous_year():
    c = FakeClient()
    retrieve(c, "season_history", {"year": 2021}, "Which drivers changed teams in 2021?")
    assert names(c) == ["team_changes"] and c.calls[0][1] == {"yearFrom": 2020, "yearTo": 2021}


def test_constructor_table():
    c = FakeClient()
    retrieve(c, "season_history", {"year": 2009}, "Which constructor scored the most points in 2009?")
    assert names(c) == ["season_constructor_table"]


def test_overview():
    c = FakeClient()
    retrieve(c, "season_history", {"year": 2012}, "How many drivers raced in 2012?")
    assert names(c) == ["season_overview"]


# ---------------------------------------------------------------- scope / prediction
def test_out_of_scope_runs_nothing():
    c = FakeClient()
    r = retrieve(c, "out_of_scope", {"driverId": 1}, "What's the weather?")
    assert r.status == "out_of_scope" and c.calls == [] and r.runs == []


def test_prediction_resolves_race_for_prefill():
    c = FakeClient(ONE_RACE)
    r = retrieve(c, "podium_prediction", {"driverId": 846, "raceName": "Miami Grand Prix", "year": 2024},
                 "Predict Norris at the 2024 Miami Grand Prix")
    assert r.status == "prediction" and r.race["raceId"] == 1010


def test_empty_rows_give_no_data_message():
    c = FakeClient({"driver_season_stats": []})
    r = retrieve(c, "driver_performance", {"driverId": 1, "year": 1960}, "Hamilton wins in 1960")
    assert r.status == "empty" and "no data" in r.message


# ---------------------------------------------------------------- parameter validation
def test_params_validation():
    with pytest.raises(TemplateError):
        prepare_params("driver_season_stats", {})                        # missing driver
    with pytest.raises(TemplateError):
        prepare_params("driver_season_stats", {"driverId": 1, "foo": 2})  # unknown parameter
    with pytest.raises(TemplateError):
        prepare_params("driver_season_stats", {"driverId": "1; MATCH (n) DETACH DELETE n"})
    p = prepare_params("race_grid_gains", {"raceId": "1010", "limit": 999})
    assert p == {"raceId": 1010, "limit": 25}                             # cast + capped
    p = prepare_params("driver_at_circuit", {"driverId": 1, "circuitId": 6, "beforeDate": "2024-05-26"})
    assert p["beforeDate"] == date(2024, 5, 26) and p["yearFrom"] is None
    assert prepare_params("race_result", {"raceId": 1})["maxPosition"] == 3  # template default
