"""Session cache + preprocessing pipeline: the brief's follow-up examples, step by step."""
from src.nlp import Preprocessor, RuleIntentClassifier, SessionState, merge_slots
from tests.helpers import extractor


def chat(messages):
    pre, st = Preprocessor(extractor(), RuleIntentClassifier()), SessionState()
    return [pre.process(m, st) for m in messages], st


def test_and_in_2020_replaces_only_the_season():
    (a, b), _ = chat(["How many wins did Hamilton have at Silverstone before 2020?", "And in 2020?"])
    assert b.intent == "driver_performance" and b.intent_source == "cache"
    assert b.slots == {"driverId": 1, "circuitId": 9, "year": 2020}


def test_and_in_2020_keeps_the_team():
    (_, b), _ = chat(["How many points did Ferrari score in 2022?", "And in 2020?"])
    assert b.slots == {"constructorId": 6, "year": 2020}


def test_what_about_norris_keeps_the_season():
    (_, b), _ = chat(["How many podiums did Leclerc get in 2022?", "What about Norris?"])
    assert b.slots == {"driverId": 846, "year": 2022} and b.intent == "driver_performance"


def test_bare_year_and_pronoun_reuse_the_driver():
    (_, b, c), _ = chat(["How many podiums did Leclerc get in 2022?", "2021?", "How many points did he score in 2019?"])
    assert b.slots == {"driverId": 844, "year": 2021}
    assert c.slots["driverId"] == 844 and c.slots["year"] == 2019


def test_out_of_domain_does_not_clear_the_cache():
    (_, oos, c), st = chat(["How many podiums did Leclerc get in 2022?", "What's the weather in Cairo?", "And in 2023?"])
    assert oos.status == "out_of_scope" and oos.cache_before == oos.cache_after
    assert c.slots == {"driverId": 844, "year": 2023} and c.intent == "driver_performance"


def test_ambiguous_driver_is_asked_then_resolved():
    (q, a, b), _ = chat(["How many points did Schumacher score in his career?", "Michael", "And Mick?"])
    assert q.status == "clarify" and "Ralf" in q.message
    assert a.status == "ok" and a.slots["driverId"] == 30 and a.intent == "driver_performance"
    assert b.slots["driverId"] == 854


def test_head_to_head_follow_up_replaces_second_driver():
    (_, b), _ = chat(["Compare Leclerc and Sainz at Ferrari", "What about Hamilton?"])
    assert b.intent == "head_to_head" and b.slots["driverId"] == 844 and b.slots["driverId2"] == 1


def test_new_question_does_not_inherit_the_season():
    (_, b), _ = chat(["How many podiums did Leclerc get in 2022?", "How many points did Ferrari score?"])
    assert b.slots == {"constructorId": 6}          # a new question, not "Ferrari in 2022"


def test_new_question_missing_its_entity_reuses_the_cache():
    (_, b), _ = chat(["Who won the 2019 German Grand Prix?", "Who took pole?"])
    assert b.intent == "qualifying_grid" and b.slots == {"raceName": "German Grand Prix", "year": 2019}


def test_rephrase_and_refusal():
    (a, b, c), _ = chat(["Tell me something about F1", "hello", "Who won in 2030?"])
    assert a.status == "rephrase" and b.status == "out_of_scope" and c.status == "out_of_scope"


def test_place_family_replaced_as_a_whole():
    s = merge_slots({"circuitId": 14, "year": 2021}, {"raceName": "British Grand Prix"}, True, "race_results", "race_results")
    assert s == {"raceName": "British Grand Prix", "year": 2021}


def test_prediction_slots_only_for_prediction():
    (p,), _ = chat(["Predict Norris at the 2024 Miami Grand Prix starting from P3"])
    assert p.intent == "podium_prediction" and p.slots["grid"] == 3
    (q,), _ = chat(["Who started from pole at Monza in 2021?"])
    assert "grid" not in q.slots


def test_follow_up_keeps_the_question_wording_for_the_router():
    (a, b), _ = chat(["Who won the 2019 German Grand Prix?", "And 2018?"])
    assert "Who won" in b.keyword_text and "2018" in b.keyword_text
    (a, b), _ = chat(["Who won the 2019 German Grand Prix?", "How many podiums did Leclerc get in 2022?"])
    assert b.keyword_text == "How many podiums did Leclerc get in 2022?"
