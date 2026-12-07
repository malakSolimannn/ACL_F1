"""Entity extraction tests (small gazetteer, no database)."""
import pytest

from tests.helpers import extractor

EX = extractor()

CASES = [
    ("How many wins did Hamilton have at Silverstone before 2020?", {"driverId": 1, "circuitId": 9, "yearTo": 2019}),
    ("How reliable was Williams between 2014 and 2021?", {"constructorId": 3, "yearFrom": 2014, "yearTo": 2021}),
    ("Who finished ahead more often, Norris or Ricciardo at McLaren?", {"driverId": 846, "driverId2": 817, "constructorId": 1}),
    ("Who won the 2019 German Grand Prix?", {"raceName": "German Grand Prix", "year": 2019}),
    ("Who won the 2019 German GP?", {"raceName": "German Grand Prix", "year": 2019}),
    ("redbull points in 2022", {"constructorId": 9, "year": 2022}),
    ("mercedes amg reliability 2014-2021", {"constructorId": 131, "yearFrom": 2014, "yearTo": 2021}),
    ("Who won at the Red Bull Ring in 2020?", {"circuitId": 70, "year": 2020}),        # circuit, not the team
    ("Imola 2022 winner", {"circuitId": 21, "year": 2022}),
    ("Ferrari points 2022", {"constructorId": 6, "year": 2022}),                          # team, not Imola
    ("Brazil GP 2022 podium", {"raceName": "São Paulo Grand Prix", "year": 2022}),        # renamed race, by year
    ("Brazil GP 2019 podium", {"raceName": "Brazilian Grand Prix", "year": 2019}),
    ("Who finished fifth at Monza in 2020?", {"circuitId": 14, "year": 2020, "position": 5}),
    ("Predict Norris at the 2024 Miami Grand Prix starting from P3", {"driverId": 846, "raceName": "Miami Grand Prix", "year": 2024, "grid": 3}),
    ("Show the top 5 drivers by points in 1998", {"year": 1998, "limit": 5}),
    ("HAM vs VER head to head", {"driverId": 1, "driverId2": 830}),                        # codes in capitals
    ("How did Checo do in 2023?", {"driverId": 815, "year": 2023}),                         # nickname
    ("how many points did Hülkenberg get since 2020", {"driverId": 807, "yearFrom": 2020}),
    ("Verstappen wins in 2021", {"driverId": 830, "year": 2021}),                          # season picks Max
    ("Lotus wins in 2013", {"constructorId": 208, "year": 2013}),                           # season picks Lotus F1
    ("How many races did Prost win?", {"driverId": 117}),                                  # driver beats small team
    ("Brabham wins in 1966", {"constructorId": 34, "year": 1966}),                          # big team beats driver
    ("pit stops at Interlagos in 2019", {"circuitId": 18, "year": 2019}),
    ("who was on pole in the 2022 Mexico City GP", {"raceName": "Mexico City Grand Prix", "year": 2022}),
]


@pytest.mark.parametrize("text,expected", CASES)
def test_slots(text, expected):
    got = EX.extract(text).slots
    for k, v in expected.items():
        assert got.get(k) == v, f"{k}: {got}"


@pytest.mark.parametrize("text,names", [
    ("How many points did Schumacher score?", ["Michael", "Ralf", "Mick"]),
    ("What nationality is Verstappen?", ["Max", "Jos"]),
    ("Hill wins", ["Graham", "Damon", "Phil"]),
    ("Lotus wins", ["Team Lotus", "Lotus F1"]),
])
def test_ambiguous_names_are_asked(text, names):
    out = EX.extract(text)
    assert out.ambiguities and "driverId" not in out.slots
    labels = " ".join(c[2] for c in out.ambiguities[0]["candidates"])
    for n in names:
        assert n in labels


def test_dominant_name_resolved_with_note():
    out = EX.extract("How many wins did Hamilton get?")
    assert out.slots["driverId"] == 1 and "Duncan Hamilton" in out.notes[0]


def test_cache_resolves_ambiguity():
    assert EX.extract("Verstappen podiums", cache={"driverId": 830}).slots["driverId"] == 830
    assert EX.extract("Verstappen podiums", cache={"driverId": 81}).slots["driverId"] == 81


def test_common_words_are_not_drivers():
    out = EX.extract("Will Leclerc win in May at the pace he has?")      # Will Stevens, Michael May, Carlos Pace
    assert out.slots.get("driverId") == 844 and "driverId2" not in out.slots


def test_year_forms():
    assert EX.extract("since 2010").slots == {"yearFrom": 2010}
    assert EX.extract("after 2010").slots == {"yearFrom": 2011}
    assert EX.extract("before 2020").slots == {"yearTo": 2019}
    assert EX.extract("up to 2020").slots == {"yearTo": 2020}
    assert EX.extract("from 2014 to 2021").slots == {"yearFrom": 2014, "yearTo": 2021}
    assert EX.extract("2020 and 2021").slots == {"yearFrom": 2020, "yearTo": 2021}
    assert EX.extract("in 2030").year_out_of_range == [2030]


def test_masking():
    assert EX.extract("How many wins did Hamilton have at Silverstone before 2020?").masked == \
        "how many wins did driver have at circuit before year"


def test_resolve_choice():
    cands = EX.extract("Schumacher").ambiguities[0]["candidates"]
    assert EX.resolve_choice("Michael", cands)[1] == 30
    assert EX.resolve_choice("Mick Schumacher please", cands)[1] == 854
    assert EX.resolve_choice("the second one", cands)[1] == 31
    assert EX.resolve_choice("who knows", cands) is None


def test_f1_words_are_not_surnames():
    assert "driverId" not in EX.extract("Which driver gained the most places at Monza in 2021?").slots
    assert "driverId" not in EX.extract("How many pit stops did each driver make in the 2021 Hungarian Grand Prix?").slots
    assert EX.extract("How many races did Paddy Driver start?").slots["driverId"] == 707     # full name still works
