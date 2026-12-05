"""Offline checks of the template library (no database needed):  pytest -q"""
import re

import pytest

from src.kg.intents import ALL_INTENTS, INTENTS, QUESTION_TYPES, RETRIEVAL_INTENTS
from src.kg.templates import TEMPLATES

AGG = re.compile(r"\b(count|sum|avg|min|max|collect)\s*\(", re.I)


def _last_clause(cypher):
    """Text from the last RETURN to the end."""
    return cypher[cypher.upper().rfind("RETURN"):]


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_ends_with_limit_or_aggregation(name):
    t = TEMPLATES[name]
    for q in [t.cypher] + ([t.subgraph] if t.subgraph else []):
        body = q.strip()
        ends_with_limit = re.search(r"\bLIMIT\s+(\d+|\$\w+)\s*$", body, re.I) is not None
        aggregated = AGG.search(body) is not None
        assert ends_with_limit or aggregated, f"{name}: needs LIMIT or an aggregation"


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_declared_params_match_query(name):
    t = TEMPLATES[name]
    used = set(re.findall(r"\$(\w+)", t.cypher))
    assert used == set(t.params), f"{name}: query uses {sorted(used)}, declared {sorted(t.params)}"
    if t.subgraph:
        assert set(re.findall(r"\$(\w+)", t.subgraph)) <= set(t.params)
    assert set(t.required) <= set(t.params)


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_no_text_formatting_in_queries(name):
    """User values must travel as $parameters, never be formatted into the query."""
    t = TEMPLATES[name]
    for q in [t.cypher, t.subgraph]:
        assert "%s" not in q and "{0}" not in q and "{}" not in q


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_named_columns(name):
    ret = _last_clause(TEMPLATES[name].cypher)
    items = ret.split("ORDER BY")[0].split("LIMIT")[0][len("RETURN"):]
    for item in re.split(r",(?![^\[\(\{]*[\]\)\}])", items):
        item = item.strip()
        if item:   # bare names (already aliased in WITH) or "expr AS Name"
            assert re.fullmatch(r"\w+", item) or re.search(r"\bAS\s+\w+$", item), f"{name}: unnamed {item!r}"


def test_schema_only():
    """No label or relationship type outside the Milestone 2 schema."""
    labels = {"Driver", "Constructor", "Circuit", "Season", "Status", "Race", "Result", "Qualifying", "PitStop"}
    rels = {"AT_CIRCUIT", "IN_SEASON", "FOR_RACE", "BY_DRIVER", "FOR_CONSTRUCTOR", "HAS_STATUS"}
    for t in TEMPLATES.values():
        for q in [t.cypher, t.subgraph]:
            assert set(re.findall(r"\(\w*:(\w+)", q)) <= labels, t.name
            assert set(re.findall(r"\[\w*:(\w+)\]", q)) <= rels, t.name
            assert not re.search(r"\b(CREATE|MERGE|DELETE|SET|REMOVE|DETACH)\b", q), t.name


def test_intent_requirements():
    assert len(ALL_INTENTS) >= 10
    assert "out_of_scope" in ALL_INTENTS and "podium_prediction" in ALL_INTENTS
    for intent in RETRIEVAL_INTENTS:
        assert intent in QUESTION_TYPES
        assert len(QUESTION_TYPES[intent]) >= 4, intent
        assert len({qt[0] for qt in QUESTION_TYPES[intent]}) >= 4, f"{intent}: types must differ"
        assert any(t.intent == intent for t in TEMPLATES.values()), intent
    for intent in ALL_INTENTS:
        assert len(INTENTS[intent]["examples"]) >= 4
    rows = {INTENTS[i]["brief_row"] for i in RETRIEVAL_INTENTS}
    for row in ["Driver performance", "Constructor performance", "Head-to-head",
                "Race and circuit facts", "Qualifying and grid", "Pit stops and strategy",
                "Season and history"]:
        assert row in rows, row


def test_question_type_templates_exist():
    for intent, types in QUESTION_TYPES.items():
        for _, _, template in types:
            assert template.split()[0] in TEMPLATES, template
