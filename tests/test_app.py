"""Step 5: the integration layer (src/app/core.py) and the Streamlit app itself (app.py, run headless)."""
import json

import pytest

from src.app import core
from src.kg.db import Subgraph, TemplateRun
from src.kg.templates import TEMPLATES
from src.llm.answer import API_ERROR
from src.llm.config import ModelSpec
from src.llm.turnlog import TurnLogger
from src.nlp import Preprocessor, RuleIntentClassifier, SessionState
from src.predict.artifacts import load_artifacts
from src.predict.service import PredictionService
from tests import m1_fixture
from tests.fakes import FakeKG, FakeLLM
from tests.helpers import extractor, gazetteer

SPECS = [ModelSpec("model-a", "groq", "a"), ModelSpec("model-b", "groq", "b")]
GRAPH = Subgraph(
    nodes=[{"id": "d", "label": "Driver", "name": "Lewis Hamilton", "properties": {"driverId": 1}},
           {"id": "r", "label": "Result", "name": "#7 (P1)", "properties": {"positionOrder": 1}},
           {"id": "x", "label": "Race", "name": "2019 German Grand Prix", "properties": {"raceId": 1020}}],
    edges=[{"id": "e1", "type": "BY_DRIVER", "source": "r", "target": "d", "source_name": "#7 (P1)",
            "target_name": "Lewis Hamilton"},
           {"id": "e2", "type": "FOR_RACE", "source": "r", "target": "x", "source_name": "#7 (P1)",
            "target_name": "2019 German Grand Prix"}],
    statements=["(Result #7 (P1))-[:BY_DRIVER]->(Driver Lewis Hamilton)",
                "(Result #7 (P1))-[:FOR_RACE]->(Race 2019 German Grand Prix)"])


class GraphKG(FakeKG):
    """FakeKG + the template's own description / graph flag, and a subgraph for graph-shaped answers."""

    def run(self, name, params=None):
        r = super().run(name, params)
        return TemplateRun(r.template, r.cypher, r.params, r.rows, r.columns, r.latency_ms,
                           TEMPLATES[name].description, TEMPLATES[name].graph)

    def run_subgraph(self, name, params):
        return GRAPH


def make(tmp_path, behaviour="good"):
    kg, g = GraphKG(), gazetteer()
    art = load_artifacts(str(m1_fixture.build(tmp_path / "m1")))
    return core.Assistant(kg, Preprocessor(extractor(), RuleIntentClassifier()), g, FakeLLM(behaviour), SPECS,
                          PredictionService(kg, g, art=art), TurnLogger(tmp_path / "turns.jsonl"))


@pytest.fixture
def assistant(tmp_path):
    return make(tmp_path)


IDS = ["model-a", "model-b"]


# ------------------------------------------------------------------------------- core
def test_chat_answer_two_models_trace_and_log(assistant, tmp_path):
    st = SessionState()
    t = assistant.chat("How many wins did Hamilton have at Silverstone before 2020?", st, IDS)
    assert t.status == "ok" and [a.model_id for a in t.answers] == IDS and all(a.ok for a in t.answers)
    assert t.show_trace and t.runs and t.runs[0].cypher and t.intent
    assert any(m["name"] == "Lewis Hamilton" for m in t.entities)
    assert t.answers[0].prompt_version == core.DEPLOYED_PROMPT and t.answers[0].mode == core.DEPLOYED_MODE
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[-1])
    for key in ("message", "intent", "entities", "retrieval", "answers"):
        assert key in rec
    a = rec["answers"][0]
    assert a["prompt"] and a["model"] == "model-a" and "latency_ms" in a and "input_tokens" in a
    assert rec["retrieval"][0]["cypher"] and "rows" in rec["retrieval"][0]


def test_follow_up_uses_the_cache(assistant):
    st = SessionState()
    assistant.chat("How many wins did Hamilton have in 2019?", st, IDS)
    t = assistant.chat("And in 2020?", st, IDS)
    assert t.status == "ok" and t.followup
    assert t.cache_before.get("driver") == "Lewis Hamilton" == t.cache_after.get("driver")
    assert t.cache_after.get("season") == 2020 or t.slots.get("season") == 2020


def test_out_of_domain_refusal_has_no_trace(assistant):
    t = assistant.chat("What is the capital of France?", SessionState(), IDS)
    assert t.status == "out_of_scope" and not t.show_trace and not t.runs and not t.answers
    assert "Formula 1" in t.reply


def test_graph_answer_gets_a_subgraph_and_dot(assistant):
    t = assistant.chat("Who won the 2019 German Grand Prix?", SessionState(), IDS)
    graph_runs = [i for i, r in enumerate(t.runs) if r.graph]
    assert graph_runs and all(i in t.subgraphs for i in graph_runs)
    dot = core.subgraph_dot(t.subgraphs[graph_runs[0]])
    assert dot.startswith("digraph") and "BY_DRIVER" in dot and "->" in dot


def test_failed_call_shows_api_error_and_the_direct_reading(tmp_path):
    a = make(tmp_path, "fail")
    t = a.chat("How many wins did Hamilton have at Silverstone before 2020?", SessionState(), IDS)
    assert all(x.display_error == API_ERROR and not x.ok and x.text for x in t.answers)


def test_chat_opens_the_prediction_view_and_predicts(assistant, tmp_path):
    t = assistant.chat("Predict Norris at the 2024 Miami Grand Prix starting from P3", SessionState(), IDS)
    assert t.status == "prediction" and t.prediction
    fields, info = t.prediction["fields"], t.prediction["info"]
    assert fields["grid"] == {"value": 3, "source": "you"}
    assert all(v["source"] != "you" for k, v in fields.items() if k != "grid")      # shown in gray
    out, answers = assistant.predict(fields, info, IDS)
    assert not out.errors and 0 <= out.prediction.probability <= 1 and len(answers) == 2
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[-1])
    assert rec["status"] == "prediction" and rec["probability"] is not None and rec["inputs"]["grid"]["value"] == 3


def test_manual_out_of_range_is_refused_without_probability(assistant, tmp_path):
    spec = assistant.form_spec()
    fields = {f["key"]: {"value": f["default"], "source": "you"} for f in spec}
    fields["grid"]["value"] = 45
    out, answers = assistant.predict(fields, {}, IDS)
    assert out.errors and out.prediction is None and answers == []
    assert any("Grid position" in e and "outside the valid range" in e for e in out.errors)
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[-1])
    assert rec["status"] == "refused" and rec["probability"] is None


# ------------------------------------------------------------------------------- the Streamlit app
@pytest.fixture
def app(assistant, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    st.cache_resource.clear()
    monkeypatch.setattr(core, "build_assistant", lambda config="config.txt": (assistant, []))
    from pathlib import Path
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    return at


def _texts(at):
    return [m.value for m in at.markdown]


def test_app_chat_view(app):
    at = app
    at.chat_input[0].set_value("How many wins did Hamilton have at Silverstone before 2020?").run()
    assert not at.exception, at.exception
    texts = " ".join(_texts(at))
    assert 'model-id">model-a<' in texts and 'model-id">model-b<' in texts    # two labelled answers
    assert len(at.expander) == 1 and at.expander[0].label == "Retrieval trace"
    assert any(c.language == "cypher" for c in at.code)                       # the Cypher query
    assert any("chip" in t and "Lewis Hamilton" in t for t in _texts(at))      # the entity cache
    at.chat_input[0].set_value("And in 2020?").run()
    assert not at.exception, at.exception
    assert any("Taken from the entity cache" in i.value for i in at.info)
    at.chat_input[0].set_value("What is the capital of France?").run()
    assert len(at.expander) == 2                                               # the refusal adds no trace
    assert any("Formula 1" in t for t in _texts(at))
    assert any("Grand Prix" in t for t in _texts(at))


def test_app_prediction_from_chat_and_refusal(app):
    at = app
    at.chat_input[0].set_value("Predict Norris at the 2024 Miami Grand Prix starting from P3").run()
    assert not at.exception, at.exception
    assert at.session_state["view"] == "Prediction"
    assert len(at.number_input) == 14 and at.number_input(key="in_grid").value == 3
    predict = next(b for b in at.button if b.label == "Predict")
    predict.click().run()
    assert not at.exception, at.exception
    page = " ".join(_texts(at))
    assert "chance of a podium" in page and "Predicted:" in page and "Actual finish" in page
    assert 'model-id">model-a<' in page and 'model-id">model-b<' in page      # explanations beside the plot
    at.number_input(key="in_grid").set_value(45)
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception, at.exception
    page = " ".join(_texts(at))
    assert "No prediction" in page and "outside the valid range" in page
    assert "chance of a podium" not in page


def test_app_manual_form_missing_value_is_refused(app):
    at = app
    at.button_group(key="view").set_value("Prediction").run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Predict").click().run()
    page = " ".join(_texts(at))
    assert "Grid position is required" in page and "chance of a podium" not in page
