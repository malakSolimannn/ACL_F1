"""LLM layer tests: prompt structure, fallback, client failure handling, metrics, evaluation dry run."""
import json

import pytest

from src.eval import metrics as M
from src.llm.answer import API_ERROR, direct_reading, generate_answer
from src.llm.client import LLMClient
from src.llm.config import ModelSpec
from src.llm.prompts import PERSONA, build_messages
from tests.fakes import FakeKG, FakeLLM
from tests.helpers import extractor

CTX = {"question": "How reliable was Williams between 2014 and 2021?", "intent": "constructor_performance",
       "entities": {"team": "Williams", "seasons": "2014–2021"}, "scope": "Reliability = Classified / Entries.",
       "notes": [], "results": [{"template": "constructor_stats",
                                 "rows": [{"Constructor": "Williams", "Entries": 320, "Classified": 266, "Reliability": 0.8313}]}]}
SPEC = ModelSpec("m1", "groq", "x/y")


def test_prompt_has_persona_context_task():
    msgs = build_messages(CTX, "zero")
    assert msgs[0]["content"] == PERSONA and len(msgs) == 2
    user = msgs[-1]["content"]
    for part in ("CONTEXT", "QUESTION:", "INTENT:", "ENTITIES:", "SCOPE:", "RESULTS", "TASK", "Quote every number exactly"):
        assert part in user


def test_few_shot_adds_three_worked_examples_and_same_final_context():
    zero, few = build_messages(CTX, "zero"), build_messages(CTX, "few")
    assert len(few) == len(zero) + 6
    assert few[-1]["content"].endswith(zero[-1]["content"]) and "REAL QUESTION" in few[-1]["content"]
    assert [m["role"] for m in few[1:7]] == ["user", "assistant"] * 3


def test_v2_only_adds_the_coverage_check():
    v1, v2 = build_messages(CTX, "zero", "v1")[-1]["content"], build_messages(CTX, "zero", "v2")[-1]["content"]
    assert "COVERAGE CHECK FIRST" in v2 and "COVERAGE CHECK" not in v1
    assert v1.split("TASK")[0] == v2.split("TASK")[0]          # same context, only the task differs


def test_latency_excludes_rate_limit_waits(monkeypatch):
    calls = {"n": 0}

    class Resp:
        def __init__(self, code):
            self.status_code, self.headers, self.text = code, {"retry-after": "0"}, ""
        def json(self):
            return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

    def post(*a, **k):
        calls["n"] += 1
        return Resp(429 if calls["n"] == 1 else 200)
    monkeypatch.setattr("src.llm.client.requests.post", post)
    r = LLMClient({"GROQ_API_KEY": "k"}, max_retries=2).chat(SPEC, [{"role": "user", "content": "q"}])
    assert r.ok and calls["n"] == 2 and r.waited_s >= 0.5 and r.latency_ms < 500


def test_failure_shows_only_api_error_and_falls_back_to_the_rows():
    a = generate_answer(FakeLLM("fail"), SPEC, CTX)
    assert not a.ok and a.display_error == API_ERROR and "503" in a.error_detail
    assert "Reliability: 0.8313" in a.text and a.text == direct_reading(CTX)


def test_missing_key_never_raises():
    r = LLMClient({}).chat(SPEC, [{"role": "user", "content": "hi"}])
    assert not r.ok and "missing API key" in r.error


def test_client_strips_think_tags_and_reads_usage(monkeypatch):
    class Resp:
        status_code, headers, text = 200, {}, ""
        def json(self):
            return {"choices": [{"message": {"content": "<think>hmm</think>Williams: 0.8313."}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 9}}
    monkeypatch.setattr("src.llm.client.requests.post", lambda *a, **k: Resp())
    r = LLMClient({"GROQ_API_KEY": "k"}).chat(SPEC, [{"role": "user", "content": "q"}])
    assert r.ok and r.text == "Williams: 0.8313." and r.input_tokens == 120 and r.output_tokens == 9


def test_metrics():
    rows = CTX["results"][0]["rows"]
    good = "Williams classified 266 of 320 entries, a reliability of 83.13% (Grand Prix data only)."
    bad = "Williams was 83% reliable with 270 finishes, more than Ferrari."
    assert M.correctness(good, rows, ["Reliability", "Classified"]) == (1.0, [])
    assert M.unsupported_numbers(good, CTX) == [] and M.unsupported_names(good, CTX, extractor()) == []
    assert M.unsupported_numbers(bad, CTX) == ["270"] and M.unsupported_names(bad, CTX, extractor()) == ["Ferrari"]
    assert M.unsupported_numbers("about 0.83", CTX) == ["0.83"]               # rounded = not quoted exactly
    assert M.says_insufficient("The results don't include lap times.")
    assert not M.says_insufficient("Williams classified 266 entries.")
    assert M.causal_hint("He won because he started first") == "because"
    assert M.contains("born on 29 July 1981", "1981-07-29") and M.contains("Verstappen won", "Max Verstappen", "Driver")


def test_eval_dry_run(tmp_path, monkeypatch):
    import scripts.eval_llm as ev
    from src.nlp import Preprocessor, RuleIntentClassifier
    from tests.helpers import gazetteer
    qa = ev.QA_SET.resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ev, "QA_SET", qa)
    g = gazetteer()
    pre = Preprocessor(extractor(), RuleIntentClassifier())
    kg = FakeKG(empty_templates={"driver_at_circuit"} if False else ())
    specs = [ModelSpec("good", "groq", "g"), ModelSpec("bad", "groq", "b")]

    class Router:          # one fake per model id
        good, bad = FakeLLM("good"), FakeLLM("bad")
        def chat(self, spec, messages, **kw):
            return getattr(self, spec.id).chat(spec, messages, **kw)

    ev.main(["--tag", "dry"], kg=kg, llm=Router(), pre=pre, gaz=g, specs=specs)
    out = tmp_path / "docs" / "llm_eval" / "dry"
    summary = json.loads((out / "summary.json").read_text())
    good, bad = summary["models"]["good|zero"], summary["models"]["bad|zero"]
    assert good["faithfulness"] > bad["faithfulness"] and bad["faithfulness"] == 0.0
    assert summary["system"]["oos_refusal"] == 1.0
    for f in ("summary.md", "answers.csv", "error_analysis.md", "qualitative_sheet.csv", "prompt_examples.md"):
        assert (out / f).exists()
    assert "hallucination" in (out / "error_analysis.md").read_text()


def test_chat_turn_logs_every_required_field(tmp_path, capsys):
    from scripts.chat_cli import show_turn
    from src.llm.turnlog import TurnLogger
    from src.nlp import Preprocessor, RuleIntentClassifier, SessionState
    from tests.helpers import gazetteer
    pre, g, st = Preprocessor(extractor(), RuleIntentClassifier()), gazetteer(), SessionState()
    logger = TurnLogger(tmp_path / "turns.jsonl")
    specs = [ModelSpec("a", "groq", "a"), ModelSpec("b", "groq", "b")]
    show_turn("How reliable was Williams between 2014 and 2021?", pre, g, FakeKG(), st, FakeLLM("fail"), specs, "few", logger)
    show_turn("What's the weather in Cairo?", pre, g, FakeKG(), st, FakeLLM("good"), specs, "few", logger)
    out = capsys.readouterr().out
    assert out.count("API connection error") == 2 and "HTTP 503" not in out     # only the generic message is shown
    recs = [json.loads(line) for line in (tmp_path / "turns.jsonl").read_text().splitlines()]
    first = recs[0]
    for k in ("message", "intent", "entities", "slots", "retrieval", "answers"):
        assert k in first
    run = first["retrieval"][0]
    assert run["template"] == "constructor_stats" and "MATCH" in run["cypher"] and run["params"]["constructorId"] == 3
    ans = first["answers"][0]
    for k in ("model", "answer", "prompt", "latency_ms", "input_tokens", "output_tokens"):
        assert k in ans
    assert recs[1]["status"] == "out_of_scope" and recs[1]["retrieval"] == []


def test_curly_apostrophe_counts_as_insufficient():
    assert M.says_insufficient("The knowledge graph results don’t include the number of laps led.")


def test_follow_up_and_clarification_reach_the_prompt_in_full():
    from types import SimpleNamespace as NS
    from src.llm.answer import build_context
    from tests.helpers import gazetteer
    retr = NS(runs=[NS(template="driver_season_stats", rows=[{"Driver": "Lando Norris", "Podiums": 1}])], notes=[])
    pre = NS(intent="driver_performance", slots={"driverId": 846, "year": 2022}, notes=[],
             intent_source="cache", keyword_text="How many podiums did Leclerc get in 2022? What about Norris?")
    ctx = build_context("What about Norris?", pre, retr, gazetteer())
    assert ctx["question"] == "What about Norris?" and ctx["follow_up_to"] == "How many podiums did Leclerc get in 2022?"
    user = build_messages(ctx, "few")[-1]["content"]
    assert "FOLLOW-UP TO: How many podiums did Leclerc get in 2022?" in user and "REAL QUESTION" in user
    pre.intent_source, pre.keyword_text = "clarification", "How many points did Schumacher score in his career?"
    assert build_context("Michael", pre, retr, gazetteer())["question"] == pre.keyword_text


# --------------------------------------------------------------------------- metric validation fixes
def test_metric_false_alarms_from_the_first_run():
    from src.eval.metrics import caveat_phrase, correctness, unsupported_names, unsupported_numbers
    from tests.helpers import extractor
    # qa05: "you’re" must not become the 1960s constructor "RE"
    ex = extractor()
    assert all(m["name"] != "RE" for m in ex.extract("the figure you’re looking for").mentions)
    # qa25: a space or a narrow no-break space as the thousands separator
    ctx = {"results": [{"rows": [{"Duration": "27.489", "Milliseconds": 27489, "Lap": 43}]}]}
    assert unsupported_numbers("27.489 s (27 489 ms), lap 43", ctx) == []
    assert unsupported_numbers("27.489 s (27 489 ms)", ctx) == []
    assert unsupported_numbers("about 27 500 ms", ctx) != []           # a new number is still caught
    # qa32: all 6 drivers listed, the count "6" not written
    rows = [{"Driver": n, "Drivers_Changed": 6} for n in
            ["Carlos Sainz", "Daniel Ricciardo", "Esteban Ocon", "Lance Stroll", "Sebastian Vettel", "Sergio Perez"]]
    ans = "Sainz, Ricciardo, Ocon, Stroll, Vettel and Pérez changed teams."
    assert correctness(ans, rows, ["Driver", "Drivers_Changed"], 6) == (1.0, [])
    score, missing = correctness("Sainz and Ricciardo changed teams.", rows, ["Driver", "Drivers_Changed"], 6)
    assert "Drivers_Changed=6" in missing and score < 0.5                # an incomplete list does not get the count
    # qa08: a season range with the values in order
    pts = [{"Season": y, "Points": p} for y, p in zip(range(2010, 2015), [498.0, 650.0, 460.0, 596.0, 405.0])]
    ans = "Red Bull scored 498.0, 650.0, 460.0, 596.0 and 405.0 points from 2010 to 2014 respectively."
    assert correctness(ans, pts, ["Season", "Points"], 5) == (1.0, [])
    assert correctness("Red Bull scored 498.0 in 2010.", pts, ["Season", "Points"], 5)[0] < 0.5
    # needless caveat: the sprint scope note the prompt asks for is not a caveat; a real one is
    assert caveat_phrase("He scored 454 points (Grand Prix points only, no sprints included).") == ""
    assert caveat_phrase("Sprint results are not included in these figures.") == ""
    assert caveat_phrase("The knowledge graph results don't include laps led. He won 19 races.") != ""
