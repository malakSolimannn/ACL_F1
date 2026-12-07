"""Fake Neo4j and fake LLM clients for offline tests of the LLM layer and its evaluation."""
import json
import re

from src.kg.db import TemplateRun, prepare_params
from src.kg.templates import TEMPLATES
from src.llm.client import LLMResult
from tests.helpers import FIXTURE

GENERIC_ROW = {"Driver": "Max Verstappen", "Constructor": "Red Bull", "Wins": 6, "Points": 291.0, "Podiums": 11,
               "Reliability": 0.8313, "Season": 2019, "Shared_Races": 44, "Driver_A_Ahead": 32, "Driver_B_Ahead": 12,
               "Location": "Budapest", "Country": "Hungary", "Races_Held": 39, "First_Year": 1986, "Lap_Time": "1:30.275",
               "Places_Gained": 16, "Q3_Appearances": 6, "Poles": 11, "Duration_s": "27.489", "Stops": 4,
               "Avg_Stops_Per_Driver": 3.0, "Total_Stops": 46, "Drivers": 25, "Drivers_Changed": 6,
               "Nationality": "German", "Date_Of_Birth": "1981-07-29", "Teams": ["Minardi", "Renault"],
               "Permanent_Number": 14}


class FakeKG:
    def __init__(self, empty_templates=()):
        self.g = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.empty = set(empty_templates)

    def run(self, name, params=None):
        sent = prepare_params(name, params)
        if name == "lookup_drivers":
            rows = self.g["drivers"]
        elif name == "lookup_constructors":
            rows = self.g["constructors"]
        elif name == "lookup_circuits":
            rows = self.g["circuits"]
        elif name == "lookup_race_names":
            rows = self.g["races"]
        elif name == "resolve_race":
            rows = [{"raceId": 1000 + (sent.get("year") or 0), "Race": sent.get("raceName") or "Some Grand Prix",
                     "Year": sent.get("year"), "Round": 1, "Date": f"{sent.get('year')}-07-01", "Circuit": "X"}]
        elif name in self.empty:
            rows = []
        else:
            rows = [dict(GENERIC_ROW)]
        return TemplateRun(name, TEMPLATES[name].cypher, sent, rows, list(rows[0]) if rows else [], 1.0)


class FakeLLM:
    """good: repeats every fact; bad: adds a team and a number; fail: the call fails."""

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.calls = 0

    def chat(self, spec, messages, temperature=0.0, max_tokens=700):
        self.calls += 1
        if self.behaviour == "fail":
            return LLMResult(spec.id, False, error="HTTP 503: down")
        last = messages[-1]["content"]
        facts = []
        for line in last.splitlines():
            line = line.strip()
            if line.startswith("{"):
                facts += [f"{k} {v}" for k, v in json.loads(line).items()]
        text = "From the results: " + "; ".join(facts) + ". Grand Prix data only."
        if "laps did" in last or "spectators" in last:
            text = "The knowledge graph results don't include that. " + text
        if self.behaviour == "bad":
            text += " Ferrari also scored 999 points."
        return LLMResult(spec.id, True, text=text, latency_ms=12.0, input_tokens=len(last) // 4, output_tokens=len(text) // 4)
