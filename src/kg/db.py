"""
Neo4j client for the retrieval layer.

  client = KGClient.from_config("config.txt")
  run = client.run("driver_season_stats", {"driverId": 1, "yearFrom": 2020, "yearTo": 2020})
  run.rows        -> list of dicts (dates as ISO strings)
  run.cypher      -> the exact template text that was executed (for the retrieval trace)
  run.params      -> the parameters that were sent
  run.latency_ms

  graph = client.run_subgraph("race_result", run.params)
  graph.nodes / graph.edges / graph.statements  -> for the UI's drawing, node table, edge table
"""
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from neo4j import GraphDatabase
from neo4j.graph import Node, Path as GraphPath, Relationship
from neo4j.time import Date, DateTime

from .templates import TEMPLATES

MAX_LIMIT = 25          # hard cap for any $limit / $maxPosition coming from the user


def read_config(path):
    """KEY=VALUE lines, read by key (same rule as Milestone 2). Extra keys (API keys) are kept."""
    config = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if key not in config:
            raise ValueError(f"config.txt is missing the {key} entry")
    return config


class TemplateError(ValueError):
    """Raised before anything is sent to Neo4j when parameters are wrong."""


@dataclass
class TemplateRun:
    template: str
    cypher: str
    params: dict
    rows: list
    columns: list
    latency_ms: float
    description: str = ""
    graph: bool = False

    @property
    def empty(self):
        return len(self.rows) == 0


@dataclass
class Subgraph:
    nodes: list = field(default_factory=list)       # {id, label, name, properties}
    edges: list = field(default_factory=list)       # {id, type, source, target, source_name, target_name}
    statements: list = field(default_factory=list)  # "(Result 12345)-[:BY_DRIVER]->(Driver Lewis Hamilton)"


def _plain(value):
    """Neo4j values -> JSON-friendly Python values."""
    if isinstance(value, (Date, DateTime)):
        return value.iso_format()
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def prepare_params(template_name, params):
    """Validate and complete the parameters of one template.

    * every parameter the template declares is sent (missing optional ones as None),
    * template defaults are applied,
    * required parameters must be present,
    * ids / years / limits are cast to int (the graph stores them as integers),
    * $beforeDate is converted to a date, so Neo4j compares it with Race.date,
    * unknown parameters are rejected.
    User text is never inserted into the query string: it only travels as a parameter.
    """
    if template_name not in TEMPLATES:
        raise TemplateError(f"Unknown template: {template_name}")
    t = TEMPLATES[template_name]
    params = {k: v for k, v in (params or {}).items() if v is not None}

    unknown = set(params) - set(t.params)
    if unknown:
        raise TemplateError(f"{template_name} does not take {sorted(unknown)}")

    out = {p: params.get(p, t.defaults.get(p)) for p in t.params}

    for p, v in out.items():
        if v is None:
            continue
        if p == "beforeDate":
            out[p] = v if isinstance(v, date) else date.fromisoformat(str(v)[:10])
        elif p == "raceName":
            out[p] = str(v).strip()
        else:                                   # every other parameter is an integer
            try:
                out[p] = int(v)
            except (TypeError, ValueError):
                raise TemplateError(f"{p} must be a whole number, got {v!r}")
            if p in ("limit", "maxPosition"):
                out[p] = max(1, min(out[p], MAX_LIMIT))

    missing = [p for p in t.required if out.get(p) is None]
    if missing:
        raise TemplateError(f"{template_name} needs {missing}")
    return out


class KGClient:
    def __init__(self, uri, user, password, database=None):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database or None          # only if config.txt provides one

    @classmethod
    def from_config(cls, path="config.txt"):
        cfg = read_config(Path(path))
        return cls(cfg["URI"], cfg["USERNAME"], cfg["PASSWORD"], cfg.get("DATABASE"))

    def close(self):
        self.driver.close()

    def _session(self):
        return self.driver.session(database=self.database) if self.database else self.driver.session()

    def run(self, template_name, params=None) -> TemplateRun:
        t = TEMPLATES[template_name]
        sent = prepare_params(template_name, params)
        start = time.perf_counter()
        with self._session() as s:
            result = s.run(t.cypher, sent)
            records = list(result)
            columns = list(result.keys())
        latency = (time.perf_counter() - start) * 1000
        rows = [{k: _plain(rec[k]) for k in columns} for rec in records]
        shown = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in sent.items()}
        return TemplateRun(template_name, t.cypher.strip(), shown, rows, columns,
                           round(latency, 1), t.description, t.graph)

    def run_subgraph(self, template_name, params) -> Subgraph:
        """Nodes and relationships behind a graph-shaped answer (empty for value answers)."""
        t = TEMPLATES[template_name]
        if not t.subgraph:
            return Subgraph()
        sent = prepare_params(template_name, params)
        nodes, rels = {}, {}
        with self._session() as s:
            for rec in s.run(t.subgraph, sent):
                for value in rec.values():
                    _collect(value, nodes, rels)
        return _to_subgraph(nodes, rels)


# --------------------------------------------------------------------------- subgraph helpers
def _collect(value, nodes, rels):
    if isinstance(value, Node):
        nodes[value.element_id] = value
    elif isinstance(value, Relationship):
        rels[value.element_id] = value
        nodes[value.start_node.element_id] = value.start_node
        nodes[value.end_node.element_id] = value.end_node
    elif isinstance(value, GraphPath):
        for n in value.nodes:
            nodes[n.element_id] = n
        for r in value.relationships:
            _collect(r, nodes, rels)
    elif isinstance(value, list):
        for v in value:
            _collect(v, nodes, rels)


def node_caption(n):
    """Short human-readable name of a node, per label of the Milestone 2 schema."""
    p = dict(n)
    label = next(iter(n.labels), "Node")
    if label == "Driver":
        return f"{p.get('forename', '')} {p.get('surname', '')}".strip()
    if label == "Constructor":
        return p.get("constructor_name", str(p.get("constructorId")))
    if label == "Circuit":
        return p.get("circuit_name", str(p.get("circuitId")))
    if label == "Race":
        return f"{p.get('year', '')} {p.get('name', '')}".strip()
    if label == "Season":
        return str(p.get("year"))
    if label == "Status":
        return p.get("status", "")
    if label == "Result":
        return f"#{p.get('resultId')} (P{p.get('positionOrder')})"
    if label == "Qualifying":
        return f"#{p.get('qualifyId')} (Q-pos {p.get('position')})"
    if label == "PitStop":
        return f"#{p.get('eventId')} ({p.get('duration')} s)"
    return label


def _to_subgraph(nodes, rels):
    g = Subgraph()
    for eid, n in nodes.items():
        g.nodes.append({"id": eid, "label": next(iter(n.labels), "Node"),
                        "name": node_caption(n), "properties": _plain(dict(n))})
    for eid, r in rels.items():
        s, e = r.start_node, r.end_node
        s_label, e_label = next(iter(s.labels), "Node"), next(iter(e.labels), "Node")
        g.edges.append({"id": eid, "type": r.type,
                        "source": s.element_id, "target": e.element_id,
                        "source_name": node_caption(s), "target_name": node_caption(e)})
        g.statements.append(f"({s_label} {node_caption(s)})-[:{r.type}]->({e_label} {node_caption(e)})")
    return g
