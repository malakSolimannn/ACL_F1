"""
Integration layer of the Streamlit app (Milestone 3, Section 5): one object that runs a chat turn or a
prediction end to end and returns everything the interface shows. No Streamlit code here, so it is tested
like the rest of the pipeline (tests/test_app.py).

Chat turn:   preprocessing (intent, entities, cache, clarification) -> retrieval (Cypher templates)
             -> two language models (same prompt, same results) -> trace + log
Prediction:  pre-filled or manual inputs -> validation -> saved Milestone 1 model + live SHAP/LIME
             -> pre-race graph facts -> two language-model explanations -> log
"""
from dataclasses import dataclass, field

from ..kg.router import retrieve
from ..llm.answer import API_ERROR, build_context, generate_answer
from ..llm.turnlog import TurnLogger
from ..nlp.session import SessionState, readable_slots
from ..predict.explain import explain

DEPLOYED_PROMPT = "v2"      # chosen in step 3: insufficient-data handling 100% for every model
DEPLOYED_MODE = "few"       # without examples qwen over-applies the v2 coverage rule (26.8% needless caveats)

# statuses that get no retrieval trace (Section 5: out-of-domain refusal with no trace)
NO_TRACE = {"out_of_scope", "rephrase"}

LABEL_COLORS = {"Driver": "#e8f1fb", "Constructor": "#fdecea", "Race": "#eef7ee", "Circuit": "#fff6e0",
                "Season": "#f3eefa", "Result": "#f2f2f2", "Qualifying": "#f2f2f2", "PitStop": "#f2f2f2",
                "Status": "#f9f9f9"}


@dataclass
class ChatTurn:
    message: str
    status: str                       # ok | clarify | empty | out_of_scope | rephrase | prediction
    reply: str = ""                   # the system's own text (clarifying question, refusal, no data)
    intent: str = None
    intent_source: str = ""
    followup: bool = False
    entities: list = field(default_factory=list)
    slots: dict = field(default_factory=dict)
    cache_before: dict = field(default_factory=dict)
    cache_after: dict = field(default_factory=dict)
    runs: list = field(default_factory=list)          # TemplateRun
    subgraphs: dict = field(default_factory=dict)     # run index -> Subgraph (graph-shaped answers only)
    notes: list = field(default_factory=list)
    answers: list = field(default_factory=list)       # Answer, one per chosen model
    prediction: dict = None                           # {"fields", "info"} when the chat opens the prediction view

    @property
    def show_trace(self):
        return self.status not in NO_TRACE


def readable_cache(snapshot, gaz):
    out = {"intent": snapshot.get("intent")} if snapshot.get("intent") else {}
    out.update(readable_slots(snapshot.get("slots") or {}, gaz))
    return out


def subgraph_dot(g, max_nodes=60):
    """Graphviz DOT for st.graphviz_chart: one box per node (label + name), one arrow per relationship."""
    keep = {n["id"] for n in g.nodes[:max_nodes]}
    ids = {nid: f"n{i}" for i, nid in enumerate(keep)}
    esc = lambda s: str(s).replace('"', "'")
    lines = ['digraph G {', 'rankdir=LR; bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
             'edge [fontname="Helvetica", fontsize=9, color="#888888"];']
    for n in g.nodes:
        if n["id"] in keep:
            lines.append(f'{ids[n["id"]]} [label="{esc(n["label"])}\\n{esc(n["name"])}", '
                         f'fillcolor="{LABEL_COLORS.get(n["label"], "#ffffff")}"];')
    for e in g.edges:
        if e["source"] in keep and e["target"] in keep:
            lines.append(f'{ids[e["source"]]} -> {ids[e["target"]]} [label="{esc(e["type"])}"];')
    lines.append("}")
    return "\n".join(lines)


class Assistant:
    def __init__(self, kg, pre, gaz, llm, specs, svc=None, logger=None):
        self.kg, self.pre, self.gaz, self.llm = kg, pre, gaz, llm
        self.specs = {s.id: s for s in specs}
        self.svc = svc
        self.logger = logger or TurnLogger()

    # ------------------------------------------------------------------ chat
    def chat(self, message, state: SessionState, model_ids, mode=DEPLOYED_MODE):
        p = self.pre.process(message, state)
        ex = p.extraction
        turn = ChatTurn(message, p.status, reply=p.message, intent=p.intent, intent_source=p.intent_source,
                        followup=p.followup, entities=list(ex.mentions) if ex is not None else [],
                        slots=readable_slots(p.slots, self.gaz), notes=list(p.notes),
                        cache_before=readable_cache(p.cache_before, self.gaz),
                        cache_after=readable_cache(p.cache_after, self.gaz))
        if p.status != "ok":
            self.logger.log(message, p, None, (), self.gaz)
            return turn
        r = retrieve(self.kg, p.intent, p.slots, p.keyword_text)
        turn.status, turn.runs, turn.notes = r.status, list(r.runs), turn.notes + list(r.notes)
        if r.message:
            turn.reply = r.message
        for i, run in enumerate(turn.runs):
            if run.graph and run.rows and hasattr(self.kg, "run_subgraph"):
                try:
                    turn.subgraphs[i] = self.kg.run_subgraph(run.template, run.params)
                except Exception as e:                                     # the trace still shows the rows
                    turn.notes.append(f"Subgraph for {run.template} could not be drawn: {e}")
        if r.status == "prediction":
            if self.svc is None:
                turn.reply = "The prediction view is not available: artifacts/m1 was not found."
            else:
                fields, info = self.svc.prefill_from_chat(p, r)
                turn.prediction = {"fields": fields, "info": info}
                turn.reply = (f"Opening the prediction view for {info.get('who') or 'this driver'}"
                              f"{' at the ' + info['race_label'] if info.get('race_label') else ''}. "
                              "Values you gave are in black, the rest are pre-filled in gray - edit them, "
                              "then press Predict.")
            self.logger.log(message, p, r, (), self.gaz, extra={"opened_prediction_view": turn.prediction is not None})
            return turn
        if r.status == "ok":
            ctx = build_context(message, p, r, self.gaz)
            turn.answers = [generate_answer(self.llm, self.specs[m], ctx, mode=mode, version=DEPLOYED_PROMPT)
                            for m in model_ids if m in self.specs]
        self.logger.log(message, p, r, turn.answers, self.gaz)
        return turn

    # ------------------------------------------------------------------ prediction
    def form_spec(self):
        return self.svc.form_spec()

    def predict(self, fields, info, model_ids, mode=DEPLOYED_MODE):
        """fields: {key: {"value", "source"}} -> (PredictionOutcome, [Answer]). Refused inputs: no probability."""
        out = self.svc.run(fields, info)
        answers = []
        if not out.errors:
            answers = [explain(self.llm, self.specs[m], out.context, mode=mode) for m in model_ids if m in self.specs]
        self.logger.log_prediction(fields, info, out, answers)
        return out, answers


__all__ = ["API_ERROR", "Assistant", "ChatTurn", "DEPLOYED_MODE", "DEPLOYED_PROMPT", "subgraph_dot"]


def build_assistant(config="config.txt"):
    """The real system: Neo4j, the deployed classifier, the compared models, the prediction module.
    Returns (assistant, warnings)."""
    from ..kg.db import KGClient
    from ..llm.client import LLMClient
    from ..llm.config import load_keys, load_models
    from ..nlp.factory import DEPLOYED_CLASSIFIER, build_preprocessor
    warnings = []
    kg = KGClient.from_config(config)
    pre, gaz = build_preprocessor(DEPLOYED_CLASSIFIER, kg)
    keys = load_keys(config)
    if not keys:
        warnings.append("No API key found in config.txt: answers show the direct reading of the results.")
    llm = LLMClient(keys, timeout=60, max_retries=2, max_wait=20)
    try:
        from ..predict.service import PredictionService
        svc = PredictionService(kg, gaz)
    except FileNotFoundError as e:
        svc = None
        warnings.append(f"Prediction view disabled: {e}")
    return Assistant(kg, pre, gaz, llm, load_models(), svc), warnings
