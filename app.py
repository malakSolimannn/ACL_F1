"""
F1 Graph-RAG assistant - Streamlit app (Milestone 3, Section 5).

    streamlit run app.py

Chat view:        question -> intent + entities (+ cache) -> Cypher template -> two language models side by side,
                  with the retrieval trace (intent, entities, cache, subgraph or value, Cypher, parameters, raw rows).
Prediction view:  pre-filled from the chat (gray = not given by you) or manual input -> saved Milestone 1 model,
                  probability, class, actual finish, SHAP/LIME plot beside the language-model explanation.
All logic is in src/app/core.py; this file only draws it. Theme: .streamlit/config.toml.
"""
import html
import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.app import core
from src.llm.config import default_pair
from src.nlp.session import SessionState
from src.predict.model import Predictor

# Colours with a meaning (F1 timing screens): purple = accent / podium, green = pushed up, amber = pushed down.
PURPLE, GREEN, AMBER = "#7A3FE0", "#13985A", "#C98400"
INK, MUTED, LINE, ASPHALT, BG = "#1F2630", "#6B7482", "#DCE1E8", "#232A35", "#F6F7F9"

st.set_page_config(page_title="Pit Wall - F1 assistant", page_icon="🏁", layout="wide")
st.markdown(f"""<style>
.block-container {{max-width: 1180px; padding-top: 2.4rem;}}
h1 {{letter-spacing: -0.01em;}}
.lede {{color: #4A5361; font-size: 1.05rem; margin: -0.6rem 0 1.2rem; max-width: 70ch;}}

/* sidebar brand */
.checker {{width: 104px; height: 10px; margin-bottom: .7rem;
  background: repeating-conic-gradient(#E9ECF1 0 25%, transparent 0 50%) 0 0 / 10px 10px;}}
.brand-name {{font-size: 1.75rem; font-weight: 700; line-height: 1.05; color: #fff;}}
.brand-sub {{color: #AEB6C2; font-size: .9rem; margin-top: .2rem;}}
.side-h {{font-weight: 600; color: #fff; margin: 1.1rem 0 .35rem; font-size: 1rem;}}
.side-note {{color: #AEB6C2; font-size: .82rem; line-height: 1.45;}}

/* chips: cache, entities, intent */
.chips {{display: flex; flex-wrap: wrap; gap: .35rem; margin: .2rem 0 .5rem;}}
.chip {{display: inline-flex; gap: .4rem; align-items: baseline; padding: .14rem .6rem; border-radius: 999px;
  border: 1px solid {LINE}; background: #fff; font-size: .88rem; color: {INK};}}
.chip b {{font-weight: 600; color: {MUTED};}}
.chip.intent {{border-color: {PURPLE}; color: {PURPLE}; font-weight: 600;}}
.chip.reused {{border-color: {PURPLE}; background: #F3EEFD;}}
[data-testid="stSidebar"] .chip {{background: #2E3643; border-color: #3A4352; color: #E9ECF1;}}
[data-testid="stSidebar"] .chip b {{color: #AEB6C2;}}
[data-testid="stSidebar"] .chip.intent {{border-color: #A57BF3; color: #CDB5FA;}}
.row-label {{color: {MUTED}; font-size: .85rem; margin: .4rem 0 0;}}

/* model answers */
.model-head {{display: flex; align-items: center; gap: .55rem; margin-bottom: .15rem;}}
.model-letter {{width: 1.55rem; height: 1.55rem; display: grid; place-items: center; border-radius: .3rem;
  background: {ASPHALT}; color: #fff; font-weight: 700; font-size: .85rem;}}
.model-id {{font-weight: 600; font-size: 1rem;}}
.meta {{color: {MUTED}; font-size: .82rem; margin: .1rem 0 0;}}
.api-error {{display: inline-block; color: #A61B1B; background: #FDECEA; border: 1px solid #F3C1BB;
  border-radius: .3rem; padding: .05rem .5rem; font-size: .85rem; font-weight: 600; margin: .2rem 0 .3rem;}}

/* example questions as pills */
.st-key-examples button {{border-radius: 999px; background: #fff; text-align: left;}}
.st-key-examples button:hover {{border-color: {PURPLE}; color: {PURPLE};}}

/* prediction form: pre-filled values look recessed until the user edits them */
[class*="st-key-black_"] [data-testid="stNumberInputContainer"] {{background-color: #fff !important;}}
[class*="st-key-gray_"] [data-testid="stNumberInputContainer"] {{background-color: #ECEFF3 !important;}}
[class*="st-key-gray_"] input {{color: #8A93A3 !important;}}
[class*="st-key-gray_"] label p {{color: #7E8796 !important;}}
.group {{font-weight: 700; font-size: 1.08rem; margin: .4rem 0 0; padding-bottom: .2rem; border-bottom: 1px solid {LINE};}}
.subject {{font-size: 1.35rem; font-weight: 700; line-height: 1.2;}}
.subject span {{display: block; font-weight: 400; color: #4A5361; font-size: 1.05rem;}}
.legend {{display: flex; gap: 1.1rem; color: #4A5361; font-size: .9rem; margin: .5rem 0 .2rem;}}
.sample {{display: inline-block; min-width: 2.2rem; padding: 0 .45rem; margin-right: .4rem; border-radius: .3rem;
  border: 1px solid {LINE}; font-size: .85rem; line-height: 1.5; text-align: left;}}
.sample.mine {{background: #fff; color: {INK};}}
.sample.filled {{background: #ECEFF3; color: #8A93A3;}}
[class*="st-key-ans_"], [class*="st-key-exp_"] {{background: #fff;}}
.q-head {{font-weight: 700; font-size: 1.1rem; margin: 1rem 0 .1rem;}}
.q-head code {{font-size: .95rem;}}

/* the result: podium line */
.result {{display: grid; grid-template-columns: minmax(170px, 220px) 1fr auto; gap: 2rem; align-items: center;
  background: #fff; border: 1px solid {LINE}; border-radius: .5rem; padding: 1.3rem 1.6rem; margin: 1.2rem 0 1rem;}}
.prob-num {{font-size: 3.4rem; font-weight: 700; line-height: .95; color: {INK};}}
.prob-cap {{color: {MUTED}; font-size: .95rem; margin-top: .3rem;}}
.track {{position: relative; height: 14px; border-radius: 999px; background: #E3E7EE; margin: 1.9rem 0 .9rem;}}
.fill {{height: 100%; border-radius: 999px; background: {PURPLE};}}
.fill.below {{background: #8C95A3;}}
.podium-line {{position: absolute; top: -9px; bottom: -9px; width: 6px; margin-left: -3px;
  background: repeating-conic-gradient({INK} 0 25%, #fff 0 50%) 0 0 / 6px 6px; border: 1px solid {INK};}}
.podium-line span {{position: absolute; bottom: 140%; left: 50%; transform: translateX(-50%); white-space: nowrap;
  font-size: .82rem; color: {MUTED};}}
.verdict {{font-size: 1.15rem; font-weight: 700;}}
.verdict.yes {{color: {PURPLE};}}
.verdict.no {{color: #4A5361;}}
.actual {{text-align: center; min-width: 7.5rem;}}
.pos {{display: inline-block; background: {ASPHALT}; color: #fff; font-weight: 700; font-size: 1.6rem;
  padding: .25rem .7rem; border-radius: .35rem; line-height: 1.1;}}
.pos.unknown {{background: #E3E7EE; color: {MUTED}; font-size: 1.1rem;}}
.actual-cap {{color: {MUTED}; font-size: .85rem; margin-top: .35rem;}}
.refused {{border-left: 4px solid #C4321F; background: #FFF6F4; padding: .9rem 1.2rem; border-radius: .3rem; margin: 1rem 0;}}
.refused b {{display: block; margin-bottom: .3rem;}}
@media (max-width: 760px) {{ .result {{grid-template-columns: 1fr;}} }}
</style>""", unsafe_allow_html=True)

EXAMPLES = ["How many wins did Hamilton have at Silverstone before 2020?",
            "Who won the 2019 German Grand Prix?",
            "Compare Hamilton and Bottas as teammates",
            "Predict Norris at the 2024 Miami Grand Prix starting from P3"]
GROUP_ORDER = ["Grid", "Qualifying", "Driver form", "Team form", "Standings"]


@st.cache_resource(show_spinner="Connecting to the knowledge graph and loading the model...")
def get_assistant():
    return core.build_assistant()


# ---------------------------------------------------------------------------------------------- helpers
def esc(x):
    return html.escape(str(x))


def md(text):
    return (text or "").replace("$", "\\$")          # Streamlit would read $...$ as LaTeX


def table(rows):
    return pd.DataFrame([{k: (json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict)) else v)
                          for k, v in r.items()} for r in rows])


def chips(d, reused=()):
    """{'intent': 'race_results', 'driver': 'Lewis Hamilton'} -> chip row (intent first, in purple)."""
    out = []
    for k, v in d.items():
        if k == "intent":
            out.append(f'<span class="chip intent">{esc(str(v).replace("_", " "))}</span>')
        else:
            cls = "chip reused" if k in reused else "chip"
            out.append(f'<span class="{cls}"><b>{esc(k)}</b>{esc(v)}</span>')
    return f'<div class="chips">{"".join(out)}</div>'


def meta(a):
    return f'<p class="meta">{a.latency_ms:,.0f} ms, {a.input_tokens:,} tokens in, {a.output_tokens:,} out</p>'


def model_card(a, letter, key):
    with st.container(border=True, key=key):
        st.markdown(f'<div class="model-head"><span class="model-letter">{letter}</span>'
                    f'<span class="model-id">{esc(a.model_id)}</span></div>', unsafe_allow_html=True)
        if a.display_error:
            st.markdown(f'<span class="api-error">{esc(a.display_error)}</span>', unsafe_allow_html=True)
        st.markdown(md(a.text))
        if a.ok:
            st.markdown(meta(a), unsafe_allow_html=True)


def style_plot(fig):
    """Match the app: green = pushed the podium chance up, amber = pushed it down; quiet axes."""
    fig.patch.set_facecolor("white")
    for ax in fig.axes:
        for bar in ax.patches:
            bar.set_color(GREEN if bar.get_width() > 0 else AMBER)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(LINE)
        ax.tick_params(colors="#4A5361", labelsize=8.5)
        ax.xaxis.label.set_color(MUTED)
        ax.title.set_color(INK)
        ax.title.set_fontweight("bold")
        ax.grid(axis="x", color="#EEF0F4", linewidth=0.8)
        ax.set_axisbelow(True)
    return fig


# ---------------------------------------------------------------------------------------------- state
try:
    A, WARNINGS = get_assistant()
except Exception as e:                                                       # e.g. Neo4j unreachable
    st.error(f"The assistant could not start: {e}. Check the Neo4j entries in config.txt and that the "
             "database is running.")
    st.stop()

ss = st.session_state
ss.setdefault("state", SessionState())
ss.setdefault("history", [])
ss.setdefault("pred", None)            # {"id", "fields", "info"} - what the form was filled with
ss.setdefault("pred_loaded", None)
ss.setdefault("pred_result", None)
ss.setdefault("pred_counter", 0)
if "goto" in ss:                       # switch view before the view control is created
    ss["view"] = ss.pop("goto")
ss.setdefault("view", "Chat")
ss.setdefault("mode", core.DEPLOYED_MODE)
MODEL_IDS = list(A.specs)
pair = [m for m in default_pair() if m in MODEL_IDS]
pair = (pair + [m for m in MODEL_IDS if m not in pair])[:2]


def open_prediction(pred):
    ss.pred_counter += 1
    ss.pred = {"id": ss.pred_counter, **pred}
    ss.pred_result = None
    ss.goto = "Prediction"


# ---------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="checker"></div><div class="brand-name">Pit Wall</div>'
                '<div class="brand-sub">Formula 1 answers from the knowledge graph, 1950 to 2024</div>',
                unsafe_allow_html=True)
    st.write("")
    st.segmented_control("View", ["Chat", "Prediction"], key="view", width="stretch",
                         label_visibility="collapsed")
    if ss.view is None:                                    # clicking the active segment clears it
        ss.goto = ss.get("last_view", "Chat")
        st.rerun()
    ss.last_view = ss.view
    st.markdown('<div class="side-h">Compare two models</div>', unsafe_allow_html=True)
    model_a = st.selectbox("Model A", MODEL_IDS, index=MODEL_IDS.index(pair[0]) if pair else 0, key="model_a")
    model_b = st.selectbox("Model B", MODEL_IDS, index=MODEL_IDS.index(pair[1]) if len(pair) > 1 else 0,
                           key="model_b")
    st.segmented_control("Prompting", ["few", "zero"], key="mode", width="stretch",
                         format_func=lambda m: {"few": "With examples", "zero": "No examples"}[m])
    mode = ss.mode or core.DEPLOYED_MODE
    st.markdown('<div class="side-h">Session memory</div>', unsafe_allow_html=True)
    cache = ss.state.readable(A.gaz)
    st.markdown(chips(cache) if cache else
                '<div class="side-note">Empty. Names, seasons and races you ask about are remembered here, '
                'so a follow-up like "And in 2020?" knows who you mean.</div>', unsafe_allow_html=True)
    if st.button("Start a new conversation", icon=":material/restart_alt:", width="stretch"):
        ss.state, ss.history = SessionState(), []
        st.rerun()
    for w in WARNINGS:
        st.warning(w)
    st.markdown('<div class="side-note" style="margin-top:1.2rem">Grand Prix results only, no sprints. '
                f'Answers use grounded prompt {core.DEPLOYED_PROMPT}. Every turn is logged to logs/turns.jsonl.</div>',
                unsafe_allow_html=True)
MODELS = [model_a, model_b]


# ---------------------------------------------------------------------------------------------- chat view
def render_trace(t, idx):
    st.markdown('<p class="row-label">Intent and entities</p>' + chips({"intent": t.intent} if t.intent else {}),
                unsafe_allow_html=True)
    if t.entities:
        st.markdown(chips({f"“{m.get('text')}”": f"{m.get('name')} ({m.get('type')})" for m in t.entities}),
                    unsafe_allow_html=True)
    else:
        st.markdown('<p class="meta">This message names no driver, team, race or circuit.</p>',
                    unsafe_allow_html=True)
    reused = {k: v for k, v in t.cache_after.items() if k != "intent" and t.cache_before.get(k) == v
              and not any(str(v).lower() == str(m.get("name", "")).lower() for m in t.entities)}
    if reused:
        st.info("Taken from the entity cache: " + ", ".join(f"{k} = {v}" for k, v in reused.items()),
                icon=":material/history:")
    st.markdown('<p class="row-label">Entity cache before this message</p>'
                + (chips(t.cache_before) if t.cache_before else '<p class="meta">Empty</p>')
                + '<p class="row-label">Entity cache after</p>'
                + (chips(t.cache_after, reused) if t.cache_after else '<p class="meta">Empty</p>'),
                unsafe_allow_html=True)
    for i, run in enumerate(t.runs):
        n = len(run.rows)
        st.markdown(f'<p class="q-head">Query {i + 1}: <code>{esc(run.template)}</code></p>'
                    f'<p class="meta">{esc(run.description or "")}<br>{n} row{"" if n == 1 else "s"} in '
                    f'{run.latency_ms} ms.</p>', unsafe_allow_html=True)
        g = t.subgraphs.get(i)
        if g is not None and g.nodes:
            tabs = st.tabs(["Subgraph", "Nodes", "Edges", "Statements", "Cypher", "Raw results"])
            tabs[0].graphviz_chart(core.subgraph_dot(g))
            tabs[1].dataframe(table([{"label": n["label"], "name": n["name"], "properties": n["properties"]}
                                     for n in g.nodes]), hide_index=True)
            tabs[2].dataframe(table([{"from": e["source_name"], "relationship": e["type"], "to": e["target_name"]}
                                     for e in g.edges]), hide_index=True)
            tabs[3].code("\n".join(g.statements) or "(none)", language="text")
            k = 4
        else:
            tabs = st.tabs(["Value", "Cypher", "Raw results"])
            if len(run.rows) == 1 and len(run.rows[0]) <= 6:
                cols = tabs[0].columns(len(run.rows[0]))
                for c, (key, val) in zip(cols, run.rows[0].items()):
                    c.metric(key.replace("_", " "), "-" if val is None else str(val))
            elif run.rows:
                tabs[0].dataframe(table(run.rows), hide_index=True)
            else:
                tabs[0].caption("No rows.")
            k = 1
        tabs[k].code(run.cypher.strip(), language="cypher")
        tabs[k].markdown("**Parameters**")
        tabs[k].json(run.params)
        tabs[k + 1].json(run.rows)
    for n in t.notes:
        st.caption(f"Note: {n}")


def render_turn(t, idx):
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(md(t.message))
    with st.chat_message("assistant", avatar=":material/sports_motorsports:"):
        if t.status == "ok" and t.answers:
            cols = st.columns(len(t.answers))
            for j, (col, a) in enumerate(zip(cols, t.answers)):
                with col:
                    model_card(a, "AB"[j] if j < 2 else str(j + 1), key=f"ans_{idx}_{j}")
        elif t.status == "empty":
            st.info(md(t.reply), icon=":material/search_off:")
        elif t.status == "prediction":
            st.success(md(t.reply), icon=":material/flag:")
            if t.prediction and st.button("Open this prediction", key=f"reopen_{idx}",
                                          icon=":material/open_in_new:"):
                open_prediction(t.prediction)
                st.rerun()
        else:                                            # clarify, out_of_scope, rephrase
            st.markdown(md(t.reply))
        if t.show_trace and t.status != "prediction":
            with st.expander("Retrieval trace", icon=":material/account_tree:"):
                render_trace(t, idx)


def chat_view():
    st.title("Ask about Formula 1")
    st.markdown('<p class="lede">Drivers, teams, races, circuits, qualifying and pit stops from every '
                'Grand Prix between 1950 and 2024. Two models answer from the same facts, so you can compare them.</p>',
                unsafe_allow_html=True)
    if not ss.history:
        with st.container(key="examples"):
            cols = st.columns(2)
            for i, ex in enumerate(EXAMPLES):
                if cols[i % 2].button(ex, key=f"ex_{i}", width="stretch"):
                    ss.queued = ex
                    st.rerun()
    for i, t in enumerate(ss.history):
        render_turn(t, i)
    msg = st.chat_input("Ask about a driver, team, race or circuit, or ask for a podium prediction")
    msg = msg or ss.pop("queued", None)
    if msg:
        with st.spinner("Checking the knowledge graph..."):
            t = A.chat(msg, ss.state, MODELS, mode)
        ss.history.append(t)
        if t.prediction:
            open_prediction(t.prediction)
        st.rerun()


# ---------------------------------------------------------------------------------------------- prediction view
def load_form(pred, spec):
    """Put the pre-filled values into the widgets (once per new pre-fill)."""
    fields = pred["fields"] if pred else {}
    for f in spec:
        v = fields.get(f["key"], {}).get("value")
        src = fields.get(f["key"], {}).get("source", "you")
        ss[f"in_{f['key']}"] = None if v is None else (int(round(v)) if f["kind"] == "int" else float(v))
        ss[f"na_{f['key']}"] = src == "not available"
    ss.pred_sources = {f["key"]: fields.get(f["key"], {}).get("source", "you") for f in spec}
    ss.pred_values = {f["key"]: ss[f"in_{f['key']}"] for f in spec}
    ss.pred_loaded = pred["id"] if pred else 0


def field_source(f):
    k = f["key"]
    if ss.get(f"na_{k}"):
        return "not available"
    src = ss.pred_sources.get(k, "you")
    return src if (src != "you" and ss.get(f"in_{k}") == ss.pred_values.get(k)) else "you"


SOURCE_TEXT = {"race data": "Pre-filled from race data.", "default": "Pre-filled with a typical value.",
               "not available": "Marked not available."}


def prediction_view():
    st.title("Podium prediction")
    if A.svc is None:
        st.error("Predictions are unavailable: the Milestone 1 model was not found in artifacts/m1.")
        return
    spec = A.form_spec()
    pred = ss.pred
    if ss.pred_loaded != (pred["id"] if pred else 0):
        load_form(pred, spec)
    info = (pred or {}).get("info", {})

    head, actions = st.columns([3, 2], vertical_alignment="bottom")
    with head:
        if info.get("who") or info.get("race_label"):
            st.markdown(f'<div class="subject">{esc(info.get("who", ""))}'
                        f'<span>{esc(info.get("race_label", ""))}</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<p class="lede" style="margin:0">Enter the pre-race values, or ask for a prediction in the '
                        'chat to fill them in. Tick <i>not available</i> for a value that did not exist before '
                        'the race, such as standings in round 1.</p>', unsafe_allow_html=True)
        st.markdown('<div class="legend"><span><span class="sample mine">3</span>Your value</span>'
                    '<span><span class="sample filled">20</span>Pre-filled, edit if you know better</span></div>',
                    unsafe_allow_html=True)
    with actions:
        c1, c2 = st.columns(2)
        if c1.button("Start a blank form", width="stretch", icon=":material/edit_note:"):
            open_prediction({"fields": {}, "info": {}})
            st.rerun()
        if c2.button("Fill typical values", width="stretch", icon=":material/auto_fix_high:",
                     help="Every field gets the value of a typical starter, 1950 to 2024 (median)."):
            open_prediction({"fields": {f["key"]: {"value": f["default"], "source": "default"} for f in spec},
                             "info": {}})
            st.rerun()
    if info.get("note"):
        st.info(info["note"], icon=":material/info:")

    with st.form("prediction_form", border=False):
        for g in GROUP_ORDER:
            fs = [f for f in spec if f["group"] == g]
            if not fs:
                continue
            st.markdown(f'<p class="group">{esc(g)}</p>', unsafe_allow_html=True)
            cols = st.columns(2, gap="large")
            for i, f in enumerate(fs):
                k, src = f["key"], field_source(f)
                with cols[i % 2].container(key=f"{'gray' if src != 'you' else 'black'}_{k}"):
                    rng = f"{f['min']:.4g} to {f['max']:.4g}" if f["max"] is not None else f"at least {f['min']:.4g}"
                    st.number_input(f"{f['label']} ({f['unit']}){' *' if f['required'] else ''}", value=None,
                                    step=1 if f["kind"] == "int" else 0.01,
                                    format="%d" if f["kind"] == "int" else "%.4f", key=f"in_{k}",
                                    help=f"{f['help']} Valid range: {rng}. Range from the data: {f['justification']}.")
                    note = f"Valid {rng}." + (" Required." if f["required"] else "") + \
                           ("" if src == "you" else " " + SOURCE_TEXT.get(src, ""))
                    if f["required"]:
                        st.caption(note)
                    else:
                        c1, c2 = st.columns([3, 2], vertical_alignment="center")
                        c1.caption(note)
                        c2.checkbox("not available", key=f"na_{k}")
        st.write("")
        submitted = st.form_submit_button("Predict", type="primary", width="stretch", icon=":material/flag:")

    if submitted:
        fields = {f["key"]: {"value": None if ss.get(f"na_{f['key']}") else ss.get(f"in_{f['key']}"),
                             "source": field_source(f)} for f in spec}
        with st.spinner("Predicting and writing the explanations..."):
            ss.pred_result = A.predict(fields, info, MODELS, mode)
        st.toast("Not predicted. Fix the inputs listed below the form." if ss.pred_result[0].errors
                 else "Prediction ready below the form.", icon=":material/flag:")
    if ss.pred_result:
        show_prediction(*ss.pred_result)


def show_prediction(out, answers):
    if out.errors:
        items = "".join(f"<li>{esc(e)}</li>" for e in out.errors)
        st.markdown(f'<div class="refused"><b>No prediction. Fix these inputs and press Predict again:</b>'
                    f'<ul style="margin:0">{items}</ul></div>', unsafe_allow_html=True)
        return
    p = out.prediction
    pct, line = 100 * p.probability, 100 * p.threshold
    yes = p.probability >= p.threshold
    if out.actual:
        pos = str(out.actual.get("Position_Text"))
        pos = f"P{pos}" if pos.isdigit() else {"R": "DNF", "D": "DSQ", "N": "NC", "W": "DNS", "F": "DNQ",
                                               "E": "EXC"}.get(pos, pos)
        actual = (f'<span class="pos">{esc(pos)}</span>'
                  f'<div class="actual-cap">Actual finish{", " + esc(out.actual.get("Status")) if out.actual.get("Status") and out.actual.get("Status") != "Finished" else ""}</div>')
    else:
        actual = '<span class="pos unknown">Unknown</span><div class="actual-cap">Actual finish</div>'
    st.markdown(f"""<div class="result">
  <div><div class="prob-num">{pct:.1f}%</div><div class="prob-cap">chance of a podium</div></div>
  <div>
    <div class="track"><div class="fill {'' if yes else 'below'}" style="width:{min(pct, 100):.1f}%"></div>
      <div class="podium-line" style="left:{line:.1f}%"><span>Podium line {line:.0f}%</span></div></div>
    <div class="verdict {'yes' if yes else 'no'}">Predicted: {'podium' if yes else 'no podium'}</div>
  </div>
  <div class="actual">{actual}</div>
</div>""", unsafe_allow_html=True)

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("What moved the estimate")
        fig = style_plot(Predictor.plot(p, vertical=True))
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Computed live for this row. Green bars pushed the podium chance up, amber bars pushed it down. "
                   "Top: SHAP (log-odds). Bottom: LIME, with the Milestone 1 setup.")
    with right:
        st.subheader("In plain words")
        for j, a in enumerate(answers):
            model_card(a, "AB"[j] if j < 2 else str(j + 1), key=f"exp_{j}")
        st.caption("The model relies on these inputs; they are not causes of the result. "
                   "The actual finish is shown for comparison and never given to the model.")
    with st.expander("What the explanation was given", icon=":material/dataset:"):
        st.dataframe(table([{"input": x["label"], "value": x["value"], "effect (points)": round(x["effect_pp"], 1),
                             "SHAP": round(x["shap"], 3), "direction": x["direction"]} for x in p.contributions]),
                     hide_index=True)
        if p.lime:
            st.markdown(f"**LIME** (local fit R² {p.lime_r2}): " + "; ".join(f"{a} {w:+.3f}" for a, w in p.lime[:6]))
        for run in out.facts:
            st.markdown(f"**Graph fact `{run.template}`**, races strictly before {run.params.get('beforeDate')}")
            st.dataframe(table(run.rows), hide_index=True)
            st.code(run.cypher.strip(), language="cypher")
        if not out.facts:
            st.caption("No race chosen, so there are no pre-race graph facts.")


# ---------------------------------------------------------------------------------------------- main
if ss.view == "Prediction":
    prediction_view()
else:
    chat_view()
