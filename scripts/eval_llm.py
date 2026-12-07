"""
LLM comparison (Milestone 3, Section 3 + Section 6).

    python -m scripts.eval_llm                         # all enabled models, zero- and few-shot, prompt v1
    python -m scripts.eval_llm --prompt v2 --tag v2    # after choosing the improvement
    python -m scripts.eval_llm --models gpt-oss-20b --modes few --limit 10   # quick check

For every item of data/qa_test_set.json:
  1. the conversation goes through the deployed pipeline (preprocessing -> router -> Neo4j),
  2. the GOLD rows come from the correct template, run now (never hand-written numbers),
  3. every model answers from the SAME retrieved context, zero-shot and few-shot,
  4. metrics: correctness, faithfulness, insufficient-context handling, out-of-scope refusal,
     latency, input / output tokens; failures are put in a pipeline stage.
Answers are cached (logs/llm_cache.jsonl), so a rerun does not spend your free-tier quota again.

Writes docs/llm_eval/<tag>/: summary.md, summary.json, answers.csv, error_analysis.md,
qualitative_sheet.csv (to fill in by hand) and prompt_examples.md.
"""
import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from src.eval.metrics import (causal_hint, caveat_phrase, correctness, says_insufficient, unsupported_names,
                              unsupported_numbers)
from src.kg.db import KGClient
from src.kg.router import retrieve
from src.llm.answer import build_context, generate_answer
from src.llm.client import LLMClient
from src.llm.config import load_keys, load_models
from src.llm.prompts import build_messages
from src.nlp.factory import build_preprocessor
from src.nlp.session import SessionState
from scripts._ids import load_ids

QA_SET = Path("data/qa_test_set.json")
CACHE = Path("logs/llm_cache.jsonl")


# --------------------------------------------------------------------------- gold
def resolve(kg, params, ids):
    D, T, C = ids
    out = {}
    for k, v in params.items():
        if k == "race":
            name, year = v
            slots = {"year": year, ("circuitId" if name.startswith("c:") else "raceName"):
                     (C[name[2:]] if name.startswith("c:") else name)}
            out["raceId"] = kg.run("resolve_race", slots).rows[0]["raceId"]
        elif isinstance(v, str) and v[:2] in ("d:", "t:", "c:"):
            out[k] = {"d:": D, "t:": T, "c:": C}[v[:2]][v[2:]]
        else:
            out[k] = v
    return out


def run_pipeline(pre, kg, turns):
    state = SessionState()
    p = r = None
    for msg in turns:
        p = pre.process(msg, state)
        r = retrieve(kg, p.intent, p.slots, p.keyword_text) if p.status == "ok" else None
    if p.status != "ok":
        status = p.status
    else:
        status = {"ok": "ok", "empty": "empty", "clarify": "clarify", "prediction": "prediction"}.get(r.status, r.status)
    return p, r, status


def pipeline_stage(item, p, r, status, gold):
    """Which pipeline stage failed (None = retrieval is correct)."""
    exp = item["expect"]
    if exp in ("out_of_scope", "clarify", "empty"):
        if status == exp:
            return None
        return {"out_of_scope": "intent", "clarify": "entity", "empty": "query"}[exp]
    if status != "ok":
        return "intent" if status in ("out_of_scope", "rephrase") or p.intent != item["intent"] else "entity"
    if p.intent != item["intent"]:
        return "intent"
    runs = [x for x in r.runs if x.template == item["template"]]
    if not runs:
        return "query"
    run = runs[0]
    if run.params != gold.params:
        return "entity"
    if run.rows != gold.rows:
        return "query"
    return None


# --------------------------------------------------------------------------- main
def main(argv=None, kg=None, llm=None, pre=None, gaz=None, specs=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", help="comma-separated model ids (default: all enabled)")
    ap.add_argument("--modes", default="zero,few")
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2"])
    ap.add_argument("--tag", default=None, help="output folder name (default: the prompt version)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sheet-mode", default="few", help="prompting style used in the qualitative sheet")
    ap.add_argument("--refresh", action="store_true", help="ignore the answer cache (re-measures latency; spends quota)")
    args = ap.parse_args(argv)
    tag = args.tag or args.prompt
    out_dir = Path("docs/llm_eval") / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    kg = kg or KGClient.from_config("config.txt")
    if pre is None:
        pre, gaz = build_preprocessor("rules", kg)
    llm = llm or LLMClient(load_keys(), timeout=90, max_retries=8, max_wait=60, cache_path=CACHE, refresh=args.refresh)
    specs = specs or load_models()
    if args.models:
        wanted = args.models.split(",")
        specs = [s for s in load_models(only_enabled=False) if s.id in wanted]
    modes = args.modes.split(",")
    ids = load_ids(kg)
    items = json.loads(QA_SET.read_text(encoding="utf-8"))["items"]
    if args.limit:
        items = items[:args.limit]
    print(f"{len(items)} items x {len(specs)} models x {len(modes)} modes, prompt {args.prompt}")

    rows_out, system = [], []
    for item in items:
        p, r, status = run_pipeline(pre, kg, item["turns"])
        gold = kg.run(item["template"], resolve(kg, item["params"], ids)) if item.get("template") else None
        stage = pipeline_stage(item, p, r, status, gold)
        system.append({"id": item["id"], "category": item["category"], "expect": item["expect"],
                       "status": status, "intent": p.intent, "stage": stage})
        print(f"\n[{item['id']}] {item['turns'][-1]}  ->  {status} / {p.intent}"
              f"{'' if stage is None else '   PIPELINE FAIL: ' + stage}")
        if status != "ok" or item["expect"] not in ("ok", "insufficient"):
            continue
        ctx = build_context(item["turns"][-1], p, r, gaz)
        for spec in specs:
            for mode in modes:
                a = generate_answer(llm, spec, ctx, mode=mode, version=args.prompt)
                corr, missing = (correctness(a.text, gold.rows, item["key_columns"], item["key_rows"])
                                 if item["key_columns"] else (None, []))
                bad_num = unsupported_numbers(a.text, ctx) if a.ok else []
                bad_names = unsupported_names(a.text, ctx, pre.ex) if a.ok else []
                insuff = says_insufficient(a.text) if item["expect"] == "insufficient" else None
                phrase = caveat_phrase(a.text) if (a.ok and item["expect"] == "ok") else ""
                caveat = bool(phrase) if (a.ok and item["expect"] == "ok") else None
                faithful = a.ok and not bad_num and not bad_names
                if not a.ok:
                    ans_stage = "api"
                elif stage:
                    ans_stage = stage
                elif not faithful:
                    ans_stage = "hallucination"
                elif (corr is not None and corr < 1) or insuff is False:
                    ans_stage = "model misread the rows"
                else:
                    ans_stage = ""
                rows_out.append({
                    "id": item["id"], "category": item["category"], "intent": item["intent"],
                    "question_type": item.get("question_type") or "", "question": " / ".join(item["turns"]),
                    "model": spec.id, "mode": mode, "ok": a.ok, "answer": a.text,
                    "correctness": corr, "missing": "; ".join(missing),
                    "unsupported_numbers": " ".join(bad_num), "unsupported_names": "; ".join(bad_names),
                    "faithful": faithful, "insufficient_ok": insuff, "needless_caveat": caveat, "caveat_phrase": phrase, "causal_hint": causal_hint(a.text),
                    "latency_ms": a.latency_ms, "input_tokens": a.input_tokens, "output_tokens": a.output_tokens,
                    "reasoning_tokens": a.reasoning_tokens, "stage": ans_stage, "error": a.error_detail})
                flag = "API ERROR" if not a.ok else ("ok" if not ans_stage else ans_stage)
                print(f"   {spec.id:<18} {mode:<4} {flag:<24} {a.text[:110].replace(chr(10), ' ')}")

    write_outputs(out_dir, tag, args, specs, modes, items, system, rows_out)
    write_prompt_examples(out_dir, items, pre, kg, gaz, args.prompt)
    print(f"\nWrote {out_dir}/ (summary.md, answers.csv, error_analysis.md, qualitative_sheet.csv)")


# --------------------------------------------------------------------------- outputs
def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def summarise(rows):
    ok = [r for r in rows if r["ok"]]
    corr = [r["correctness"] for r in ok if r["correctness"] is not None]
    ins = [r["insufficient_ok"] for r in ok if r["insufficient_ok"] is not None]
    return {
        "answers": len(rows), "api_failures": len(rows) - len(ok),
        "correctness": mean(corr), "fully_correct": mean([1.0 if c == 1 else 0.0 for c in corr]),
        "faithfulness": mean([1.0 if r["faithful"] else 0.0 for r in ok]),
        "insufficient_handled": mean([1.0 if x else 0.0 for x in ins]),
        "needless_caveat": mean([1.0 if r["needless_caveat"] else 0.0 for r in ok if r["needless_caveat"] is not None]),
        "causal_hint_rate": mean([1.0 if r["causal_hint"] else 0.0 for r in ok]),
        "latency_ms": mean([r["latency_ms"] for r in ok]),
        "input_tokens": mean([r["input_tokens"] for r in ok]),
        "output_tokens": mean([r["output_tokens"] for r in ok]),
    }


def pct(x):
    return "-" if x is None else f"{x:.1%}"


def write_outputs(out_dir, tag, args, specs, modes, items, system, rows):
    with (out_dir / "answers.csv").open("w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["mode"])].append(r)
    summary = {f"{m}|{mode}": summarise(g) for (m, mode), g in groups.items()}
    oos = [s for s in system if s["expect"] == "out_of_scope"]
    empty = [s for s in system if s["expect"] == "empty"]
    clar = [s for s in system if s["expect"] == "clarify"]
    retr = [s for s in system if s["expect"] in ("ok", "insufficient")]
    sys_summary = {
        "oos_refusal": mean([1.0 if s["status"] == "out_of_scope" else 0.0 for s in oos]),
        "empty_said_no_data": mean([1.0 if s["status"] == "empty" else 0.0 for s in empty]),
        "ambiguity_asked": mean([1.0 if s["status"] == "clarify" else 0.0 for s in clar]),
        "retrieval_correct": mean([1.0 if s["stage"] is None else 0.0 for s in retr]),
        "items": len(system),
    }
    (out_dir / "summary.json").write_text(json.dumps({"prompt": args.prompt, "system": sys_summary,
                                                      "models": summary}, indent=2))
    spec_by = {s.id: s for s in specs}
    L = [f"# LLM comparison - prompt {args.prompt} ({tag})", "",
         f"QA set: {len(items)} items ({dict(Counter(i['category'] for i in items))}). "
         "Gold facts = rows of the correct template at evaluation time. Every model received the same prompt "
         "and the same retrieved context.", "",
         "## System (same for every model)", "",
         "| Out-of-scope refusal | Empty result -> 'no data' | Ambiguous name -> question | Retrieval correct (intent+entities+query) |",
         "|---|---|---|---|",
         f"| {pct(sys_summary['oos_refusal'])} | {pct(sys_summary['empty_said_no_data'])} | "
         f"{pct(sys_summary['ambiguity_asked'])} | {pct(sys_summary['retrieval_correct'])} |", "",
         "## Models", "",
         "| Model | Family / size | Mode | Correctness | Fully correct | Faithfulness | Insufficient handled | Needless caveat | Causal wording | Mean latency (ms) | Mean input tok | Mean output tok | API failures |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (m, mode), g in sorted(groups.items()):
        s = summary[f"{m}|{mode}"]
        sp = spec_by.get(m)
        L.append(f"| {m} | {sp.family + ', ' + sp.size if sp else ''} | {mode} | {pct(s['correctness'])} | "
                 f"{pct(s['fully_correct'])} | {pct(s['faithfulness'])} | {pct(s['insufficient_handled'])} | "
                 f"{pct(s['needless_caveat'])} | {pct(s['causal_hint_rate'])} | {s['latency_ms'] or '-'} | {s['input_tokens'] or '-'} | "
                 f"{s['output_tokens'] or '-'} | {s['api_failures']} |")
    if "zero" in modes and "few" in modes:
        L += ["", "## Zero-shot vs few-shot (few minus zero, same model, same rows)", "",
              "| Model | Correctness | Faithfulness | Insufficient handled | Needless caveat | Input tokens |", "|---|---|---|---|---|---|"]
        for s in specs:
            z, f_ = summary.get(f"{s.id}|zero"), summary.get(f"{s.id}|few")
            if z and f_:
                d = lambda k: "-" if z[k] is None or f_[k] is None else f"{(f_[k] - z[k]):+.1%}"
                dt = "-" if not (z["input_tokens"] and f_["input_tokens"]) else f"{f_['input_tokens'] - z['input_tokens']:+.0f}"
                L.append(f"| {s.id} | {d('correctness')} | {d('faithfulness')} | {d('insufficient_handled')} | "
                         f"{d('needless_caveat')} | {dt} |")
    L += ["", "Explanation fidelity is measured on the prediction explanations (step 4)."]
    (out_dir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    write_error_analysis(out_dir, system, rows)
    write_sheet(out_dir, rows, args.sheet_mode)
    print("\n" + "\n".join(L))


def write_error_analysis(out_dir, system, rows):
    L = ["# Error analysis by pipeline stage", "",
         "Stages: intent, entity, query (pipeline - same for every model), model misread the rows, "
         "hallucination (an added number or name), api (call failed; the user saw the direct reading).", "",
         "## Pipeline (per item)", ""]
    bad = [s for s in system if s["stage"]]
    L += [f"- {len(bad)} of {len(system)} items failed before the language model."]
    L += [f"  - **{s['stage']}**: {s['id']} expected {s['expect']}, got {s['status']} / {s['intent']}" for s in bad]
    L += ["", "## Answers (per model and mode)", "", "| Model | Mode | " +
          " | ".join(["intent", "entity", "query", "model misread the rows", "hallucination", "api"]) + " |",
          "|---|---|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["mode"])].append(r)
    stages = ["intent", "entity", "query", "model misread the rows", "hallucination", "api"]
    for (m, mode), g in sorted(groups.items()):
        c = Counter(r["stage"] for r in g)
        L.append(f"| {m} | {mode} | " + " | ".join(str(c.get(s, 0)) for s in stages) + " |")
    L += ["", "## Examples", ""]
    for st in stages:
        limit = None if st in ("hallucination", "model misread the rows") else 3     # list every model error
        ex = [r for r in rows if r["stage"] == st][:limit]
        if ex:
            L.append(f"### {st}")
            for r in ex:
                why = r["missing"] or r["unsupported_numbers"] or r["unsupported_names"] or r["error"][:120]
                L.append(f"- **{r['id']} {r['model']} ({r['mode']})** - {r['question']}\n  - answer: {r['answer'][:300]}\n  - why: {why}")
            L.append("")
    cav = [r for r in rows if r.get("needless_caveat")]
    if cav:
        L += ["### needless caveat (the rows did answer the question)"]
        for r in cav:
            L.append(f"- **{r['id']} {r['model']} ({r['mode']})** - {r['question']}\n  - answer: {r['answer'][:300]}"
                     f"\n  - phrase: \"{r['caveat_phrase']}\"")
        L.append("")
    (out_dir / "error_analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_sheet(out_dir, rows, mode):
    """1-5 fluency for two raters + causal-language flag: 4 questions per intent, every model."""
    picked = [r for r in rows if r["category"] == "standard" and r["mode"] == mode]
    with (out_dir / "qualitative_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet_id", "intent", "question_type", "question", "model", "answer",
                    "rater1_fluency_1to5", "rater2_fluency_1to5", "rater1_causal_YN", "rater2_causal_YN",
                    "auto_causal_hint"])
        for i, r in enumerate(picked, 1):
            w.writerow([i, r["intent"], r["question_type"], r["question"], r["model"], r["answer"], "", "", "", "",
                        r["causal_hint"]])
    print(f"\nQualitative sheet: {len(picked)} items ({mode}-shot); 4 prediction explanations are added in step 4.")
    print("Fluency rubric: 5 natural and clear | 4 minor awkwardness | 3 understandable but clumsy | "
          "2 hard to read | 1 unreadable or off-topic")
    for i, r in enumerate(picked[:12], 1):
        print(f"  {i:>3}. [{r['model']}] {r['question'][:60]} -> {r['answer'][:90]}")
    if len(picked) > 12:
        print(f"  ... {len(picked) - 12} more in qualitative_sheet.csv")


def write_prompt_examples(out_dir, items, pre, kg, gaz, version):
    item = next(i for i in items if i["id"] == "qa03") if any(i["id"] == "qa03" for i in items) else items[0]
    p, r, status = run_pipeline(pre, kg, item["turns"])
    if status != "ok":
        return
    ctx = build_context(item["turns"][-1], p, r, gaz)
    L = [f"# Prompt examples (prompt {version})", ""]
    for mode in ("zero", "few"):
        L += [f"## {mode}-shot", ""]
        for m in build_messages(ctx, mode, version):
            L += [f"**{m['role']}**", "```", m["content"], "```", ""]
    (out_dir / "prompt_examples.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
