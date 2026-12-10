"""
Qualitative sheet (Section 6): two raters score 40 items per model by hand.

    fluency  1-5   5 natural and clear | 4 minor awkwardness | 3 understandable but clumsy
                   2 hard to read | 1 unreadable or off-topic
    causal   Y/N   Y = the text presents something as a cause (of a result or of the prediction)

The two sheets written by the evaluation scripts hold the scores:
    docs/llm_eval/v2/qualitative_sheet.csv                       36 answers per model
    docs/llm_eval/explanations/qualitative_sheet_explanations.csv  4 explanations per model
This module checks that every score is filled in and valid, then summarises per model:
mean fluency per rater, agreement between the raters (exact, within one point, quadratic-weighted
Cohen's kappa) and the causal flags.
"""
import csv
import statistics
from collections import defaultdict

SHEETS = ["docs/llm_eval/v2/qualitative_sheet.csv",
          "docs/llm_eval/explanations/qualitative_sheet_explanations.csv"]
RATERS = (1, 2)
RUBRIC = {5: "natural and clear", 4: "minor awkwardness", 3: "understandable but clumsy",
          2: "hard to read", 1: "unreadable or off-topic"}


def load_sheets(paths=SHEETS):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                r["_sheet"] = p
                rows.append(r)
    return rows


def validate(rows):
    """-> list of readable problems; empty = complete and valid."""
    problems = []
    for r in rows:
        where = f"{r['_sheet'].rsplit('/', 1)[-1]} row {r['sheet_id']} ({r['model']})"
        for k in RATERS:
            f = (r.get(f"rater{k}_fluency_1to5") or "").strip()
            c = (r.get(f"rater{k}_causal_YN") or "").strip().upper()
            if f not in {"1", "2", "3", "4", "5"}:
                problems.append(f"{where}: rater {k} fluency must be 1-5, found '{f}'")
            if c not in {"Y", "N"}:
                problems.append(f"{where}: rater {k} causal flag must be Y or N, found '{c}'")
    return problems


def weighted_kappa(a, b, categories=(1, 2, 3, 4, 5)):
    """Quadratic-weighted Cohen's kappa for two raters on an ordinal scale (1 = perfect, 0 = chance)."""
    n, k = len(a), len(categories)
    if n == 0:
        return None
    idx = {c: i for i, c in enumerate(categories)}
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    ra = [sum(row) for row in obs]
    cb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * ra[i] * cb[j] / n
    return None if den == 0 else round(1 - num / den, 3)


def summarize(rows):
    """Per model (and overall): n, mean fluency per rater, both, agreement, kappa, causal flags."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["model"]].append(r)
    groups["All models"] = list(rows)
    out = {}
    for model, g in groups.items():
        f1 = [int(r["rater1_fluency_1to5"]) for r in g]
        f2 = [int(r["rater2_fluency_1to5"]) for r in g]
        c1 = [r["rater1_causal_YN"].strip().upper() == "Y" for r in g]
        c2 = [r["rater2_causal_YN"].strip().upper() == "Y" for r in g]
        out[model] = {
            "n": len(g),
            "fluency_r1": round(statistics.mean(f1), 2),
            "fluency_r2": round(statistics.mean(f2), 2),
            "fluency_both": round(statistics.mean(f1 + f2), 2),
            "fluency_answers": round(statistics.mean(
                [int(r[f"rater{k}_fluency_1to5"]) for r in g if r["question_type"] != "explanation" for k in RATERS]), 2),
            "fluency_explanations": round(statistics.mean(
                [int(r[f"rater{k}_fluency_1to5"]) for r in g if r["question_type"] == "explanation" for k in RATERS]), 2),
            "exact_agreement": round(sum(x == y for x, y in zip(f1, f2)) / len(g), 3),
            "within_one": round(sum(abs(x - y) <= 1 for x, y in zip(f1, f2)) / len(g), 3),
            "kappa": weighted_kappa(f1, f2),
            "causal_r1": sum(c1), "causal_r2": sum(c2),
            "causal_agreement": round(sum(x == y for x, y in zip(c1, c2)) / len(g), 3),
        }
    return out


def disagreements(rows, min_gap=2):
    """Items where the raters' fluency differs by min_gap or more, or only one flags causal language."""
    out = []
    for r in rows:
        f1, f2 = int(r["rater1_fluency_1to5"]), int(r["rater2_fluency_1to5"])
        c1, c2 = r["rater1_causal_YN"].strip().upper(), r["rater2_causal_YN"].strip().upper()
        if abs(f1 - f2) >= min_gap or c1 != c2:
            out.append({"sheet_id": r["sheet_id"], "model": r["model"], "question": r["question"],
                        "fluency": f"{f1} / {f2}", "causal": f"{c1} / {c2}", "answer": r["answer"]})
    return out


def report(summary, rows, rater_note=""):
    pct = lambda x: f"{100 * x:.1f}%"
    models = [m for m in summary if m != "All models"] + ["All models"]
    L = ["# Qualitative sheet - results", "",
         f"{len(rows)} items ({summary['All models']['n']} in total, "
         + ", ".join(f"{summary[m]['n']} for {m}" for m in models[:-1]) + "), each scored by two raters."
         + (f" {rater_note}" if rater_note else ""), "",
         "Fluency rubric: " + " | ".join(f"{k} {v}" for k, v in RUBRIC.items()) + ".",
         "Causal flag: Y when the text presents something as a cause of a result or of the prediction.", "",
         "| Model | Items | Mean fluency, rater 1 | Mean fluency, rater 2 | Mean of both | Answers | Explanations | "
         "Exact agreement | Within one point | Weighted kappa | Causal flags, rater 1 | Causal flags, rater 2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        s = summary[m]
        L.append(f"| {m} | {s['n']} | {s['fluency_r1']:.2f} | {s['fluency_r2']:.2f} | {s['fluency_both']:.2f} | "
                 f"{s['fluency_answers']:.2f} | {s['fluency_explanations']:.2f} | {pct(s['exact_agreement'])} | "
                 f"{pct(s['within_one'])} | {s['kappa'] if s['kappa'] is not None else '-'} | "
                 f"{s['causal_r1']} | {s['causal_r2']} |")
    L += ["", "Weighted kappa = quadratic-weighted Cohen's kappa between the two raters' fluency scores "
              "(1 = perfect agreement, 0 = no better than chance).", ""]
    dis = disagreements(rows)
    L.append(f"## Disagreements ({len(dis)}: fluency differs by 2 or more, or only one rater flags causal language)")
    L.append("")
    for d in dis:
        L.append(f"- **{d['sheet_id']} {d['model']}** - {d['question']} (fluency {d['fluency']}, causal {d['causal']})"
                 f"\n  - {d['answer'][:300]}")
    flagged = [r for r in rows if "Y" in (r["rater1_causal_YN"].upper(), r["rater2_causal_YN"].upper())]
    L += ["", f"## Causal language flagged by at least one rater ({len(flagged)})", ""]
    for r in flagged:
        L.append(f"- **{r['sheet_id']} {r['model']}** - {r['question']} (rater 1 {r['rater1_causal_YN']}, "
                 f"rater 2 {r['rater2_causal_YN']})\n  - {r['answer'][:400]}")
    return "\n".join(L) + "\n"
