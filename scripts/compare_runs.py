"""
Before/after table for the report: compares two eval_llm runs.

    python -m scripts.compare_runs v1 v2
Writes docs/llm_eval/before_after_<a>_vs_<b>.md
"""
import json
import sys
from pathlib import Path

METRICS = ["correctness", "fully_correct", "faithfulness", "insufficient_handled", "needless_caveat", "causal_hint_rate",
           "latency_ms", "input_tokens", "output_tokens"]


def fmt(k, v):
    if v is None:
        return "-"
    return f"{v:.1%}" if k not in ("latency_ms", "input_tokens", "output_tokens") else f"{v:.0f}"


def main(a, b):
    base = Path("docs/llm_eval")
    A = json.loads((base / a / "summary.json").read_text())
    B = json.loads((base / b / "summary.json").read_text())
    L = [f"# Before / after: {a} (prompt {A['prompt']}) vs {b} (prompt {B['prompt']})", "",
         "| Model / mode | Metric | Before | After | Change |", "|---|---|---|---|---|"]
    for key in sorted(set(A["models"]) & set(B["models"])):
        for k in METRICS:
            x, y = A["models"][key].get(k), B["models"][key].get(k)
            ch = "-" if x is None or y is None else (f"{(y - x):+.1%}" if k not in ("latency_ms", "input_tokens", "output_tokens") else f"{y - x:+.0f}")
            L.append(f"| {key.replace('|', ' / ')} | {k} | {fmt(k, x)} | {fmt(k, y)} | {ch} |")
    out = base / f"before_after_{a}_vs_{b}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
