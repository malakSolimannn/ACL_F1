"""
Summarise the qualitative sheet once both raters have filled it in (Section 6).

    python -m scripts.qualitative_summary
    python -m scripts.qualitative_summary --note "Rater 1: ..., rater 2: ..."

Checks every score (fluency 1-5, causal Y/N for both raters), then writes
docs/llm_eval/qualitative_summary.md: mean fluency per model and rater, agreement between the raters,
the causal flags, and the items they disagree on. Missing or invalid scores are listed and nothing is written.
"""
import argparse
import sys
from pathlib import Path

from src.eval.qualitative import SHEETS, load_sheets, report, summarize, validate

OUT = Path("docs/llm_eval/qualitative_summary.md")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="", help="who the raters were, printed under the table")
    args = ap.parse_args(argv)
    rows = load_sheets(SHEETS)
    problems = validate(rows)
    if problems:
        print(f"{len(problems)} score(s) missing or invalid - fill them in and run again:")
        for p in problems[:40]:
            print("  -", p)
        if len(problems) > 40:
            print(f"  ... and {len(problems) - 40} more")
        sys.exit(1)
    text = report(summarize(rows), rows, args.note)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
