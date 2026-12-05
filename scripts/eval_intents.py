"""
Intent classification evaluation (Milestone 3, Section 1.a and the report's "Intent comparison").

    python -m scripts.eval_intents                 # both classifiers
    python -m scripts.eval_intents --skip-embedding

1. Embedding thresholds (minimum score, margin) are tuned by leave-one-out on the EXAMPLES,
   never on the test set. Saved to artifacts/intent_embedding.json.
2. Both classifiers run through the SAME preprocessing pipeline that the app uses
   (scope rules, follow-up handling, cache), on data/intent_test_set.csv.
   Follow-up rows start from a session whose cached intent is the row's context_intent.
3. Ablation: the embedding classifier with and without entity masking.
4. Writes docs/intent_eval/: summary.md, predictions.csv, confusion_<method>.png/.csv,
   embedding_threshold_grid.csv.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.kg.intents import ALL_INTENTS
from src.nlp.entities import EntityExtractor
from src.nlp.factory import EMBEDDING_CONFIG, load_gazetteer
from src.nlp.intent_rules import RuleIntentClassifier
from src.nlp.pipeline import Preprocessor
from src.nlp.session import SessionState

TEST_SET = Path("data/intent_test_set.csv")
OUT = Path("docs/intent_eval")
LABELS = ALL_INTENTS + ["REPHRASE"]


def predict(pre, row):
    state = SessionState()
    if row["context_intent"]:
        state.intent = row["context_intent"]
    p = pre.process(row["question"], state)
    if p.status == "out_of_scope":
        return "out_of_scope", p
    if p.status == "rephrase":
        return "REPHRASE", p
    return p.intent, p


def evaluate(name, pre, rows):
    preds, details = [], []
    for r in rows:
        label, p = predict(pre, r)
        preds.append(label)
        details.append(p.classifier)
    gold = [r["intent"] for r in rows]
    acc = float(np.mean([a == b for a, b in zip(gold, preds)]))
    answered = [(g, p) for g, p in zip(gold, preds) if p != "REPHRASE"]
    coverage = len(answered) / len(rows)
    acc_answered = float(np.mean([g == p for g, p in answered])) if answered else 0.0
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    for g, p in zip(gold, preds):
        cm[LABELS.index(g), LABELS.index(p)] += 1
    per_intent = {}
    for i, lab in enumerate(ALL_INTENTS):
        tp, fn, fp = cm[i, i], cm[i].sum() - cm[i, i], cm[:, i].sum() - cm[i, i]
        per_intent[lab] = {"support": int(cm[i].sum()),
                           "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
                           "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0}
    print(f"\n{name}: accuracy {acc:.3f}  |  answered {coverage:.1%}  |  accuracy when answering {acc_answered:.3f}")
    for r, g, p in zip(rows, gold, preds):
        if g != p:
            print(f"   X {g:<24} -> {p:<24} {r['question']}")
    return {"name": name, "accuracy": acc, "coverage": coverage, "accuracy_answered": acc_answered,
            "cm": cm, "per_intent": per_intent, "preds": preds, "details": details}


def save_confusion(res):
    OUT.mkdir(parents=True, exist_ok=True)
    short = [l.replace("_performance", "_perf").replace("podium_prediction", "prediction") for l in LABELS]
    with (OUT / f"confusion_{res['name']}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gold \\ predicted"] + short)
        for lab, row in zip(short, res["cm"]):
            w.writerow([lab] + list(row))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 7.5))
        ax.imshow(res["cm"], cmap="Blues")
        ax.set_xticks(range(len(short)), short, rotation=50, ha="right", fontsize=8)
        ax.set_yticks(range(len(short)), short, fontsize=8)
        for i in range(len(short)):
            for j in range(len(short)):
                v = res["cm"][i, j]
                if v:
                    ax.text(j, i, v, ha="center", va="center", fontsize=8,
                            color="white" if v > res["cm"].max() / 2 else "black")
        ax.set_xlabel("predicted")
        ax.set_ylabel("gold")
        ax.set_title(f"Intent confusion matrix - {res['name']} (accuracy {res['accuracy']:.1%})")
        fig.tight_layout()
        fig.savefig(OUT / f"confusion_{res['name']}.png", dpi=150)
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed: PNG skipped (CSV written)")


def md_matrix(res):
    short = ["drv", "con", "h2h", "race", "circ", "quali", "pit", "season", "prof", "pred", "oos", "REPH"]
    lines = ["| gold \\ pred | " + " | ".join(short) + " |", "|---" * (len(short) + 1) + "|"]
    for lab, row in zip(short, res["cm"]):
        lines.append(f"| **{lab}** | " + " | ".join(str(v) if v else "·" for v in row) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-embedding", action="store_true")
    args = ap.parse_args()

    rows = list(csv.DictReader(TEST_SET.open(encoding="utf-8")))
    gaz = load_gazetteer()
    ex = EntityExtractor(gaz)
    results = [evaluate("rules", Preprocessor(ex, RuleIntentClassifier()), rows)]

    tuning = {}
    if not args.skip_embedding:
        from src.nlp.intent_embed import (DEFAULT_MODEL, EmbeddingIntentClassifier,
                                          SentenceTransformerEmbedder, tune_thresholds)
        print(f"\nLoading {DEFAULT_MODEL} (downloads ~90 MB the first time)...")
        emb = SentenceTransformerEmbedder(DEFAULT_MODEL)
        for mask in (False, True):
            clf = EmbeddingIntentClassifier(emb, extractor=ex, mask=mask)
            mn, mg, table = tune_thresholds(clf)
            clf.min_score, clf.margin = mn, mg
            tag = "embedding" if mask else "embedding_nomask"
            tuning[tag] = {"min_score": mn, "margin": mg}
            print(f"\n[{tag}] tuned on examples (leave-one-out): min_score={mn}, margin={mg}")
            if mask:
                OUT.mkdir(parents=True, exist_ok=True)
                with (OUT / "embedding_threshold_grid.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(table[0]))
                    w.writeheader()
                    w.writerows(table)
                EMBEDDING_CONFIG.write_text(json.dumps({"model": DEFAULT_MODEL, "mask": True,
                                                        "min_score": mn, "margin": mg,
                                                        "tuned_on": "leave-one-out on intent_examples.py"}, indent=2))
            results.append(evaluate(tag, Preprocessor(ex, clf), rows))

    OUT.mkdir(parents=True, exist_ok=True)
    for res in results:
        save_confusion(res)
    with (OUT / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "context_intent", "gold"] + [r["name"] for r in results])
        for i, row in enumerate(rows):
            w.writerow([row["id"], row["question"], row["context_intent"], row["intent"]] + [r["preds"][i] for r in results])

    lines = ["# Intent classification - results", "",
             f"Labelled test set: {len(rows)} questions ({TEST_SET}), every intent >= 4, phrased differently "
             "from the classifier examples. Follow-up rows start with the row's context intent in the cache.", "",
             "| Method | Accuracy | Answered (not 'rephrase') | Accuracy when answering |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['name']} | {r['accuracy']:.1%} | {r['coverage']:.1%} | {r['accuracy_answered']:.1%} |")
    if tuning:
        lines += ["", "Embedding thresholds (leave-one-out on the examples, never on the test set): " +
                  ", ".join(f"{k}: min {v['min_score']}, margin {v['margin']}" for k, v in tuning.items())]
    for r in results:
        lines += ["", f"## {r['name']}", "", md_matrix(r), "",
                  "| intent | support | precision | recall |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['support']} | {v['precision']} | {v['recall']} |" for k, v in r["per_intent"].items()]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT}/summary.md, predictions.csv and confusion matrices.")


if __name__ == "__main__":
    main()
