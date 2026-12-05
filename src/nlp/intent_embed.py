"""
Embedding-similarity intent classifier (Milestone 3, Section 1.a, approach 2).

* The example phrasings of each intent (intent_examples.py) are embedded ONCE.
* A message is embedded and compared by cosine similarity with every example; each intent's
  score is the similarity of its nearest example; the best intent wins.
* Minimum score and margin: if the best score is below MIN_SCORE, or less than MARGIN above the
  second-best intent, the classifier abstains -> the app asks the user to rephrase.
* Entity masking (improvement): names and years are replaced by type words before embedding
  ("How many wins did Hamilton have at Silverstone before 2020" -> "how many wins did driver
  have at circuit before year"), so similarity is about the QUESTION, not about who is named.
* out_of_scope has no examples here: low similarity never means "out of scope" (brief rule).

Embedding model: sentence-transformers/all-MiniLM-L6-v2
  - trained for sentence similarity, strong on short questions,
  - small (22M parameters, 384-d), runs on a laptop CPU in milliseconds, free, no API key.
Thresholds are tuned by leave-one-out on the examples (scripts/eval_intents.py), never on the test set.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .intent_examples import EXAMPLES

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MIN_SCORE = 0.50
DEFAULT_MARGIN = 0.04

# Vague but F1-flavoured messages: used ONLY to tune MIN_SCORE (the classifier should abstain on them)
VAGUE = [
    "Tell me something interesting about Formula 1", "I like racing", "F1 is cool", "What do you know?",
    "Give me some stats", "Formula one", "Help", "Hello there", "Thanks!", "Can you help me with F1?",
    "Racing question", "Interesting season", "Let's talk about cars", "Any facts?", "ok",
]


class SentenceTransformerEmbedder:
    def __init__(self, model_name=DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer   # imported only when used
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def __call__(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False))


@dataclass
class EmbedResult:
    intent: str = None            # None = abstain
    best_intent: str = None
    best: float = 0.0
    second_intent: str = None
    second: float = 0.0
    status: str = "ok"            # ok | below_min | low_margin
    scores: dict = field(default_factory=dict)
    nearest_example: str = ""

    @property
    def named(self):
        return self.intent is not None


class EmbeddingIntentClassifier:
    name = "embedding"

    def __init__(self, embedder=None, examples=None, extractor=None, mask=True,
                 min_score=DEFAULT_MIN_SCORE, margin=DEFAULT_MARGIN):
        self.embedder = embedder or SentenceTransformerEmbedder()
        self.examples = examples or EXAMPLES
        self.extractor = extractor
        self.mask = mask and extractor is not None
        self.min_score, self.margin = min_score, margin
        self.labels, self.texts, self.matrix = [], [], None
        self._fit()

    @classmethod
    def from_config(cls, path, extractor, embedder=None):
        """Load tuned thresholds (artifacts/intent_embedding.json) if the file exists."""
        cfg = json.loads(Path(path).read_text()) if Path(path).exists() else {}
        emb = embedder or SentenceTransformerEmbedder(cfg.get("model", DEFAULT_MODEL))
        return cls(emb, extractor=extractor, mask=cfg.get("mask", True),
                   min_score=cfg.get("min_score", DEFAULT_MIN_SCORE), margin=cfg.get("margin", DEFAULT_MARGIN))

    # ------------------------------------------------------------------
    def prepare(self, text, extraction=None):
        if not self.mask:
            return text
        ex = extraction or self.extractor.extract(text)
        return ex.masked or text

    def _fit(self):
        for intent, phrases in self.examples.items():
            if intent == "out_of_scope":
                continue
            for p in phrases:
                self.labels.append(intent)
                self.texts.append(p)
        prepared = [self.prepare(t) for t in self.texts]
        self.prepared = prepared
        self.matrix = self.embedder(prepared)

    def raw_scores(self, text, extraction=None, exclude_index=None):
        v = self.embedder([self.prepare(text, extraction)])[0]
        sims = self.matrix @ v
        if exclude_index is not None:
            sims = sims.copy()
            sims[exclude_index] = -1.0
        best_per_intent, best_idx = {}, {}
        for i, (lab, s) in enumerate(zip(self.labels, sims)):
            if s > best_per_intent.get(lab, -2):
                best_per_intent[lab], best_idx[lab] = float(s), i
        return best_per_intent, best_idx

    def decide(self, scores, best_idx=None, min_score=None, margin=None):
        min_score = self.min_score if min_score is None else min_score
        margin = self.margin if margin is None else margin
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        (i1, s1), (i2, s2) = ranked[0], ranked[1]
        res = EmbedResult(best_intent=i1, best=round(s1, 4), second_intent=i2, second=round(s2, 4),
                          scores={k: round(v, 4) for k, v in ranked})
        if best_idx:
            res.nearest_example = self.texts[best_idx[i1]]
        if s1 < min_score:
            res.status = "below_min"
        elif s1 - s2 < margin:
            res.status = "low_margin"
        else:
            res.intent = i1
        return res

    def classify(self, message, extraction=None):
        scores, idx = self.raw_scores(message, extraction)
        return self.decide(scores, idx)


def tune_thresholds(clf, vague=VAGUE, min_grid=None, margin_grid=None, wrong_cost=2.0):
    """Leave-one-out on the EXAMPLES (+ vague messages that should be refused).
    Objective = correct answers + correct abstentions on vague messages - wrong_cost * wrong answers.
    Returns (best_min, best_margin, table) where table lists every grid point."""
    min_grid = min_grid if min_grid is not None else np.round(np.arange(0.20, 0.81, 0.025), 3)
    margin_grid = margin_grid if margin_grid is not None else np.round(np.arange(0.0, 0.161, 0.01), 3)
    loo = []
    for i, (text, label) in enumerate(zip(clf.texts, clf.labels)):
        scores, _ = clf.raw_scores(text, exclude_index=i)
        loo.append((label, scores))
    vague_scores = [clf.raw_scores(v)[0] for v in vague]

    table, best = [], None
    for mn in min_grid:
        for mg in margin_grid:
            correct = wrong = abstain = 0
            for label, scores in loo:
                r = clf.decide(scores, min_score=mn, margin=mg)
                if r.intent is None:
                    abstain += 1
                elif r.intent == label:
                    correct += 1
                else:
                    wrong += 1
            vague_ok = sum(clf.decide(s, min_score=mn, margin=mg).intent is None for s in vague_scores)
            objective = correct + vague_ok - wrong_cost * wrong
            row = {"min_score": float(mn), "margin": float(mg), "correct": correct, "wrong": wrong,
                   "abstain": abstain, "vague_refused": vague_ok, "objective": objective}
            table.append(row)
            if best is None or objective > best["objective"]:
                best = row
    return best["min_score"], best["margin"], table
