"""Intent classifiers: labelled set requirements, rule accuracy, embedding logic (stand-in embedder)."""
import csv
from collections import Counter
from pathlib import Path

from src.kg.intents import ALL_INTENTS
from src.nlp.intent_embed import EmbeddingIntentClassifier, tune_thresholds
from src.nlp.intent_examples import EXAMPLES
from src.nlp.intent_rules import RuleIntentClassifier
from src.nlp.normalize import normalize
from tests.helpers import HashEmbedder, extractor

TEST_SET = Path(__file__).parents[1] / "data" / "intent_test_set.csv"


def rows():
    return list(csv.DictReader(TEST_SET.open(encoding="utf-8")))


def test_labelled_set_meets_the_brief():
    r = rows()
    counts = Counter(x["intent"] for x in r)
    assert len(r) >= 50
    assert set(counts) == set(ALL_INTENTS)
    assert min(counts.values()) >= 4


def test_test_questions_are_not_copies_of_examples():
    bank = [set(normalize(e).split()) for v in EXAMPLES.values() for e in v]
    for x in rows():
        words = set(normalize(x["question"]).split())
        for b in bank:
            jaccard = len(words & b) / len(words | b)
            assert jaccard < 0.7, f"too close to an example: {x['question']}"


def test_out_of_scope_is_not_embedded():
    clf = EmbeddingIntentClassifier(HashEmbedder(), extractor=extractor())
    assert "out_of_scope" not in set(clf.labels)


def test_rule_classifier_on_examples():
    clf, ex = RuleIntentClassifier(), extractor()
    pairs = [(q, k) for k, v in EXAMPLES.items() for q in v]
    correct = sum(clf.classify(q, ex.extract(q)).intent == k for q, k in pairs)
    assert correct / len(pairs) >= 0.9


def test_embedding_min_score_and_margin():
    clf = EmbeddingIntentClassifier(HashEmbedder(), extractor=extractor(), min_score=0.5, margin=0.05)
    exact = clf.classify("Who won the 2019 German Grand Prix?")
    assert exact.intent == "race_results" and exact.best > 0.99          # an example itself
    assert clf.decide({"a": 0.30, "b": 0.10}).status == "below_min"
    assert clf.decide({"a": 0.80, "b": 0.78}).status == "low_margin"
    assert clf.decide({"a": 0.80, "b": 0.60}).intent == "a"


def test_tuning_runs_on_examples_only():
    clf = EmbeddingIntentClassifier(HashEmbedder(), extractor=extractor())
    mn, mg, table = tune_thresholds(clf, min_grid=[0.3, 0.5], margin_grid=[0.0, 0.05])
    assert len(table) == 4 and mn in (0.3, 0.5) and mg in (0.0, 0.05)
