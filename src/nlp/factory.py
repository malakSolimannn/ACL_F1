"""Build the preprocessing stack in one call (used by the scripts and, later, the Streamlit app)."""
from pathlib import Path

from .entities import EntityExtractor
from .gazetteer import Gazetteer
from .intent_rules import RuleIntentClassifier
from .pipeline import Preprocessor

GAZETTEER_PATH = Path("artifacts/gazetteer.json")
EMBEDDING_CONFIG = Path("artifacts/intent_embedding.json")
DEPLOYED_CLASSIFIER = "rules"      # set after scripts/eval_intents.py - see docs/intent_eval/summary.md


def load_gazetteer(client=None, path=GAZETTEER_PATH):
    if Path(path).exists():
        return Gazetteer.from_json(path)
    if client is None:
        raise FileNotFoundError(f"{path} not found: run  python -m scripts.build_gazetteer")
    g = Gazetteer.from_client(client)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    g.save(path)
    return g


def make_classifier(kind, extractor):
    if kind == "rules":
        return RuleIntentClassifier()
    if kind == "embedding":
        from .intent_embed import EmbeddingIntentClassifier
        return EmbeddingIntentClassifier.from_config(EMBEDDING_CONFIG, extractor)
    raise ValueError(f"unknown classifier {kind!r} (rules | embedding)")


def build_preprocessor(kind=DEPLOYED_CLASSIFIER, client=None):
    gaz = load_gazetteer(client)
    ex = EntityExtractor(gaz)
    return Preprocessor(ex, make_classifier(kind, ex)), gaz
