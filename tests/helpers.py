"""Shared test helpers: the small gazetteer and a deterministic stand-in embedder."""
import hashlib
from pathlib import Path

import numpy as np

from src.nlp.entities import EntityExtractor
from src.nlp.gazetteer import Gazetteer

FIXTURE = Path(__file__).parent / "fixtures" / "gazetteer_small.json"


def gazetteer():
    return Gazetteer.from_json(FIXTURE)


def extractor():
    return EntityExtractor(gazetteer())


class HashEmbedder:
    """Character 3-gram + word hashing, L2-normalised. Not semantic like MiniLM, but deterministic,
    so the classifier's logic (nearest example, minimum score, margin, tuning) can be tested offline."""

    def __init__(self, dim=1024):
        self.dim = dim

    def _vec(self, text):
        v = np.zeros(self.dim)
        t = f"  {text.lower()}  "
        feats = [t[i:i + 3] for i in range(len(t) - 2)] + [f"w:{w}" for w in text.lower().split()]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if f.startswith("w:") is False else 2.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def __call__(self, texts):
        return np.vstack([self._vec(t) for t in texts])
