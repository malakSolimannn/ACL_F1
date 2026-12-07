"""Model registry (config/models.json) and API keys (config.txt or environment variables)."""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

MODELS_FILE = Path("config/models.json")

PROVIDERS = {
    #  name          OpenAI-compatible base URL                                   key name
    "groq":        ("https://api.groq.com/openai/v1",                            "GROQ_API_KEY"),
    "openrouter":  ("https://openrouter.ai/api/v1",                              "OPENROUTER_API_KEY"),
    "gemini":      ("https://generativelanguage.googleapis.com/v1beta/openai",   "GEMINI_API_KEY"),
    "huggingface": ("https://router.huggingface.co/v1",                          "HF_TOKEN"),
    "ollama":      ("http://localhost:11434/v1",                                 None),   # local, no key
}


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str
    model: str
    family: str = ""
    size: str = ""
    params: dict = field(default_factory=dict, hash=False, compare=False)
    enabled: bool = True

    @property
    def base_url(self):
        return PROVIDERS[self.provider][0]

    @property
    def key_name(self):
        return PROVIDERS[self.provider][1]


def load_models(path=MODELS_FILE, only_enabled=True):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    specs = [ModelSpec(**{k: v for k, v in m.items() if not k.startswith("_")}) for m in data["models"]]
    for s in specs:
        if s.provider not in PROVIDERS:
            raise ValueError(f"model {s.id}: unknown provider {s.provider!r}")
    return [s for s in specs if s.enabled or not only_enabled]


def default_pair(path=MODELS_FILE):
    return json.loads(Path(path).read_text(encoding="utf-8")).get("default_pair", [])


def load_keys(path="config.txt"):
    """API keys from config.txt lines like GROQ_API_KEY=gsk_...; environment variables win."""
    keys = {}
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                keys[k.strip().upper()] = v.strip()
    for _, key_name in PROVIDERS.values():
        if key_name and os.environ.get(key_name):
            keys[key_name] = os.environ[key_name]
    return keys
