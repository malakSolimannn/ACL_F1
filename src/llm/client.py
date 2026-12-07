"""
One client for every provider: they all speak the OpenAI chat-completions format.

    client = LLMClient(load_keys())
    r = client.chat(spec, messages)
    r.ok, r.text, r.latency_ms, r.input_tokens, r.output_tokens, r.error

chat() never raises. A missing key, a network failure, an HTTP error or an empty answer gives
ok=False and an internal error message (kept for the logs). The interface shows only
"API connection error" and falls back to a direct reading of the results.
"""
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


@dataclass
class LLMResult:
    model_id: str
    ok: bool
    text: str = ""
    error: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached: bool = False
    waited_s: float = 0.0          # time spent waiting on rate limits (not part of latency)


class LLMClient:
    def __init__(self, keys, timeout=60, max_retries=1, max_wait=30, cache_path=None, refresh=False):
        self.keys = keys
        self.timeout = timeout
        self.max_retries = max_retries          # extra attempts after a 429 (the eval script uses more)
        self.max_wait = max_wait
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        if self.cache_path and self.cache_path.exists() and not refresh:
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec["result"]

    @staticmethod
    def _key(spec, messages, temperature, max_tokens):
        blob = json.dumps([spec.provider, spec.model, spec.params, messages, temperature, max_tokens], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def chat(self, spec, messages, temperature=0.0, max_tokens=700):
        ck = self._key(spec, messages, temperature, max_tokens)
        if ck in self.cache:
            res = LLMResult(**self.cache[ck])
            res.cached = True
            return res

        key = self.keys.get(spec.key_name) if spec.key_name else "ollama"
        if not key:
            return LLMResult(spec.id, False, error=f"missing API key {spec.key_name}")
        body = {"model": spec.model, "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens, **spec.params}
        if spec.provider == "openrouter":
            body.setdefault("usage", {"include": True})
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

        attempt, waited = 0, 0.0
        while True:
            start = time.perf_counter()                 # latency = the last (answered) request only
            try:
                resp = requests.post(f"{spec.base_url}/chat/completions", json=body, headers=headers,
                                     timeout=self.timeout)
            except requests.RequestException as e:
                return LLMResult(spec.id, False, error=f"network: {type(e).__name__}: {e}",
                                 latency_ms=round((time.perf_counter() - start) * 1000, 1))
            if resp.status_code == 429 and attempt < self.max_retries:
                wait = min(float(resp.headers.get("retry-after", 5) or 5), self.max_wait)
                time.sleep(wait + 0.5)
                waited += wait + 0.5
                attempt += 1
                continue
            break
        latency = round((time.perf_counter() - start) * 1000, 1)
        if resp.status_code != 200:
            return LLMResult(spec.id, False, error=f"HTTP {resp.status_code}: {resp.text[:300]}", latency_ms=latency)
        try:
            data = resp.json()
            msg = data["choices"][0]["message"]
            text = THINK.sub("", msg.get("content") or "").strip()
            usage = data.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
        except (ValueError, KeyError, IndexError, TypeError) as e:
            return LLMResult(spec.id, False, error=f"bad response: {e}", latency_ms=latency)
        if not text:
            return LLMResult(spec.id, False, error="empty answer", latency_ms=latency,
                             input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0))
        res = LLMResult(spec.id, True, text=text, latency_ms=latency, waited_s=round(waited, 1),
                        input_tokens=usage.get("prompt_tokens", 0), output_tokens=usage.get("completion_tokens", 0),
                        reasoning_tokens=details.get("reasoning_tokens", 0) or 0)
        if self.cache_path:
            self.cache[ck] = asdict(res)
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": ck, "result": asdict(res)}) + "\n")
        return res

    def list_models(self, provider):
        """Model ids the provider offers to this key (for scripts/list_models.py)."""
        from .config import PROVIDERS
        base, key_name = PROVIDERS[provider]
        key = self.keys.get(key_name) if key_name else "ollama"
        if not key:
            return None, f"missing {key_name}"
        try:
            r = requests.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=self.timeout)
        except requests.RequestException as e:
            return None, f"network: {e}"
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}: {r.text[:200]}"
        return sorted(m.get("id", "") for m in r.json().get("data", [])), ""
