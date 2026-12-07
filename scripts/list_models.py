"""
Which model ids can your keys use? Checks every model in config/models.json against the
provider's live model list (free-tier ids change every few months).

    python -m scripts.list_models
"""
from collections import defaultdict

from src.llm.client import LLMClient
from src.llm.config import load_keys, load_models


def main():
    client = LLMClient(load_keys())
    by_provider = defaultdict(list)
    for spec in load_models(only_enabled=False):
        by_provider[spec.provider].append(spec)
    for provider, specs in by_provider.items():
        ids, err = client.list_models(provider)
        print(f"\n=== {provider}")
        if ids is None:
            print(f"  cannot list models: {err}")
            for s in specs:
                print(f"  ?    {s.id:<20} {s.model}  (enabled={s.enabled})")
            continue
        clean = {i.split("/", 1)[1] if i.startswith("models/") else i for i in ids}
        for s in specs:
            mark = "OK " if s.model in clean else "MISSING"
            print(f"  {mark:<7} {s.id:<20} {s.model}  (enabled={s.enabled})")
        print("  available:", ", ".join(sorted(clean))[:1500])
    print("\nEdit config/models.json: put an available id in \"model\" and set \"enabled\": true for >= 3 models.")


if __name__ == "__main__":
    main()
