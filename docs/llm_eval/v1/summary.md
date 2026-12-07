# LLM comparison - prompt v1 (v1)

QA set: 56 items ({'standard': 36, 'follow-up': 4, 'ambiguous': 2, 'out-of-scope': 4, 'empty': 2, 'insufficient': 8}). Gold facts = rows of the correct template at evaluation time. Every model received the same prompt and the same retrieved context.

## System (same for every model)

| Out-of-scope refusal | Empty result -> 'no data' | Ambiguous name -> question | Retrieval correct (intent+entities+query) |
|---|---|---|---|
| 100.0% | 100.0% | 100.0% | 100.0% |

## Models

| Model | Family / size | Mode | Correctness | Fully correct | Faithfulness | Insufficient handled | Needless caveat | Causal wording | Mean latency (ms) | Mean input tok | Mean output tok | API failures |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | OpenAI GPT-OSS, 120B MoE (~5B active) | few | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 2.0% | 1157.6612 | 1936.2653 | 83.102 | 0 |
| gpt-oss-120b | OpenAI GPT-OSS, 120B MoE (~5B active) | zero | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 2.0% | 918.6816 | 550.2653 | 95.7755 | 0 |
| gpt-oss-20b | OpenAI GPT-OSS, 20B MoE (~4B active) | few | 100.0% | 100.0% | 100.0% | 87.5% | 2.4% | 2.0% | 1064.8592 | 1936.2653 | 78.7551 | 0 |
| gpt-oss-20b | OpenAI GPT-OSS, 20B MoE (~4B active) | zero | 97.9% | 97.9% | 100.0% | 75.0% | 2.4% | 2.0% | 776.9571 | 550.2653 | 91.9796 | 0 |
| qwen3.8-27b | Alibaba Qwen, 27B dense | few | 100.0% | 100.0% | 98.0% | 100.0% | 0.0% | 2.0% | 1141.8367 | 2005.8163 | 55.3673 | 0 |
| qwen3.8-27b | Alibaba Qwen, 27B dense | zero | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 2.0% | 855.3531 | 524.8163 | 53.3878 | 0 |

## Zero-shot vs few-shot (few minus zero, same model, same rows)

| Model | Correctness | Faithfulness | Insufficient handled | Needless caveat | Input tokens |
|---|---|---|---|---|---|
| gpt-oss-120b | +0.0% | +0.0% | +0.0% | +0.0% | +1386 |
| gpt-oss-20b | +2.1% | +0.0% | +12.5% | +0.0% | +1386 |
| qwen3.8-27b | +0.0% | -2.0% | +0.0% | +0.0% | +1481 |

Explanation fidelity is measured on the prediction explanations (step 4).
