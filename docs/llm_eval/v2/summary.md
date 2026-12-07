# LLM comparison - prompt v2 (v2)

QA set: 56 items ({'standard': 36, 'follow-up': 4, 'ambiguous': 2, 'out-of-scope': 4, 'empty': 2, 'insufficient': 8}). Gold facts = rows of the correct template at evaluation time. Every model received the same prompt and the same retrieved context.

## System (same for every model)

| Out-of-scope refusal | Empty result -> 'no data' | Ambiguous name -> question | Retrieval correct (intent+entities+query) |
|---|---|---|---|
| 100.0% | 100.0% | 100.0% | 100.0% |

## Models

| Model | Family / size | Mode | Correctness | Fully correct | Faithfulness | Insufficient handled | Needless caveat | Causal wording | Mean latency (ms) | Mean input tok | Mean output tok | API failures |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | OpenAI GPT-OSS, 120B MoE (~5B active) | few | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 2.0% | 1189.3816 | 2256.2653 | 81.2653 | 0 |
| gpt-oss-120b | OpenAI GPT-OSS, 120B MoE (~5B active) | zero | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 2.0% | 921.0163 | 630.2653 | 96.8163 | 0 |
| gpt-oss-20b | OpenAI GPT-OSS, 20B MoE (~4B active) | few | 100.0% | 100.0% | 100.0% | 100.0% | 2.4% | 2.0% | 960.8776 | 2256.2653 | 70.1224 | 0 |
| gpt-oss-20b | OpenAI GPT-OSS, 20B MoE (~4B active) | zero | 100.0% | 100.0% | 100.0% | 100.0% | 2.4% | 2.0% | 783.9204 | 630.2653 | 92.2245 | 0 |
| qwen3.8-27b | Alibaba Qwen, 27B dense | few | 100.0% | 100.0% | 100.0% | 100.0% | 2.4% | 2.0% | 1364.2327 | 2341.8163 | 52.0816 | 0 |
| qwen3.8-27b | Alibaba Qwen, 27B dense | zero | 100.0% | 100.0% | 100.0% | 100.0% | 26.8% | 2.0% | 786.2633 | 608.8163 | 50.1837 | 0 |

## Zero-shot vs few-shot (few minus zero, same model, same rows)

| Model | Correctness | Faithfulness | Insufficient handled | Needless caveat | Input tokens |
|---|---|---|---|---|---|
| gpt-oss-120b | +0.0% | +0.0% | +0.0% | +0.0% | +1626 |
| gpt-oss-20b | +0.0% | +0.0% | +0.0% | +0.0% | +1626 |
| qwen3.8-27b | +0.0% | +0.0% | +0.0% | -24.4% | +1733 |

Explanation fidelity is measured on the prediction explanations (step 4).
