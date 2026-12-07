# Prediction explanations

6 cases; predicted classes present: ['no podium', 'podium'] (OK).

| Case | Probability | Predicted | Actual finish | Graph facts |
|---|---|---|---|---|
| Milestone 1 case: confident correct podium | 85.9% | podium | 1 | 3 |
| Milestone 1 case: missed podium (false negative) | 0.5% | no podium | 3 | 3 |
| Milestone 1 case: false alarm (false positive) | 83.7% | podium | 7 | 3 |
| Chat: Norris at the 2024 Miami Grand Prix | 23.8% | no podium | 1 | 3 |
| Chat with a value from the user: Leclerc, Monaco 2024, from pole | 77.3% | podium | 1 | 3 |
| Manual form: a midfield driver starting 14th (no race chosen) | 2.6% | no podium | - | 0 |

| Model | Mode | Explanation fidelity | Coverage of top-3 | Probability stated | Invented numbers | Causal wording | Mean latency (ms) | Mean input tok | Mean output tok | API failures |
|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | few | 100.0% | 100.0% | 100.0% | 0.0% | 16.7% | 1720.2833 | 1782.3333 | 286.5 | 0 |
| gpt-oss-120b | zero | 100.0% | 100.0% | 100.0% | 16.7% | 0.0% | 1477.3167 | 1167.3333 | 229.6667 | 0 |
| gpt-oss-20b | few | 100.0% | 100.0% | 100.0% | 0.0% | 16.7% | 1164.9833 | 1782.3333 | 215.1667 | 0 |
| gpt-oss-20b | zero | 100.0% | 100.0% | 100.0% | 0.0% | 50.0% | 1416.65 | 1167.3333 | 216.6667 | 0 |
| qwen3.8-27b | few | 86.7% | 86.7% | 100.0% | 0.0% | 0.0% | 989.78 | 1855.6 | 132.4 | 1 |
| qwen3.8-27b | zero | 94.5% | 94.5% | 100.0% | 0.0% | 0.0% | 1290.6 | 1206 | 146.1667 | 0 |

Fidelity = share of the 3 strongest local contributions that the explanation names with the right direction (up / down). Coverage = share it names at all.
