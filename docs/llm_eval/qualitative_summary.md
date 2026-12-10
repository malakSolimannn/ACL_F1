# Qualitative sheet - results

120 items (120 in total, 40 for gpt-oss-120b, 40 for gpt-oss-20b, 40 for qwen3.8-27b), each scored by two raters.

Fluency rubric: 5 natural and clear | 4 minor awkwardness | 3 understandable but clumsy | 2 hard to read | 1 unreadable or off-topic.
Causal flag: Y when the text presents something as a cause of a result or of the prediction.

| Model | Items | Mean fluency, rater 1 | Mean fluency, rater 2 | Mean of both | Answers | Explanations | Exact agreement | Within one point | Weighted kappa | Causal flags, rater 1 | Causal flags, rater 2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | 40 | 3.73 | 3.58 | 3.65 | 3.61 | 4.00 | 70.0% | 100.0% | 0.55 | 1 | 1 |
| gpt-oss-20b | 40 | 4.22 | 4.15 | 4.19 | 4.22 | 3.88 | 87.5% | 100.0% | 0.693 | 0 | 0 |
| qwen3.8-27b | 40 | 4.30 | 4.20 | 4.25 | 4.36 | 3.25 | 80.0% | 100.0% | 0.726 | 0 | 0 |
| All models | 120 | 4.08 | 3.98 | 4.03 | 4.06 | 3.71 | 79.2% | 100.0% | 0.721 | 1 | 1 |

Weighted kappa = quadratic-weighted Cohen's kappa between the two raters' fluency scores (1 = perfect agreement, 0 = no better than chance).

## Disagreements (0: fluency differs by 2 or more, or only one rater flags causal language)


## Causal language flagged by at least one rater (1)

- **E4 gpt-oss-120b** - Milestone 1 case: missed podium (false negative) (rater 1 Y, rater 2 Y)
  - The model says Pierre Gasly has about a 0.5 % chance of reaching the podium at the São Paulo Grand Prix, well below its 34 % threshold, so it predicts no podium. The only tiny lift comes from his points relative to the leader, which adds roughly +0.0 percentage points, while the biggest pulls downward are the gap to pole in qualifying (about ‑0.3 points) and his grid position of 13 (about ‑0.2 poi
