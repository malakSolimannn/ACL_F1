# Intent classification - results

Labelled test set: 98 questions (data\intent_test_set.csv), every intent >= 4, phrased differently from the classifier examples. Follow-up rows start with the row's context intent in the cache.

| Method | Accuracy | Answered (not 'rephrase') | Accuracy when answering |
|---|---|---|---|
| rules | 100.0% | 100.0% | 100.0% |
| embedding_nomask | 28.6% | 28.6% | 100.0% |
| embedding | 74.5% | 81.6% | 91.2% |

Embedding thresholds (leave-one-out on the examples, never on the test set): embedding_nomask: min 0.775, margin 0.16, embedding: min 0.525, margin 0.05

## rules

| gold \ pred | drv | con | h2h | race | circ | quali | pit | season | prof | pred | oos | REPH |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **drv** | 10 | · | · | · | · | · | · | · | · | · | · | · |
| **con** | · | 10 | · | · | · | · | · | · | · | · | · | · |
| **h2h** | · | · | 9 | · | · | · | · | · | · | · | · | · |
| **race** | · | · | · | 9 | · | · | · | · | · | · | · | · |
| **circ** | · | · | · | · | 9 | · | · | · | · | · | · | · |
| **quali** | · | · | · | · | · | 8 | · | · | · | · | · | · |
| **pit** | · | · | · | · | · | · | 9 | · | · | · | · | · |
| **season** | · | · | · | · | · | · | · | 8 | · | · | · | · |
| **prof** | · | · | · | · | · | · | · | · | 8 | · | · | · |
| **pred** | · | · | · | · | · | · | · | · | · | 8 | · | · |
| **oos** | · | · | · | · | · | · | · | · | · | · | 10 | · |
| **REPH** | · | · | · | · | · | · | · | · | · | · | · | · |

| intent | support | precision | recall |
|---|---|---|---|
| driver_performance | 10 | 1.0 | 1.0 |
| constructor_performance | 10 | 1.0 | 1.0 |
| head_to_head | 9 | 1.0 | 1.0 |
| race_results | 9 | 1.0 | 1.0 |
| circuit_facts | 9 | 1.0 | 1.0 |
| qualifying_grid | 8 | 1.0 | 1.0 |
| pit_stops | 9 | 1.0 | 1.0 |
| season_history | 8 | 1.0 | 1.0 |
| driver_profile | 8 | 1.0 | 1.0 |
| podium_prediction | 8 | 1.0 | 1.0 |
| out_of_scope | 10 | 1.0 | 1.0 |

## embedding_nomask

| gold \ pred | drv | con | h2h | race | circ | quali | pit | season | prof | pred | oos | REPH |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **drv** | 2 | · | · | · | · | · | · | · | · | · | · | 8 |
| **con** | · | 3 | · | · | · | · | · | · | · | · | · | 7 |
| **h2h** | · | · | 2 | · | · | · | · | · | · | · | · | 7 |
| **race** | · | · | · | 1 | · | · | · | · | · | · | · | 8 |
| **circ** | · | · | · | · | 1 | · | · | · | · | · | · | 8 |
| **quali** | · | · | · | · | · | 2 | · | · | · | · | · | 6 |
| **pit** | · | · | · | · | · | · | 2 | · | · | · | · | 7 |
| **season** | · | · | · | · | · | · | · | 3 | · | · | · | 5 |
| **prof** | · | · | · | · | · | · | · | · | 1 | · | · | 7 |
| **pred** | · | · | · | · | · | · | · | · | · | 1 | · | 7 |
| **oos** | · | · | · | · | · | · | · | · | · | · | 10 | · |
| **REPH** | · | · | · | · | · | · | · | · | · | · | · | · |

| intent | support | precision | recall |
|---|---|---|---|
| driver_performance | 10 | 1.0 | 0.2 |
| constructor_performance | 10 | 1.0 | 0.3 |
| head_to_head | 9 | 1.0 | 0.222 |
| race_results | 9 | 1.0 | 0.111 |
| circuit_facts | 9 | 1.0 | 0.111 |
| qualifying_grid | 8 | 1.0 | 0.25 |
| pit_stops | 9 | 1.0 | 0.222 |
| season_history | 8 | 1.0 | 0.375 |
| driver_profile | 8 | 1.0 | 0.125 |
| podium_prediction | 8 | 1.0 | 0.125 |
| out_of_scope | 10 | 1.0 | 1.0 |

## embedding

| gold \ pred | drv | con | h2h | race | circ | quali | pit | season | prof | pred | oos | REPH |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **drv** | 7 | · | · | · | · | · | · | · | · | · | · | 3 |
| **con** | · | 10 | · | · | · | · | · | · | · | · | · | · |
| **h2h** | · | · | 5 | · | · | · | · | · | 1 | · | · | 3 |
| **race** | · | · | · | 5 | 1 | 1 | · | · | · | · | · | 2 |
| **circ** | · | · | · | · | 6 | · | · | · | · | · | · | 3 |
| **quali** | · | · | 1 | 1 | · | 3 | · | · | · | · | · | 3 |
| **pit** | · | · | · | · | · | · | 7 | · | · | · | · | 2 |
| **season** | · | 1 | · | · | · | · | · | 6 | · | · | · | 1 |
| **prof** | · | · | · | · | · | · | · | 1 | 6 | · | · | 1 |
| **pred** | · | · | · | · | · | · | · | · | · | 8 | · | · |
| **oos** | · | · | · | · | · | · | · | · | · | · | 10 | · |
| **REPH** | · | · | · | · | · | · | · | · | · | · | · | · |

| intent | support | precision | recall |
|---|---|---|---|
| driver_performance | 10 | 1.0 | 0.7 |
| constructor_performance | 10 | 0.909 | 1.0 |
| head_to_head | 9 | 0.833 | 0.556 |
| race_results | 9 | 0.833 | 0.556 |
| circuit_facts | 9 | 0.857 | 0.667 |
| qualifying_grid | 8 | 0.75 | 0.375 |
| pit_stops | 9 | 1.0 | 0.778 |
| season_history | 8 | 0.857 | 0.75 |
| driver_profile | 8 | 0.857 | 0.75 |
| podium_prediction | 8 | 1.0 | 1.0 |
| out_of_scope | 10 | 1.0 | 1.0 |
