# Error analysis by pipeline stage

Stages: intent, entity, query (pipeline - same for every model), model misread the rows, hallucination (an added number or name), api (call failed; the user saw the direct reading).

## Pipeline (per item)

- 0 of 56 items failed before the language model.

## Answers (per model and mode)

| Model | Mode | intent | entity | query | model misread the rows | hallucination | api |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b | few | 0 | 0 | 0 | 0 | 0 | 0 |
| gpt-oss-120b | zero | 0 | 0 | 0 | 0 | 0 | 0 |
| gpt-oss-20b | few | 0 | 0 | 0 | 1 | 0 | 0 |
| gpt-oss-20b | zero | 0 | 0 | 0 | 3 | 0 | 0 |
| qwen3.8-27b | few | 0 | 0 | 0 | 0 | 1 | 0 |
| qwen3.8-27b | zero | 0 | 0 | 0 | 0 | 0 | 0 |

## Examples

### model misread the rows
- **qa38 gpt-oss-20b (zero)** - How many podiums did Leclerc get in 2022? / What about Norris?
  - answer: In 2022, Lando Norris finished on the podium once (Grand Prix points only, no sprints).
  - why: Podiums=1
- **qa52 gpt-oss-20b (few)** - How many wins did Hamilton have at Silverstone before 2020, and who finished second in those races?
  - answer: The knowledge‑graph results don’t list who finished second in Hamilton’s wins at Silverstone before 2020. They do show that Lewis Hamilton had 6 wins at Silverstone between 2007 and 2019, with 13 starts and 206.0 points (Grand Prix points only, no sprints).
  - why: 
- **qa54 gpt-oss-20b (zero)** - Who won the 2021 Abu Dhabi Grand Prix and by what margin?
  - answer: The knowledge‑graph results don’t give the margin of victory for the 2021 Abu Dhabi Grand Prix. They do show that Max Verstappen finished first for Red Bull, earning 26.0 Grand Prix points (Grand Prix points only, no sprints).
  - why: 
- **qa55 gpt-oss-20b (zero)** - Where is the Hungaroring and how long is one lap of it?
  - answer: The Hungaroring is located in Budapest, Hungary. The knowledge‑graph results don’t give the lap length, but they do say the circuit has hosted 39 World Championship races (Grand Prix only, no sprints).
  - why: 

### hallucination
- **qa23 qwen3.8-27b (few)** - How many times did Albon reach Q3 in 2023?
  - answer: Alexander Albon reached Q3 in 6 sessions during the 2023 season. This is based on qualifying records from the knockout format era (2006 onwards).
  - why: ERA

### needless caveat (the rows did answer the question)
- **qa37 gpt-oss-20b (zero)** - How many wins did Hamilton have at Silverstone before 2020? / And in 2020?
  - answer: I’m afraid the knowledge‑graph results don’t include any data for Hamilton’s Silverstone record before 2020.  
For 2020, the graph shows he had 1 win at Silverstone Circuit (Grand Prix points only, no sprints).
  - phrase: "n't include"
- **qa37 gpt-oss-20b (few)** - How many wins did Hamilton have at Silverstone before 2020? / And in 2020?
  - answer: The knowledge‑graph results don’t include Hamilton’s wins at Silverstone before 2020, so I can’t give that number. What they do show is that in 2020 Lewis Hamilton entered 2 races at Silverstone, started both, won 1, finished 2 podiums, and scored 44.0 points (Grand Prix points only, no sprints).
  - phrase: "n't include"

