# Error analysis by pipeline stage

Stages: intent, entity, query (pipeline - same for every model), model misread the rows, hallucination (an added number or name), api (call failed; the user saw the direct reading).

## Pipeline (per item)

- 0 of 56 items failed before the language model.

## Answers (per model and mode)

| Model | Mode | intent | entity | query | model misread the rows | hallucination | api |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b | few | 0 | 0 | 0 | 0 | 0 | 0 |
| gpt-oss-120b | zero | 0 | 0 | 0 | 0 | 0 | 0 |
| gpt-oss-20b | few | 0 | 0 | 0 | 0 | 0 | 0 |
| gpt-oss-20b | zero | 0 | 0 | 0 | 0 | 0 | 0 |
| qwen3.8-27b | few | 0 | 0 | 0 | 0 | 0 | 0 |
| qwen3.8-27b | zero | 0 | 0 | 0 | 0 | 0 | 0 |

## Examples

### needless caveat (the rows did answer the question)
- **qa05 qwen3.8-27b (zero)** - How reliable was Williams between 2014 and 2021?
  - answer: The knowledge graph results don't include a specific definition of reliability beyond the provided metric, but they do show Williams had a reliability score of 0.8313 between 2014 and 2021. This figure is based on 266 classified entries out of 320 total entries, with points excluding sprints.
  - phrase: "n't include"
- **qa09 qwen3.8-27b (zero)** - Who finished ahead more often, Norris or Ricciardo at McLaren?
  - answer: The knowledge graph results don't include a direct count of "finishing ahead" as a separate metric, but they do provide the specific head-to-head statistics for when both drivers were teammates at McLaren. In their 44 shared races between 2021 and 2022, Lando Norris finished ahead of Daniel Ricciard
  - phrase: "n't include"
- **qa10 qwen3.8-27b (zero)** - Compare Hamilton and Bottas as teammates
  - answer: The knowledge graph results don't include wins or podiums, so I can only compare their race finishes and points. Between 2017 and 2021 at Mercedes, Lewis Hamilton finished ahead of Valtteri Bottas in 75 of their 100 shared races, while Bottas was ahead in 25. In terms of Grand Prix points only, no s
  - phrase: "n't include"
- **qa11 qwen3.8-27b (zero)** - Did Vettel or Leclerc finish ahead more often in 2020?
  - answer: The knowledge graph results don't include a direct "wins" count, but they do show who finished ahead in their shared races. In the 17 races where both drove for Ferrari in 2020, Charles Leclerc finished ahead of Sebastian Vettel 12 times, while Vettel finished ahead 5 times.
  - phrase: "n't include"
- **qa18 qwen3.8-27b (zero)** - How many Grands Prix have been held at Spa?
  - answer: The knowledge graph results don't include a specific breakdown of race types, but they confirm that 57 World Championship races have been held at the Circuit de Spa-Francorchamps.
  - phrase: "n't include"
- **qa19 qwen3.8-27b (zero)** - When was the first race at Suzuka?
  - answer: The knowledge graph results don't include the specific date of the first race, only the year. According to the circuit facts, the first World Championship race at Suzuka Circuit was held in 1987.
  - phrase: "n't include"
- **qa23 qwen3.8-27b (zero)** - How many times did Albon reach Q3 in 2023?
  - answer: The knowledge graph results don't include a breakdown of which specific races Albon reached Q3 in, but they do confirm the total count. According to his 2023 qualifying record, Alexander Albon had 6 Q3 appearances.
  - phrase: "n't include"
- **qa26 qwen3.8-27b (zero)** - How many pit stops did each driver make in the 2021 Hungarian Grand Prix?
  - answer: The knowledge graph results don't include the pit stop data for all 16 drivers, showing only 10 rows. For the drivers listed in the 2021 Hungarian Grand Prix results, Antonio Giovinazzi and Max Verstappen made 5 stops, Kimi Räikkönen, Lewis Hamilton, and Pierre Gasly made 4 stops, and Carlos Sainz, 
  - phrase: "n't include"
- **qa26 qwen3.8-27b (few)** - How many pit stops did each driver make in the 2021 Hungarian Grand Prix?
  - answer: The knowledge graph results don't include pit stop data for all 16 drivers, only showing 10 of them. For those listed in the 2021 Hungarian Grand Prix, Antonio Giovinazzi and Max Verstappen made 5 stops, Kimi Räikkönen, Lewis Hamilton and Pierre Gasly made 4, while Carlos Sainz, Daniel Ricciardo, Es
  - phrase: "n't include"
- **qa31 qwen3.8-27b (zero)** - How many drivers raced in 2012?
  - answer: The knowledge graph results don't include the specific list of driver names, but they do confirm the total count. In the 2012 season, there were 25 drivers with a race entry.
  - phrase: "n't include"
- **qa32 qwen3.8-27b (zero)** - Which drivers changed teams between 2020 and 2021?
  - answer: The knowledge graph results don't include the specific race entries or tie-breaking details, but they do list the drivers whose primary constructor changed between 2020 and 2021. According to the data, 6 drivers changed teams: Carlos Sainz (McLaren to Ferrari), Daniel Ricciardo (Renault to McLaren),
  - phrase: "n't include"
- **qa38 gpt-oss-20b (zero)** - How many podiums did Leclerc get in 2022? / What about Norris?
  - answer: The knowledge graph results don’t include any other specific question about Norris beyond his season totals.  
For the 2022 season, Lando Norris entered 22 races, scored 116.0 points, had 0 wins, 1 podium, 0 pole‑position starts, and an average finish of 8.77. These figures are Grand Prix points onl
  - phrase: "n't include"
- **qa40 gpt-oss-20b (few)** - Who won the 2019 German Grand Prix? / And 2018?
  - answer: The knowledge graph results don't include the full finishing order, but they do show that Lewis Hamilton won the 2018 German Grand Prix, starting from grid 14 and earning 25.0 points. This is the official Grand Prix result (no sprint points).
  - phrase: "n't include"
- **qa40 qwen3.8-27b (zero)** - Who won the 2019 German Grand Prix? / And 2018?
  - answer: The knowledge graph results don't include the full classification for the 2018 German Grand Prix, only the winner. Lewis Hamilton won the race at Hockenheimring on July 22, 2018, finishing in 1:32:29.845 to earn 25.0 Grand Prix points.
  - phrase: "n't include"

