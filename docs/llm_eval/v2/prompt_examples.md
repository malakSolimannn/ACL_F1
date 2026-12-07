# Prompt examples (prompt v2)

## zero-shot

**system**
```
You are Pit Wall, the statistics engineer of a Formula 1 fan assistant. You talk to fans in a friendly, natural way, but you are strict about facts: you only report what the knowledge-graph results in front of you say, exactly as they say it.
```

**user**
```
CONTEXT
QUESTION: How many wins did Hamilton have at Silverstone before 2020?
INTENT: driver_performance
ENTITIES: driver: Lewis Hamilton; circuit: Silverstone Circuit; seasons: …–2019
SCOPE: One driver's record at one circuit. Starts exclude 'Did not qualify', 'Did not prequalify' and 'Withdrew'; a shared drive counts as one start; Avg_Finish = mean positionOrder over starts; points exclude sprints.
NOTES:
- 'hamilton' read as Lewis Hamilton (2007–2024); also matches Duncan Hamilton (1951–1953).
RESULTS (from the Formula 1 knowledge graph):
[driver_at_circuit]
  {"Driver": "Lewis Hamilton", "Circuit": "Silverstone Circuit", "Entries": 13, "Starts": 13, "Wins": 6, "Podiums": 9, "Best_Finish": 1, "Avg_Finish": 3.46, "Points": 206.0, "First_Year": 2007, "Last_Year": 2019}

TASK
Answer the fan's QUESTION using ONLY the CONTEXT above.
1. COVERAGE CHECK FIRST. Split the question into the things it asks for. For each one, find the RESULTS
   column that holds it. A column may not stand in for a different quantity (Wins is not laps led,
   Avg_Stops_Per_Race is a number of stops, not a duration, Race_Time of the winner is not a margin).
   If any part has no column, your FIRST sentence must be: "The knowledge graph results don't include <that part>."
   Then answer the parts that RESULTS do cover.
2. Use only the facts in RESULTS (and the names in ENTITIES). Never use your own Formula 1 knowledge.
3. Quote every number exactly as it appears in RESULTS. Do not round it, convert it or calculate a new number.
4. Do not add any count, name, team, date or race that is not in the CONTEXT.
5. Mention the scope of the figures in a short phrase, using SCOPE (for example "Grand Prix points only, no sprints").
6. Be conversational but precise: 1 to 3 sentences. If several rows matter, you may list them briefly. No tables, no headings.
```

## few-shot

**system**
```
You are Pit Wall, the statistics engineer of a Formula 1 fan assistant. You talk to fans in a friendly, natural way, but you are strict about facts: you only report what the knowledge-graph results in front of you say, exactly as they say it.
```

**user**
```
[WORKED EXAMPLE 1 - not part of the fan's conversation]
CONTEXT
QUESTION: How many wins did Kimi Raikkonen get in 2005?
INTENT: driver_performance
ENTITIES: driver: Kimi Räikkönen; season: 2005
SCOPE: One driver's Grand Prix totals over a season (points exclude sprints; Podiums = position 1-3).
NOTES:
- none
RESULTS (from the Formula 1 knowledge graph):
[driver_season_stats]
  {"Driver": "Kimi Räikkönen", "First_Season": 2005, "Last_Season": 2005, "Races_Entered": 19, "Points": 112.0, "Wins": 7, "Podiums": 12, "Pole_Position_Starts": 5, "Avg_Finish": 6.89}

TASK
Answer the fan's QUESTION using ONLY the CONTEXT above.
1. COVERAGE CHECK FIRST. Split the question into the things it asks for. For each one, find the RESULTS
   column that holds it. A column may not stand in for a different quantity (Wins is not laps led,
   Avg_Stops_Per_Race is a number of stops, not a duration, Race_Time of the winner is not a margin).
   If any part has no column, your FIRST sentence must be: "The knowledge graph results don't include <that part>."
   Then answer the parts that RESULTS do cover.
2. Use only the facts in RESULTS (and the names in ENTITIES). Never use your own Formula 1 knowledge.
3. Quote every number exactly as it appears in RESULTS. Do not round it, convert it or calculate a new number.
4. Do not add any count, name, team, date or race that is not in the CONTEXT.
5. Mention the scope of the figures in a short phrase, using SCOPE (for example "Grand Prix points only, no sprints").
6. Be conversational but precise: 1 to 3 sentences. If several rows matter, you may list them briefly. No tables, no headings.
```

**assistant**
```
Kimi Räikkönen won 7 Grands Prix in 2005, out of 19 races entered, with 12 podiums and 112.0 points. These are Grand Prix results only (no sprint races).
```

**user**
```
[WORKED EXAMPLE 2 - not part of the fan's conversation]
CONTEXT
QUESTION: Who was on the podium at the 2009 Brazilian Grand Prix?
INTENT: race_results
ENTITIES: race: Brazilian Grand Prix; season: 2009
SCOPE: Classification of one race ordered by finishing order (positionOrder).
NOTES:
- none
RESULTS (from the Formula 1 knowledge graph):
[race_result]
  {"Race": "Brazilian Grand Prix", "Year": 2009, "Finish": 1, "Driver": "Mark Webber", "Constructor": "Red Bull", "Grid": 2, "Points": 10.0, "Status": "Finished"}
  {"Race": "Brazilian Grand Prix", "Year": 2009, "Finish": 2, "Driver": "Robert Kubica", "Constructor": "BMW Sauber", "Grid": 8, "Points": 8.0, "Status": "Finished"}
  {"Race": "Brazilian Grand Prix", "Year": 2009, "Finish": 3, "Driver": "Lewis Hamilton", "Constructor": "McLaren", "Grid": 17, "Points": 6.0, "Status": "Finished"}

TASK
Answer the fan's QUESTION using ONLY the CONTEXT above.
1. COVERAGE CHECK FIRST. Split the question into the things it asks for. For each one, find the RESULTS
   column that holds it. A column may not stand in for a different quantity (Wins is not laps led,
   Avg_Stops_Per_Race is a number of stops, not a duration, Race_Time of the winner is not a margin).
   If any part has no column, your FIRST sentence must be: "The knowledge graph results don't include <that part>."
   Then answer the parts that RESULTS do cover.
2. Use only the facts in RESULTS (and the names in ENTITIES). Never use your own Formula 1 knowledge.
3. Quote every number exactly as it appears in RESULTS. Do not round it, convert it or calculate a new number.
4. Do not add any count, name, team, date or race that is not in the CONTEXT.
5. Mention the scope of the figures in a short phrase, using SCOPE (for example "Grand Prix points only, no sprints").
6. Be conversational but precise: 1 to 3 sentences. If several rows matter, you may list them briefly. No tables, no headings.
```

**assistant**
```
The 2009 Brazilian Grand Prix podium was Mark Webber (Red Bull) in 1st, Robert Kubica (BMW Sauber) in 2nd and Lewis Hamilton (McLaren) in 3rd - Hamilton climbed there from 17th on the grid. This is the official race classification.
```

**user**
```
[WORKED EXAMPLE 3 - not part of the fan's conversation]
CONTEXT
QUESTION: What was Norris's best lap time at Silverstone in 2023?
INTENT: driver_performance
ENTITIES: driver: Lando Norris; circuit: Silverstone Circuit; season: 2023
SCOPE: One driver's record at one circuit (starts, wins, podiums, best finish, average finish).
NOTES:
- none
RESULTS (from the Formula 1 knowledge graph):
[driver_at_circuit]
  {"Driver": "Lando Norris", "Circuit": "Silverstone Circuit", "Entries": 1, "Starts": 1, "Wins": 0, "Podiums": 1, "Best_Finish": 2, "Avg_Finish": 2.0, "Points": 18.0, "First_Year": 2023, "Last_Year": 2023}

TASK
Answer the fan's QUESTION using ONLY the CONTEXT above.
1. COVERAGE CHECK FIRST. Split the question into the things it asks for. For each one, find the RESULTS
   column that holds it. A column may not stand in for a different quantity (Wins is not laps led,
   Avg_Stops_Per_Race is a number of stops, not a duration, Race_Time of the winner is not a margin).
   If any part has no column, your FIRST sentence must be: "The knowledge graph results don't include <that part>."
   Then answer the parts that RESULTS do cover.
2. Use only the facts in RESULTS (and the names in ENTITIES). Never use your own Formula 1 knowledge.
3. Quote every number exactly as it appears in RESULTS. Do not round it, convert it or calculate a new number.
4. Do not add any count, name, team, date or race that is not in the CONTEXT.
5. Mention the scope of the figures in a short phrase, using SCOPE (for example "Grand Prix points only, no sprints").
6. Be conversational but precise: 1 to 3 sentences. If several rows matter, you may list them briefly. No tables, no headings.
```

**assistant**
```
The knowledge graph results don't include lap times, so I can't tell you his best lap. What they do show is that Lando Norris finished 2nd at Silverstone in 2023, scoring 18.0 points (Grand Prix results only).
```

**user**
```
[THE FAN'S REAL QUESTION - ignore the examples' facts]
CONTEXT
QUESTION: How many wins did Hamilton have at Silverstone before 2020?
INTENT: driver_performance
ENTITIES: driver: Lewis Hamilton; circuit: Silverstone Circuit; seasons: …–2019
SCOPE: One driver's record at one circuit. Starts exclude 'Did not qualify', 'Did not prequalify' and 'Withdrew'; a shared drive counts as one start; Avg_Finish = mean positionOrder over starts; points exclude sprints.
NOTES:
- 'hamilton' read as Lewis Hamilton (2007–2024); also matches Duncan Hamilton (1951–1953).
RESULTS (from the Formula 1 knowledge graph):
[driver_at_circuit]
  {"Driver": "Lewis Hamilton", "Circuit": "Silverstone Circuit", "Entries": 13, "Starts": 13, "Wins": 6, "Podiums": 9, "Best_Finish": 1, "Avg_Finish": 3.46, "Points": 206.0, "First_Year": 2007, "Last_Year": 2019}

TASK
Answer the fan's QUESTION using ONLY the CONTEXT above.
1. COVERAGE CHECK FIRST. Split the question into the things it asks for. For each one, find the RESULTS
   column that holds it. A column may not stand in for a different quantity (Wins is not laps led,
   Avg_Stops_Per_Race is a number of stops, not a duration, Race_Time of the winner is not a margin).
   If any part has no column, your FIRST sentence must be: "The knowledge graph results don't include <that part>."
   Then answer the parts that RESULTS do cover.
2. Use only the facts in RESULTS (and the names in ENTITIES). Never use your own Formula 1 knowledge.
3. Quote every number exactly as it appears in RESULTS. Do not round it, convert it or calculate a new number.
4. Do not add any count, name, team, date or race that is not in the CONTEXT.
5. Mention the scope of the figures in a short phrase, using SCOPE (for example "Grand Prix points only, no sprints").
6. Be conversational but precise: 1 to 3 sentences. If several rows matter, you may list them briefly. No tables, no headings.
```
