"""
Intent catalogue - the contract between intent classification (Member 1), retrieval (Member 2),
the LLM layer (Member 3) and the app (Member 4).

11 intents = 9 retrieval intents + podium_prediction + out_of_scope.
Brief requirements and where they are met:
  * >= 10 intents, at least one per row of the brief's table ......... all 7 rows + 2 extra
  * >= 3 intents crossing 2+ hops .................................... driver_performance,
        constructor_performance, head_to_head, circuit_facts, season_history, qualifying_grid
  * >= 2 intents taking more than one entity ......................... driver_performance
        (driver + circuit + seasons), head_to_head (2 drivers + team), constructor_performance
        (team + seasons), race_results (Grand Prix + year)
  * >= 6 new relative to the Milestone 2 queries ..................... race_results,
        circuit_facts, qualifying_grid, pit_stops, driver_profile, season_history
        (standings / overview are new; team changes is one of its four question types)
  * each intent handles 4 DIFFERENT question types ................... see QUESTION_TYPES

SLOTS (what entity extraction must output; every value is already resolved to an id):
  driverId, driverId2    int   Driver.driverId   (2nd driver only for head_to_head)
  constructorId          int   Constructor.constructorId
  circuitId              int   Circuit.circuitId
  raceName               str   exact Race.name, e.g. "German Grand Prix" ("German GP" -> normalised)
  year                   int   one season ("in 2021")
  yearFrom, yearTo       int   a range ("between 2014 and 2021", "since 2014", "before 2020" -> yearTo=2019)
  position               int   a finishing position the user asks about ("who finished 5th")
  limit                  int   "top 5" -> 5
The router turns year into yearFrom = yearTo = year where a template needs a range.
"""

RETRIEVAL_INTENTS = [
    "driver_performance", "constructor_performance", "head_to_head", "race_results",
    "circuit_facts", "qualifying_grid", "pit_stops", "season_history", "driver_profile",
]
ALL_INTENTS = RETRIEVAL_INTENTS + ["podium_prediction", "out_of_scope"]

INTENTS = {
    "driver_performance": {
        "brief_row": "Driver performance",
        "description": "Statistics of ONE driver: points, wins, podiums, poles or average finish "
                       "in a season, a range of seasons, a whole career, or at one circuit.",
        "slots_required": ["driverId"],
        "slots_optional": ["circuitId", "year", "yearFrom", "yearTo"],
        "examples": [
            "How many podiums did Leclerc get in 2022?",
            "How many points did Alonso score in 2023?",
            "How many wins did Hamilton have at Silverstone before 2020?",
            "What was Norris's average finish at Monaco?",
            "Show Verstappen's wins season by season from 2019 to 2023",
            "How many races did Vettel win in his career?",
        ],
    },
    "constructor_performance": {
        "brief_row": "Constructor performance",
        "description": "Statistics of ONE team: points, wins, podium finishes or reliability "
                       "(share of classified finishes) over a season or a period.",
        "slots_required": ["constructorId"],
        "slots_optional": ["year", "yearFrom", "yearTo"],
        "examples": [
            "How reliable was Williams between 2014 and 2021?",
            "How many points did Ferrari score in 2022?",
            "How many races has McLaren won since 2010?",
            "Show Red Bull's points per season from 2010 to 2014",
            "What share of Haas entries finished the race in 2018?",
            "How many podiums did Mercedes get in 2016?",
        ],
    },
    "head_to_head": {
        "brief_row": "Head-to-head",
        "description": "Compare TWO drivers in the races they both entered (as teammates first): "
                       "who finished ahead more often, shared races, points.",
        "slots_required": ["driverId", "driverId2"],
        "slots_optional": ["constructorId", "year", "yearFrom", "yearTo"],
        "examples": [
            "Who finished ahead more often, Norris or Ricciardo at McLaren?",
            "Compare Hamilton and Bottas as teammates",
            "Hamilton vs Rosberg head to head",
            "Did Vettel or Leclerc finish ahead more often in 2020?",
            "How many races did Perez and Verstappen share at Red Bull?",
            "Who beat whom more often, Alonso or Raikkonen?",
        ],
    },
    "race_results": {
        "brief_row": "Race and circuit facts",
        "description": "What happened in ONE specific race (Grand Prix + year): winner, podium, "
                       "who finished in a given position, full results, fastest lap.",
        "slots_required": ["year", "raceName|circuitId"],
        "slots_optional": ["position", "driverId", "limit"],
        "examples": [
            "Who won the 2019 German Grand Prix?",
            "Who was on the podium at the 2021 Abu Dhabi Grand Prix?",
            "Who finished fifth at Monza in 2020?",
            "Who set the fastest lap in the 2023 British Grand Prix?",
            "Give me the top 10 of the 2008 Brazilian Grand Prix",
            "Where did Hamilton finish in the 2021 Saudi Arabian Grand Prix?",
        ],
    },
    "circuit_facts": {
        "brief_row": "Race and circuit facts",
        "description": "Facts about ONE circuit: where it is, how many races it has held and when, "
                       "and which drivers won there most.",
        "slots_required": ["circuitId"],
        "slots_optional": ["year", "yearFrom", "yearTo"],
        "examples": [
            "Where is the Hungaroring?",
            "How many Grands Prix have been held at Spa?",
            "Who has won the most races at Monaco?",
            "When was the first race at Suzuka?",
            "Which drivers won at Interlagos since 2000?",
            "In which country is Yas Marina?",
        ],
    },
    "qualifying_grid": {
        "brief_row": "Qualifying and grid",
        "description": "Qualifying and starting grid: pole positions, qualifying order of a race, "
                       "places gained from the grid, Q3 appearances, a season's pole count.",
        "slots_required": ["raceName|circuitId+year | driverId | year"],
        "slots_optional": ["limit"],
        "examples": [
            "Which driver gained the most places from the grid at Monza in 2021?",
            "Who took pole for the 2022 Monaco Grand Prix?",
            "How many pole positions did Leclerc get in 2022?",
            "How many times did Albon reach Q3 in 2023?",
            "Who had the most poles in 2014?",
            "How many places did Perez gain on average in 2022?",
        ],
    },
    "pit_stops": {
        "brief_row": "Pit stops and strategy",
        "description": "Pit stops: fastest stops in a race, number of stops per driver, "
                       "average stops, a driver's pit-stop record over a season.",
        "slots_required": ["raceName|circuitId+year | driverId"],
        "slots_optional": ["limit"],
        "examples": [
            "What was the fastest pit stop at the 2023 Qatar Grand Prix?",
            "How many pit stops did each driver make in the 2021 Hungarian Grand Prix?",
            "What was the average number of stops at the 2022 Dutch Grand Prix?",
            "How many times did Russell pit in 2023?",
            "How many stops did Norris make at the 2024 Miami Grand Prix?",
            "Which driver stopped the most in the 2016 Monaco race?",
        ],
    },
    "season_history": {
        "brief_row": "Season and history",
        "description": "Whole-season questions: points leader / standings of drivers or "
                       "constructors, how many races or drivers a season had, which drivers "
                       "changed teams between two seasons.",
        "slots_required": ["year | yearFrom+yearTo"],
        "slots_optional": ["limit"],
        "examples": [
            "Which drivers changed teams between 2020 and 2021?",
            "Who scored the most points in 2016?",
            "Which constructor scored the most points in 2009?",
            "How many drivers raced in 2012?",
            "Show the top 5 drivers by points in 1998",
            "How many races were held in 2021?",
        ],
    },
    "driver_profile": {
        "brief_row": "(extra intent)",
        "description": "Who a driver is: nationality, date of birth, code, permanent number, "
                       "career span and the teams he drove for.",
        "slots_required": ["driverId"],
        "slots_optional": [],
        "examples": [
            "Who is Oscar Piastri?",
            "What nationality is Hulkenberg?",
            "When was Fernando Alonso born?",
            "Which teams did Sergio Perez drive for?",
            "What is Lando Norris's car number?",
            "Tell me about Kimi Raikkonen",
        ],
    },
    "podium_prediction": {
        "brief_row": "(required separate intent)",
        "description": "Predict whether a driver will finish on the podium in a race, from "
                       "pre-race information (grid, qualifying, form).",
        "slots_required": ["driverId"],
        "slots_optional": ["raceName", "circuitId", "year", "grid", "quali_pos"],
        "examples": [
            "Predict Norris at the 2024 Miami Grand Prix",
            "Will Leclerc finish on the podium in Monaco 2024 starting from pole?",
            "What are Hamilton's podium chances at Silverstone 2023 from P5?",
            "Podium probability for Piastri starting 3rd",
            "Is Sainz likely to get a top-three finish at the 2024 Australian Grand Prix?",
            "Run the podium model for Russell in Las Vegas 2023",
        ],
    },
    "out_of_scope": {
        "brief_row": "(required)",
        "description": "Anything the graph cannot answer: other sports, weather, lap-by-lap "
                       "data, salaries, sprint races, standings tables, opinions, non-F1 topics.",
        "slots_required": [],
        "slots_optional": [],
        "examples": [
            "What is the weather in Cairo tomorrow?",
            "Who won the 2022 FIFA World Cup?",
            "How much does Verstappen earn per year?",
            "What was Hamilton's lap time on lap 23 at Silverstone 2020?",
            "Who won the sprint race in Brazil 2023?",
            "Write me a poem about racing",
        ],
    },
}

# Four DIFFERENT question types per intent (brief: "not 4 paraphrases of the same question").
# template = what the router runs. Use these in the report's "Question types" table.
QUESTION_TYPES = {
    "driver_performance": [
        ("Season totals", "How many podiums did Leclerc get in 2022?", "driver_season_stats"),
        ("Career totals", "How many races did Vettel win in his career?", "driver_season_stats"),
        ("Record at a circuit", "How many wins did Hamilton have at Silverstone before 2020?", "driver_at_circuit"),
        ("Season-by-season breakdown", "Show Verstappen's points per season from 2019 to 2023", "driver_stats_by_season"),
    ],
    "constructor_performance": [
        ("Reliability over a period", "How reliable was Williams between 2014 and 2021?", "constructor_stats"),
        ("Season points", "How many points did Ferrari score in 2022?", "constructor_stats"),
        ("Wins over a period", "How many races has McLaren won since 2010?", "constructor_stats"),
        ("Per-season breakdown", "Show Red Bull's points per season from 2010 to 2014", "constructor_stats_by_season"),
    ],
    "head_to_head": [
        ("Teammates at a named team", "Who finished ahead more often, Norris or Ricciardo at McLaren?", "head_to_head_teammates"),
        ("Teammates, all teams", "Compare Hamilton and Bottas as teammates", "head_to_head_teammates"),
        ("Teammates in one season", "Did Vettel or Leclerc finish ahead more often in 2020?", "head_to_head_teammates"),
        ("Rivals who were never teammates", "Hamilton vs Verstappen head to head", "head_to_head_all_races (fallback)"),
    ],
    "race_results": [
        ("Race winner", "Who won the 2019 German Grand Prix?", "race_result (maxPosition 1)"),
        ("Podium", "Who was on the podium at the 2021 Abu Dhabi Grand Prix?", "race_result (maxPosition 3)"),
        ("Driver in a position / a driver's finish", "Who finished fifth at Monza in 2020?", "race_result (position 5)"),
        ("Fastest lap", "Who set the fastest lap in the 2023 British Grand Prix?", "race_fastest_lap"),
    ],
    "circuit_facts": [
        ("Location", "Where is the Hungaroring?", "circuit_info"),
        ("Races held", "How many Grands Prix have been held at Spa?", "circuit_info"),
        ("First / last race", "When was the first race at Suzuka?", "circuit_info"),
        ("Most successful drivers", "Who has won the most races at Monaco?", "circuit_top_winners"),
    ],
    "qualifying_grid": [
        ("Places gained in a race", "Which driver gained the most places from the grid at Monza in 2021?", "race_grid_gains"),
        ("Pole / qualifying order of a race", "Who took pole for the 2022 Monaco Grand Prix?", "race_qualifying"),
        ("Driver poles and Q3 appearances", "How many times did Albon reach Q3 in 2023?", "driver_qualifying_summary"),
        ("Season pole count", "Who had the most poles in 2014?", "season_poles"),
    ],
    "pit_stops": [
        ("Fastest stops in a race", "What was the fastest pit stop at the 2023 Qatar Grand Prix?", "race_fastest_pitstops"),
        ("Stops per driver in a race", "How many pit stops did each driver make in the 2021 Hungarian Grand Prix?", "race_stops_per_driver"),
        ("Average stops in a race", "What was the average number of stops at the 2022 Dutch Grand Prix?", "race_pitstop_summary"),
        ("Driver's stops over a season", "How many times did Russell pit in 2023?", "driver_pitstop_summary"),
    ],
    "season_history": [
        ("Points leader", "Who scored the most points in 2016?", "season_driver_table"),
        ("Constructor ranking", "Which constructor scored the most points in 2009?", "season_constructor_table"),
        ("Season size", "How many drivers raced in 2012?", "season_overview"),
        ("Team changes", "Which drivers changed teams between 2020 and 2021?", "team_changes"),
    ],
    "driver_profile": [
        ("Nationality", "What nationality is Hulkenberg?", "driver_profile"),
        ("Date of birth", "When was Fernando Alonso born?", "driver_profile"),
        ("Teams driven for", "Which teams did Sergio Perez drive for?", "driver_profile"),
        ("Car number / code", "What is Lando Norris's car number?", "driver_profile"),
    ],
}

OUT_OF_SCOPE_MESSAGE = ("I don't have the knowledge to answer that. I can answer questions about "
                        "Formula 1 drivers, teams, races, circuits, qualifying, pit stops and seasons "
                        "from 1950 to 2024, and predict podium chances.")
EMPTY_RESULT_MESSAGE = "The knowledge graph has no data for that question."
