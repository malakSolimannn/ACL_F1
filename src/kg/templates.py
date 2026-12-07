"""
Graph retrieval layer - the library of parameterised Cypher templates (Milestone 3, Section 2).

Rules every template follows (the brief, Section 2.b):
  * Deterministic, written by us. The language model never writes Cypher.
  * User values enter ONLY as $parameters. No string concatenation of user text, ever.
  * Milestone 2 schema and relationship directions, unchanged:
        (Race)-[:AT_CIRCUIT]->(Circuit)        (Race)-[:IN_SEASON]->(Season)
        (Result)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR|HAS_STATUS]->(...)
        (Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->(...)
        (PitStop)-[:FOR_RACE|BY_DRIVER]->(...)
  * Named output columns (AS ...).
  * Every template ends with LIMIT or with an aggregation, so the LLM context stays small.

Shared conventions (same as Milestone 2):
  * win      = Result.position = 1
  * podium   = Result.position <= 3   (position is omitted for unclassified drivers)
  * start    = a Result whose status is not 'Did not qualify', 'Did not prequalify' or 'Withdrew'
  * classified finish = status 'Finished' or starting with '+'
  * points   = Grand Prix points only (sprint results are not in the graph)

Optional filters use "$p IS NULL OR ..." so one template serves many questions:
  $yearFrom / $yearTo  -> season range (both inclusive)
  $beforeDate          -> only races strictly before this date (used by the prediction explainer)
"""
from dataclasses import dataclass, field

NON_STARTS = ["Did not qualify", "Did not prequalify", "Withdrew"]


@dataclass(frozen=True)
class Template:
    name: str
    intent: str
    description: str          # what the rows mean (also shown to the LLM as the scope note)
    cypher: str
    params: tuple             # every $parameter the query uses (all are always sent; unused = None)
    required: tuple           # parameters that must not be None
    hops: str                 # path the query traverses, for the report table
    graph: bool = False       # True -> rows are concrete nodes/edges, UI must draw the subgraph
    subgraph: str = ""        # query returning the nodes and relationships behind the rows
    defaults: dict = field(default_factory=dict)


T = {}


def _add(t: Template):
    assert t.name not in T, t.name
    T[t.name] = t


# =============================================================================
# 1. DRIVER PERFORMANCE
# =============================================================================
_add(Template(
    name="driver_season_stats",
    intent="driver_performance",
    description="One driver's Grand Prix totals over a season or a range of seasons "
                "(points exclude sprints; Podiums = position 1-3; Pole_Position_Starts = grid 1; "
                "Avg_Finish uses positionOrder over all entries).",
    cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE ($yearFrom IS NULL OR s.year >= $yearFrom)
  AND ($yearTo IS NULL OR s.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
WITH d,
     min(s.year) AS First_Season,
     max(s.year) AS Last_Season,
     count(DISTINCT r) AS Races_Entered,
     sum(res.points) AS Points,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
     sum(CASE WHEN res.grid = 1 THEN 1 ELSE 0 END) AS Pole_Position_Starts,
     avg(res.positionOrder) AS Avg_Finish
RETURN d.forename + ' ' + d.surname AS Driver,
       First_Season, Last_Season, Races_Entered, Points, Wins, Podiums,
       Pole_Position_Starts, round(Avg_Finish, 2) AS Avg_Finish
""",
    params=("driverId", "yearFrom", "yearTo", "beforeDate"),
    required=("driverId",),
    hops="Driver<-Result->Race->Season (3 hops)",
))

_add(Template(
    name="driver_stats_by_season",
    intent="driver_performance",
    description="One driver's Grand Prix totals, one row per season (points exclude sprints).",
    cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE ($yearFrom IS NULL OR s.year >= $yearFrom)
  AND ($yearTo IS NULL OR s.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
WITH d, s.year AS Season,
     count(DISTINCT r) AS Races_Entered,
     sum(res.points) AS Points,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS Podiums
RETURN d.forename + ' ' + d.surname AS Driver, Season, Races_Entered, Points, Wins, Podiums
ORDER BY Season ASC
LIMIT 30
""",
    params=("driverId", "yearFrom", "yearTo", "beforeDate"),
    required=("driverId",),
    hops="Driver<-Result->Race->Season (3 hops)",
))

_add(Template(
    name="driver_at_circuit",
    intent="driver_performance",
    description="One driver's record at one circuit. Starts exclude 'Did not qualify', "
                "'Did not prequalify' and 'Withdrew'; a shared drive counts as one start; "
                "Avg_Finish = mean positionOrder over starts; points exclude sprints.",
    cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuitId})
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH d, c, r, res,
     NOT st.status IN ['Did not qualify', 'Did not prequalify', 'Withdrew'] AS started
WITH d, c,
     count(DISTINCT r) AS Entries,
     count(DISTINCT CASE WHEN started THEN r END) AS Starts,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
     min(res.position) AS Best_Finish,
     avg(CASE WHEN started THEN res.positionOrder END) AS Avg_Finish,
     sum(res.points) AS Points,
     min(r.year) AS First_Year,
     max(r.year) AS Last_Year
RETURN d.forename + ' ' + d.surname AS Driver, c.circuit_name AS Circuit,
       Entries, Starts, Wins, Podiums, Best_Finish, round(Avg_Finish, 2) AS Avg_Finish,
       Points, First_Year, Last_Year
""",
    params=("driverId", "circuitId", "yearFrom", "yearTo", "beforeDate"),
    required=("driverId", "circuitId"),
    hops="Driver<-Result->Race->Circuit, Result->Status (4 hops)",
))

# =============================================================================
# 2. CONSTRUCTOR PERFORMANCE
# =============================================================================
_add(Template(
    name="constructor_stats",
    intent="constructor_performance",
    description="One constructor's totals over a period. Entries = car entries (Result nodes); "
                "Classified = status 'Finished' or '+N Lap(s)'; Reliability = Classified / Entries (0-1); "
                "points exclude sprints. A renamed team is a different constructor.",
    cypher="""
MATCH (c:Constructor {constructorId: $constructorId})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH c,
     min(r.year) AS First_Season,
     max(r.year) AS Last_Season,
     count(DISTINCT r) AS Races,
     count(res) AS Entries,
     sum(res.points) AS Points,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS Podium_Finishes,
     sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS Classified
RETURN c.constructor_name AS Constructor, First_Season, Last_Season, Races, Entries,
       Points, Wins, Podium_Finishes, Classified,
       round(toFloat(Classified) / Entries, 4) AS Reliability
""",
    params=("constructorId", "yearFrom", "yearTo", "beforeDate"),
    required=("constructorId",),
    hops="Constructor<-Result->Race, Result->Status (3 hops)",
))

_add(Template(
    name="constructor_stats_by_season",
    intent="constructor_performance",
    description="One constructor's totals, one row per season (points exclude sprints; "
                "Reliability = classified finishes / entries).",
    cypher="""
MATCH (c:Constructor {constructorId: $constructorId})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE ($yearFrom IS NULL OR s.year >= $yearFrom)
  AND ($yearTo IS NULL OR s.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH c, s.year AS Season,
     count(res) AS Entries,
     sum(res.points) AS Points,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS Classified
RETURN c.constructor_name AS Constructor, Season, Entries, Points, Wins, Classified,
       round(toFloat(Classified) / Entries, 4) AS Reliability
ORDER BY Season ASC
LIMIT 30
""",
    params=("constructorId", "yearFrom", "yearTo", "beforeDate"),
    required=("constructorId",),
    hops="Constructor<-Result->Race->Season, Result->Status (4 hops)",
))

# =============================================================================
# 3. HEAD-TO-HEAD
# =============================================================================
_add(Template(
    name="head_to_head_teammates",
    intent="head_to_head",
    description="Two drivers in races where both drove for the SAME constructor, one row per "
                "constructor. 'Ahead' compares positionOrder; points exclude sprints.",
    cypher="""
MATCH (a:Driver {driverId: $driverId})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driverId2})
MATCH (ra)-[:FOR_CONSTRUCTOR]->(c:Constructor)<-[:FOR_CONSTRUCTOR]-(rb)
WHERE ($constructorId IS NULL OR c.constructorId = $constructorId)
  AND ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
WITH a, b, c,
     min(r.year) AS First_Season,
     max(r.year) AS Last_Season,
     count(DISTINCT r) AS Shared_Races,
     sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS A_Ahead,
     sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS B_Ahead,
     sum(ra.points) AS A_Points,
     sum(rb.points) AS B_Points
RETURN a.forename + ' ' + a.surname AS Driver_A, b.forename + ' ' + b.surname AS Driver_B,
       c.constructor_name AS Constructor, First_Season, Last_Season, Shared_Races,
       A_Ahead AS Driver_A_Ahead, B_Ahead AS Driver_B_Ahead,
       A_Points AS Driver_A_Points, B_Points AS Driver_B_Points
ORDER BY Shared_Races DESC, Constructor ASC
LIMIT 10
""",
    params=("driverId", "driverId2", "constructorId", "yearFrom", "yearTo", "beforeDate"),
    required=("driverId", "driverId2"),
    hops="Driver<-Result->Race<-Result->Driver, both Results->Constructor (6 hops)",
    graph=True,
    subgraph="""
MATCH (a:Driver {driverId: $driverId})<-[e1:BY_DRIVER]-(ra:Result)-[e2:FOR_RACE]->(r:Race)<-[e3:FOR_RACE]-(rb:Result)-[e4:BY_DRIVER]->(b:Driver {driverId: $driverId2})
MATCH (ra)-[e5:FOR_CONSTRUCTOR]->(c:Constructor)<-[e6:FOR_CONSTRUCTOR]-(rb)
WHERE ($constructorId IS NULL OR c.constructorId = $constructorId)
  AND ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
RETURN a, b, c, r, ra, rb, e1, e2, e3, e4, e5, e6
ORDER BY r.date DESC
LIMIT 5
""",
))

_add(Template(
    name="head_to_head_all_races",
    intent="head_to_head",
    description="Two drivers in every race both entered, whatever their teams "
                "(used when they were never teammates). 'Ahead' compares positionOrder.",
    cypher="""
MATCH (a:Driver {driverId: $driverId})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driverId2})
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
WITH a, b,
     min(r.year) AS First_Season,
     max(r.year) AS Last_Season,
     count(DISTINCT r) AS Shared_Races,
     sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS A_Ahead,
     sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS B_Ahead,
     sum(ra.points) AS A_Points,
     sum(rb.points) AS B_Points
RETURN a.forename + ' ' + a.surname AS Driver_A, b.forename + ' ' + b.surname AS Driver_B,
       First_Season, Last_Season, Shared_Races,
       A_Ahead AS Driver_A_Ahead, B_Ahead AS Driver_B_Ahead,
       A_Points AS Driver_A_Points, B_Points AS Driver_B_Points
""",
    params=("driverId", "driverId2", "yearFrom", "yearTo", "beforeDate"),
    required=("driverId", "driverId2"),
    hops="Driver<-Result->Race<-Result->Driver (4 hops)",
))

# =============================================================================
# 4. RACE RESULTS
# =============================================================================
_add(Template(
    name="resolve_race",
    intent="_lookup",
    description="Find the race a user means, by Grand Prix name and/or circuit, and season.",
    cypher="""
MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE ($year IS NULL OR r.year = $year)
  AND ($raceName IS NULL OR toLower(r.name) = toLower($raceName))
  AND ($circuitId IS NULL OR c.circuitId = $circuitId)
RETURN r.raceId AS raceId, r.name AS Race, r.year AS Year, r.round AS Round,
       r.date AS Date, c.circuit_name AS Circuit
ORDER BY r.date ASC
LIMIT 10
""",
    params=("raceName", "circuitId", "year"),
    required=(),
    hops="Race->Circuit (1 hop)",
))

_add(Template(
    name="race_result",
    intent="race_results",
    description="Classification of one race ordered by finishing order (positionOrder). "
                "Points are Grand Prix points; Status explains a retirement.",
    cypher="""
MATCH (r:Race {raceId: $raceId})-[:AT_CIRCUIT]->(c:Circuit)
MATCH (res:Result)-[:FOR_RACE]->(r)
MATCH (res)-[:BY_DRIVER]->(d:Driver)
WHERE res.positionOrder <= $maxPosition
  AND ($position IS NULL OR res.positionOrder = $position)
  AND ($driverId IS NULL OR d.driverId = $driverId)
MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
MATCH (res)-[:HAS_STATUS]->(st:Status)
RETURN r.name AS Race, r.year AS Year, r.date AS Date, c.circuit_name AS Circuit,
       res.positionOrder AS Finish, res.positionText AS Position_Text,
       d.forename + ' ' + d.surname AS Driver, k.constructor_name AS Constructor,
       res.grid AS Grid, res.points AS Points, st.status AS Status, res.time AS Race_Time
ORDER BY Finish ASC
LIMIT 25
""",
    params=("raceId", "maxPosition", "position", "driverId"),
    required=("raceId", "maxPosition"),
    hops="Race->Circuit, Result->Race/Driver/Constructor/Status (5 hops)",
    graph=True,
    defaults={"maxPosition": 3},
    subgraph="""
MATCH (r:Race {raceId: $raceId})-[e1:AT_CIRCUIT]->(c:Circuit)
MATCH (res:Result)-[e2:FOR_RACE]->(r)
MATCH (res)-[e3:BY_DRIVER]->(d:Driver)
WHERE res.positionOrder <= $maxPosition
  AND ($position IS NULL OR res.positionOrder = $position)
  AND ($driverId IS NULL OR d.driverId = $driverId)
MATCH (res)-[e4:FOR_CONSTRUCTOR]->(k:Constructor)
MATCH (res)-[e5:HAS_STATUS]->(st:Status)
RETURN r, c, res, d, k, st, e1, e2, e3, e4, e5
ORDER BY res.positionOrder ASC
LIMIT 10
""",
))

_add(Template(
    name="race_fastest_lap",
    intent="race_results",
    description="Fastest laps of one race (Result.rank = fastest-lap rank; recorded from 2004).",
    cypher="""
MATCH (r:Race {raceId: $raceId})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.rank IS NOT NULL AND res.rank > 0
MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
RETURN r.name AS Race, r.year AS Year, res.rank AS Fastest_Lap_Rank,
       d.forename + ' ' + d.surname AS Driver, k.constructor_name AS Constructor,
       res.fastestLapTime AS Lap_Time, res.fastestLap AS On_Lap,
       res.fastestLapSpeed AS Avg_Speed_kph
ORDER BY Fastest_Lap_Rank ASC
LIMIT 3
""",
    params=("raceId",),
    required=("raceId",),
    hops="Race<-Result->Driver, Result->Constructor (3 hops)",
    graph=True,
    subgraph="""
MATCH (r:Race {raceId: $raceId})<-[e1:FOR_RACE]-(res:Result)-[e2:BY_DRIVER]->(d:Driver)
WHERE res.rank IS NOT NULL AND res.rank > 0
MATCH (res)-[e3:FOR_CONSTRUCTOR]->(k:Constructor)
RETURN r, res, d, k, e1, e2, e3
ORDER BY res.rank ASC
LIMIT 3
""",
))

# =============================================================================
# 5. CIRCUIT FACTS
# =============================================================================
_add(Template(
    name="circuit_info",
    intent="circuit_facts",
    description="Where a circuit is and how many World Championship races it has held "
                "(in the selected period, if any).",
    cypher="""
MATCH (c:Circuit {circuitId: $circuitId})
OPTIONAL MATCH (r:Race)-[:AT_CIRCUIT]->(c)
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
WITH c, r ORDER BY r.date ASC
WITH c, count(r) AS Races_Held, min(r.year) AS First_Year, max(r.year) AS Last_Year,
     collect(DISTINCT r.name) AS Race_Names
RETURN c.circuit_name AS Circuit, c.circuit_loc AS Location, c.circuit_country AS Country,
       c.lat AS Latitude, c.lng AS Longitude, c.alt AS Altitude_m,
       Races_Held, First_Year, Last_Year, Race_Names[..5] AS Race_Names
""",
    params=("circuitId", "yearFrom", "yearTo", "beforeDate"),
    required=("circuitId",),
    hops="Circuit<-Race (1 hop)",
))

_add(Template(
    name="circuit_top_winners",
    intent="circuit_facts",
    description="Drivers with the most Grand Prix wins at one circuit (in the selected period).",
    cypher="""
MATCH (c:Circuit {circuitId: $circuitId})<-[:AT_CIRCUIT]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.position = 1
  AND ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
WITH c, d, r ORDER BY r.year ASC
WITH c, d, count(DISTINCT r) AS Wins, collect(DISTINCT r.year) AS Winning_Years
RETURN c.circuit_name AS Circuit, d.forename + ' ' + d.surname AS Driver, Wins, Winning_Years
ORDER BY Wins DESC, Driver ASC
LIMIT 5
""",
    params=("circuitId", "yearFrom", "yearTo", "beforeDate"),
    required=("circuitId",),
    hops="Circuit<-Race<-Result->Driver (3 hops)",
    graph=True,
    subgraph="""
MATCH (c:Circuit {circuitId: $circuitId})<-[e1:AT_CIRCUIT]-(r:Race)<-[e2:FOR_RACE]-(res:Result)-[e3:BY_DRIVER]->(d:Driver)
WHERE res.position = 1
  AND ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
RETURN c, r, res, d, e1, e2, e3
ORDER BY r.date DESC
LIMIT 10
""",
))

# =============================================================================
# 6. QUALIFYING AND GRID
# =============================================================================
_add(Template(
    name="race_qualifying",
    intent="qualifying_grid",
    description="Qualifying order of one race (Qualifying nodes exist from 1994, complete from 2003; "
                "Q2/Q3 exist only in knockout formats). Grid = actual start slot after penalties; "
                "Finish = positionOrder.",
    cypher="""
MATCH (r:Race {raceId: $raceId})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE q.position <= $maxPosition
  AND ($driverId IS NULL OR d.driverId = $driverId)
MATCH (q)-[:FOR_CONSTRUCTOR]->(k:Constructor)
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r)
WITH r, q, d, k, min(res.grid) AS Grid, min(res.positionOrder) AS Finish
RETURN r.name AS Race, r.year AS Year, q.position AS Quali_Pos,
       d.forename + ' ' + d.surname AS Driver, k.constructor_name AS Constructor,
       q.q1 AS Q1, q.q2 AS Q2, q.q3 AS Q3, Grid, Finish
ORDER BY Quali_Pos ASC
LIMIT 25
""",
    params=("raceId", "maxPosition", "driverId"),
    required=("raceId", "maxPosition"),
    hops="Race<-Qualifying->Driver/Constructor, Driver<-Result->Race (5 hops)",
    graph=True,
    defaults={"maxPosition": 10},
    subgraph="""
MATCH (r:Race {raceId: $raceId})<-[e1:FOR_RACE]-(q:Qualifying)-[e2:BY_DRIVER]->(d:Driver)
WHERE q.position <= $maxPosition
  AND ($driverId IS NULL OR d.driverId = $driverId)
MATCH (q)-[e3:FOR_CONSTRUCTOR]->(k:Constructor)
RETURN r, q, d, k, e1, e2, e3
ORDER BY q.position ASC
LIMIT 10
""",
))

_add(Template(
    name="race_grid_order",
    intent="qualifying_grid",
    description="Starting grid of one race from Result.grid (used when the race has no "
                "Qualifying nodes, e.g. before 1994). Grid 0 = no grid slot / pit-lane start.",
    cypher="""
MATCH (r:Race {raceId: $raceId})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.grid > 0 AND res.grid <= $maxPosition
  AND ($driverId IS NULL OR d.driverId = $driverId)
MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
RETURN r.name AS Race, r.year AS Year, res.grid AS Grid,
       d.forename + ' ' + d.surname AS Driver, k.constructor_name AS Constructor,
       res.positionOrder AS Finish
ORDER BY Grid ASC
LIMIT 25
""",
    params=("raceId", "maxPosition", "driverId"),
    required=("raceId", "maxPosition"),
    hops="Race<-Result->Driver/Constructor (3 hops)",
    graph=True,
    defaults={"maxPosition": 10},
    subgraph="""
MATCH (r:Race {raceId: $raceId})<-[e1:FOR_RACE]-(res:Result)-[e2:BY_DRIVER]->(d:Driver)
WHERE res.grid > 0 AND res.grid <= $maxPosition
  AND ($driverId IS NULL OR d.driverId = $driverId)
MATCH (res)-[e3:FOR_CONSTRUCTOR]->(k:Constructor)
RETURN r, res, d, k, e1, e2, e3
ORDER BY res.grid ASC
LIMIT 10
""",
))

_add(Template(
    name="race_grid_gains",
    intent="qualifying_grid",
    description="Drivers who gained the most places from their grid slot to their finishing "
                "position in one race (classified finishers with a grid slot only; "
                "pit-lane starters, grid 0, are excluded).",
    cypher="""
MATCH (r:Race {raceId: $raceId})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.grid > 0 AND res.position IS NOT NULL
MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
RETURN r.name AS Race, r.year AS Year, d.forename + ' ' + d.surname AS Driver,
       k.constructor_name AS Constructor, res.grid AS Grid, res.position AS Finish,
       res.grid - res.position AS Places_Gained
ORDER BY Places_Gained DESC, Finish ASC
LIMIT $limit
""",
    params=("raceId", "limit"),
    required=("raceId", "limit"),
    hops="Race<-Result->Driver/Constructor (3 hops)",
    graph=True,
    defaults={"limit": 5},
    subgraph="""
MATCH (r:Race {raceId: $raceId})<-[e1:FOR_RACE]-(res:Result)-[e2:BY_DRIVER]->(d:Driver)
WHERE res.grid > 0 AND res.position IS NOT NULL
MATCH (res)-[e3:FOR_CONSTRUCTOR]->(k:Constructor)
RETURN r, res, d, k, e1, e2, e3
ORDER BY res.grid - res.position DESC, res.position ASC
LIMIT $limit
""",
))

_add(Template(
    name="driver_qualifying_summary",
    intent="qualifying_grid",
    description="One driver's qualifying record from Qualifying nodes (data from 1994, complete "
                "from 2003). Poles = qualifying position 1; Q3_Appearances = sessions with a Q3 "
                "time (knockout format, 2006 onwards).",
    cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(r:Race)
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
WITH d,
     min(r.year) AS First_Season,
     max(r.year) AS Last_Season,
     count(q) AS Sessions,
     sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS Poles,
     sum(CASE WHEN q.position <= 2 THEN 1 ELSE 0 END) AS Front_Row_Qualifications,
     sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS Q3_Appearances,
     avg(q.position) AS Avg_Quali_Pos
RETURN d.forename + ' ' + d.surname AS Driver, First_Season, Last_Season, Sessions, Poles,
       Front_Row_Qualifications, Q3_Appearances, round(Avg_Quali_Pos, 2) AS Avg_Quali_Pos
""",
    params=("driverId", "yearFrom", "yearTo", "beforeDate"),
    required=("driverId",),
    hops="Driver<-Qualifying->Race (2 hops)",
))

_add(Template(
    name="driver_grid_vs_finish",
    intent="qualifying_grid",
    description="One driver's starting slot vs finishing position, over classified finishes "
                "with a grid slot. Places gained = grid - finishing position.",
    cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)
WHERE res.grid > 0 AND res.position IS NOT NULL
  AND ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
WITH d,
     min(r.year) AS First_Season,
     max(r.year) AS Last_Season,
     count(res) AS Classified_Finishes,
     avg(res.grid) AS Avg_Grid,
     avg(res.position) AS Avg_Finish,
     sum(res.grid - res.position) AS Total_Places_Gained,
     max(res.grid - res.position) AS Best_Single_Race_Gain
RETURN d.forename + ' ' + d.surname AS Driver, First_Season, Last_Season, Classified_Finishes,
       round(Avg_Grid, 2) AS Avg_Grid, round(Avg_Finish, 2) AS Avg_Finish,
       Total_Places_Gained,
       round(toFloat(Total_Places_Gained) / Classified_Finishes, 2) AS Avg_Places_Gained,
       Best_Single_Race_Gain
""",
    params=("driverId", "yearFrom", "yearTo", "beforeDate"),
    required=("driverId",),
    hops="Driver<-Result->Race (2 hops)",
))

_add(Template(
    name="season_poles",
    intent="qualifying_grid",
    description="Pole positions per driver in one season (qualifying position 1; "
                "Qualifying nodes exist from 1994).",
    cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE q.position = 1
WITH d, count(DISTINCT r) AS Poles
RETURN d.forename + ' ' + d.surname AS Driver, Poles
ORDER BY Poles DESC, Driver ASC
LIMIT 10
""",
    params=("year",),
    required=("year",),
    hops="Season<-Race<-Qualifying->Driver (3 hops)",
))

_add(Template(
    name="season_pole_starts",
    intent="qualifying_grid",
    description="Starts from grid slot 1 per driver in one season, from Result.grid "
                "(used for seasons without Qualifying nodes).",
    cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.grid = 1
WITH d, count(DISTINCT r) AS Pole_Position_Starts
RETURN d.forename + ' ' + d.surname AS Driver, Pole_Position_Starts
ORDER BY Pole_Position_Starts DESC, Driver ASC
LIMIT 10
""",
    params=("year",),
    required=("year",),
    hops="Season<-Race<-Result->Driver (3 hops)",
))

# =============================================================================
# 7. PIT STOPS AND STRATEGY  (pit-stop data starts in 2011)
# =============================================================================
_PIT_SCOPE = ("Pit-stop data exists from the 2011 season. Duration is the time recorded in "
              "the dataset for the stop (it includes driving through the pit lane, so it is "
              "around 20 s, not the 2-3 s the car is stationary).")

_add(Template(
    name="race_fastest_pitstops",
    intent="pit_stops",
    description="Fastest pit stops of one race. " + _PIT_SCOPE,
    cypher="""
MATCH (r:Race {raceId: $raceId})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds IS NOT NULL
  AND ($driverId IS NULL OR d.driverId = $driverId)
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r)
OPTIONAL MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WITH r, p, d, head(collect(k.constructor_name)) AS Constructor
RETURN r.name AS Race, r.year AS Year, d.forename + ' ' + d.surname AS Driver, Constructor,
       p.stop AS Stop_Number, p.lap AS Lap, p.duration AS Duration_s, p.milliseconds AS Duration_ms
ORDER BY Duration_ms ASC, Driver ASC
LIMIT $limit
""",
    params=("raceId", "driverId", "limit"),
    required=("raceId", "limit"),
    hops="Race<-PitStop->Driver<-Result->Constructor (4 hops)",
    graph=True,
    defaults={"limit": 5},
    subgraph="""
MATCH (r:Race {raceId: $raceId})<-[e1:FOR_RACE]-(p:PitStop)-[e2:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds IS NOT NULL
  AND ($driverId IS NULL OR d.driverId = $driverId)
RETURN r, p, d, e1, e2
ORDER BY p.milliseconds ASC
LIMIT $limit
""",
))

_add(Template(
    name="race_pitstop_summary",
    intent="pit_stops",
    description="Pit-stop totals for one race. Avg_Stops_Per_Driver is over drivers who stopped "
                "at least once. " + _PIT_SCOPE,
    cypher="""
MATCH (r:Race {raceId: $raceId})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WITH r, d, count(p) AS stops, min(p.milliseconds) AS fastest
WITH r,
     count(d) AS Drivers_Who_Stopped,
     sum(stops) AS Total_Stops,
     avg(stops) AS Avg_Stops,
     max(stops) AS Most_Stops_By_One_Driver,
     min(fastest) AS Fastest_Stop_ms
RETURN r.name AS Race, r.year AS Year, Drivers_Who_Stopped, Total_Stops,
       round(Avg_Stops, 2) AS Avg_Stops_Per_Driver, Most_Stops_By_One_Driver, Fastest_Stop_ms
""",
    params=("raceId",),
    required=("raceId",),
    hops="Race<-PitStop->Driver (2 hops)",
))

_add(Template(
    name="race_stops_per_driver",
    intent="pit_stops",
    description="Number of pit stops each driver made in one race. " + _PIT_SCOPE,
    cypher="""
MATCH (r:Race {raceId: $raceId})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE ($driverId IS NULL OR d.driverId = $driverId)
WITH r, d, p ORDER BY p.lap ASC
WITH r, d, count(p) AS Stops, min(p.milliseconds) AS Fastest_Stop_ms,
     collect(p.lap) AS Laps
RETURN r.name AS Race, r.year AS Year, d.forename + ' ' + d.surname AS Driver,
       Stops, Laps AS Stop_Laps, Fastest_Stop_ms
ORDER BY Stops DESC, Driver ASC
LIMIT 25
""",
    params=("raceId", "driverId"),
    required=("raceId",),
    hops="Race<-PitStop->Driver (2 hops)",
    graph=True,
    subgraph="""
MATCH (r:Race {raceId: $raceId})<-[e1:FOR_RACE]-(p:PitStop)-[e2:BY_DRIVER]->(d:Driver)
WHERE ($driverId IS NULL OR d.driverId = $driverId)
RETURN r, p, d, e1, e2
ORDER BY p.lap ASC
LIMIT 30
""",
))

_add(Template(
    name="driver_pitstop_summary",
    intent="pit_stops",
    description="One driver's pit stops over a period: races with stop data, total stops, "
                "average stops per race and fastest stop. " + _PIT_SCOPE,
    cypher="""
MATCH (d:Driver {driverId: $driverId})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(r:Race)
WHERE ($yearFrom IS NULL OR r.year >= $yearFrom)
  AND ($yearTo IS NULL OR r.year <= $yearTo)
  AND ($beforeDate IS NULL OR r.date < $beforeDate)
WITH d, r, count(p) AS stops, min(p.milliseconds) AS fastest
WITH d,
     min(r.year) AS First_Season,
     max(r.year) AS Last_Season,
     count(r) AS Races_With_Stops,
     sum(stops) AS Total_Stops,
     avg(stops) AS Avg_Stops,
     min(fastest) AS Fastest_Stop_ms
RETURN d.forename + ' ' + d.surname AS Driver, First_Season, Last_Season, Races_With_Stops,
       Total_Stops, round(Avg_Stops, 2) AS Avg_Stops_Per_Race, Fastest_Stop_ms
""",
    params=("driverId", "yearFrom", "yearTo", "beforeDate"),
    required=("driverId",),
    hops="Driver<-PitStop->Race (2 hops)",
))

# =============================================================================
# 8. SEASON AND HISTORY
# =============================================================================
_add(Template(
    name="season_driver_table",
    intent="season_history",
    description="Drivers ranked by Grand Prix points in one season (sprint points are not in the "
                "graph and dropped-score rules of old seasons are not applied, so this can differ "
                "from the official championship). Ties broken by wins.",
    cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WITH d,
     sum(res.points) AS Points,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS Podiums
ORDER BY Points DESC, Wins DESC, d.surname ASC
WITH collect({driver: d.forename + ' ' + d.surname, points: Points, wins: Wins, podiums: Podiums}) AS ranking
UNWIND range(0, size(ranking) - 1) AS i
RETURN i + 1 AS Rank, ranking[i].driver AS Driver, ranking[i].points AS Points,
       ranking[i].wins AS Wins, ranking[i].podiums AS Podiums
LIMIT $limit
""",
    params=("year", "limit"),
    required=("year", "limit"),
    hops="Season<-Race<-Result->Driver (3 hops)",
    defaults={"limit": 10},
))

_add(Template(
    name="season_constructor_table",
    intent="season_history",
    description="Constructors ranked by Grand Prix points in one season (sprint points not "
                "included, so this can differ from the official championship).",
    cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH c,
     sum(res.points) AS Points,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS Wins
ORDER BY Points DESC, Wins DESC, c.constructor_name ASC
WITH collect({team: c.constructor_name, points: Points, wins: Wins}) AS ranking
UNWIND range(0, size(ranking) - 1) AS i
RETURN i + 1 AS Rank, ranking[i].team AS Constructor, ranking[i].points AS Points,
       ranking[i].wins AS Wins
LIMIT $limit
""",
    params=("year", "limit"),
    required=("year", "limit"),
    hops="Season<-Race<-Result->Constructor (3 hops)",
    defaults={"limit": 10},
))

_add(Template(
    name="season_overview",
    intent="season_history",
    description="Size of one season: number of races, drivers and constructors with a race "
                "entry, and how many different drivers won a race.",
    cypher="""
MATCH (s:Season {year: $year})<-[:IN_SEASON]-(r:Race)
OPTIONAL MATCH (r)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
OPTIONAL MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WITH s,
     count(DISTINCT r) AS Races,
     count(DISTINCT d) AS Drivers,
     count(DISTINCT k) AS Constructors,
     count(DISTINCT CASE WHEN res.position = 1 THEN d END) AS Different_Winners,
     min(r.date) AS First_Race_Date,
     max(r.date) AS Last_Race_Date
RETURN s.year AS Season, Races, Drivers, Constructors, Different_Winners,
       First_Race_Date, Last_Race_Date
""",
    params=("year",),
    required=("year",),
    hops="Season<-Race<-Result->Driver/Constructor (3 hops)",
))

_add(Template(
    name="team_changes",
    intent="season_history",
    description="Drivers whose primary constructor (most race entries in a season; tie -> lower "
                "constructorId) differs between two seasons. Only drivers with entries in both "
                "seasons; constructors compared by id, so a renamed team counts as a change.",
    cypher="""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE s.year IN [$yearFrom, $yearTo]
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, s.year AS season, c, count(res) AS entries
ORDER BY entries DESC, c.constructorId ASC
WITH d, season, head(collect(c)) AS main_team
WITH d, collect({season: season, team: main_team}) AS per_season
WITH d,
     [x IN per_season WHERE x.season = $yearFrom][0].team AS team_before,
     [x IN per_season WHERE x.season = $yearTo][0].team AS team_after
WHERE team_before IS NOT NULL AND team_after IS NOT NULL
  AND team_before.constructorId <> team_after.constructorId
WITH d.forename + ' ' + d.surname AS name, team_before, team_after
ORDER BY name ASC
WITH collect({driver: name, before: team_before.constructor_name, after: team_after.constructor_name}) AS changes
UNWIND (CASE WHEN size(changes) = 0 THEN [null] ELSE changes END) AS ch
RETURN size(changes) AS Drivers_Changed, ch.driver AS Driver,
       ch.before AS Team_Before, ch.after AS Team_After
LIMIT 40
""",
    params=("yearFrom", "yearTo"),
    required=("yearFrom", "yearTo"),
    hops="Season<-Race<-Result->Driver, Result->Constructor (4 hops)",
))

# =============================================================================
# 9. DRIVER PROFILE
# =============================================================================
_add(Template(
    name="driver_profile",
    intent="driver_profile",
    description="Who a driver is (nationality, date of birth, code, number) and a career summary "
                "from the graph; Teams in order of first appearance; points exclude sprints.",
    cypher="""
MATCH (d:Driver {driverId: $driverId})
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)
OPTIONAL MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WITH d, res, r, k ORDER BY r.date ASC, k.constructor_name ASC
WITH d,
     min(r.year) AS First_Season,
     max(r.year) AS Last_Season,
     count(DISTINCT r) AS Races_Entered,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
     sum(res.points) AS Points,
     collect(DISTINCT k.constructor_name) AS Teams
RETURN d.forename + ' ' + d.surname AS Driver, d.nationality AS Nationality,
       d.dob AS Date_Of_Birth, d.code AS Code, d.number AS Permanent_Number,
       First_Season, Last_Season, Races_Entered, Wins, Podiums, Points, Teams
""",
    params=("driverId",),
    required=("driverId",),
    hops="Driver<-Result->Race, Result->Constructor (3 hops)",
))

# =============================================================================
# PREDICTION SUPPORT (Section 4): the actual finish, shown when the race is known
# =============================================================================
_add(Template(
    name="actual_finish",
    intent="podium_prediction",
    description="The real result of one driver in one race (post-race: shown next to the "
                "prediction, never used as a feature).",
    cypher="""
MATCH (r:Race {raceId: $raceId})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver {driverId: $driverId})
MATCH (res)-[:HAS_STATUS]->(st:Status)
MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
RETURN r.name AS Race, r.year AS Year, d.forename + ' ' + d.surname AS Driver,
       k.constructor_name AS Constructor, res.grid AS Grid, res.positionOrder AS Finish,
       res.positionText AS Position_Text, st.status AS Status, res.points AS Points
ORDER BY Finish ASC
LIMIT 1
""",
    params=("raceId", "driverId"),
    required=("raceId", "driverId"),
    hops="Race<-Result->Driver/Status/Constructor (4 hops)",
))

# =============================================================================
# LOOKUPS for entity extraction (Member 1). Not shown to the LLM.
# =============================================================================
_add(Template(
    name="lookup_drivers",
    intent="_lookup",
    description="All drivers with their seasons and race count, to resolve names and ask about ambiguous ones.",
    cypher="""
MATCH (d:Driver)
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(:Result)-[:FOR_RACE]->(r:Race)
WITH d, min(r.year) AS First_Season, max(r.year) AS Last_Season, count(DISTINCT r) AS Races
RETURN d.driverId AS driverId, d.forename AS forename, d.surname AS surname,
       d.code AS code, d.driverRef AS driverRef, d.nationality AS nationality,
       First_Season, Last_Season, Races
ORDER BY driverId
LIMIT 2000
""",
    params=(), required=(), hops="Driver<-Result->Race",
))

_add(Template(
    name="lookup_constructors",
    intent="_lookup",
    description="All constructors with their seasons.",
    cypher="""
MATCH (c:Constructor)
OPTIONAL MATCH (c)<-[:FOR_CONSTRUCTOR]-(:Result)-[:FOR_RACE]->(r:Race)
WITH c, min(r.year) AS First_Season, max(r.year) AS Last_Season, count(DISTINCT r) AS Races
RETURN c.constructorId AS constructorId, c.constructor_name AS name,
       c.constructorRef AS constructorRef, c.constructor_nationality AS nationality,
       First_Season, Last_Season, Races
ORDER BY constructorId
LIMIT 1000
""",
    params=(), required=(), hops="Constructor<-Result->Race",
))

_add(Template(
    name="lookup_circuits",
    intent="_lookup",
    description="All circuits with location, country and race names held there.",
    cypher="""
MATCH (c:Circuit)
OPTIONAL MATCH (r:Race)-[:AT_CIRCUIT]->(c)
WITH c, collect(DISTINCT r.name) AS race_names, min(r.year) AS First_Year,
     max(r.year) AS Last_Year, count(r) AS Races
RETURN c.circuitId AS circuitId, c.circuitRef AS circuitRef, c.circuit_name AS name,
       c.circuit_loc AS location, c.circuit_country AS country, race_names,
       First_Year, Last_Year, Races
ORDER BY circuitId
LIMIT 500
""",
    params=(), required=(), hops="Circuit<-Race",
))

_add(Template(
    name="lookup_race_names",
    intent="_lookup",
    description="Every Grand Prix name with the seasons it was held.",
    cypher="""
MATCH (r:Race)
WITH r.name AS name, min(r.year) AS First_Year, max(r.year) AS Last_Year, count(r) AS Editions,
     collect(DISTINCT r.year) AS Years
RETURN name, First_Year, Last_Year, Editions, Years
ORDER BY name
LIMIT 500
""",
    params=(), required=(), hops="Race",
))

TEMPLATES = T
