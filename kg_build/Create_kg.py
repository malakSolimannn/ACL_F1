"""
Milestone 2 - Formula 1 Knowledge Graph
Builds the KG in Neo4j from the CSV files that sit in the same directory as this script.

Run:  python Create_kg.py
Needs: pip install neo4j
Reads: config.txt (URI, USERNAME, PASSWORD, and optionally DATABASE), read by key.
"""

import csv
import os
from datetime import date

from neo4j import GraphDatabase

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "config.txt")
BATCH_SIZE = 2000

# Values that mean "missing": the literal \N and empty cells (q2/q3 in qualifying.csv)
MISSING = {"\\N", ""}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def read_config(path):
    """Read KEY=VALUE lines by key (not by line number)."""
    config = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)  # split on the first '=' only
            config[key.strip().upper()] = value.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if key not in config:
            raise ValueError(f"config.txt is missing the {key} entry")
    return config


# ---------------------------------------------------------------------------
# Type conversion: every converter returns None for a missing value,
# and None values are dropped so the property is omitted, not stored.
# ---------------------------------------------------------------------------
def _clean(value):
    if value is None:
        return None
    value = value.strip()
    return None if value in MISSING else value


def to_int(value):
    value = _clean(value)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return int(float(value))


def to_float(value):
    value = _clean(value)
    return None if value is None else float(value)


def to_str(value):
    return _clean(value)


def to_date(value):
    value = _clean(value)
    return None if value is None else date.fromisoformat(value)  # becomes a Neo4j Date


def read_csv(filename):
    path = os.path.join(BASE_DIR, filename)
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build_props(row, spec):
    """spec: list of (csv_column, property_name, converter). Missing values are omitted."""
    props = {}
    for column, prop, convert in spec:
        value = convert(row.get(column))
        if value is not None:
            props[prop] = value
    return props


# ---------------------------------------------------------------------------
# Property specifications (exact schema names and types)
# ---------------------------------------------------------------------------
DRIVER_SPEC = [
    ("driverId", "driverId", to_int),
    ("driverRef", "driverRef", to_str),
    ("number", "number", to_int),
    ("code", "code", to_str),
    ("forename", "forename", to_str),
    ("surname", "surname", to_str),
    ("dob", "dob", to_date),
    ("nationality", "nationality", to_str),
]

CONSTRUCTOR_SPEC = [
    ("constructorId", "constructorId", to_int),
    ("constructorRef", "constructorRef", to_str),
    ("name", "constructor_name", to_str),
    ("nationality", "constructor_nationality", to_str),
]

CIRCUIT_SPEC = [
    ("circuitId", "circuitId", to_int),
    ("circuitRef", "circuitRef", to_str),
    ("name", "circuit_name", to_str),
    ("location", "circuit_loc", to_str),
    ("country", "circuit_country", to_str),
    ("lat", "lat", to_float),
    ("lng", "lng", to_float),
    ("alt", "alt", to_int),
]

SEASON_SPEC = [("year", "year", to_int)]

STATUS_SPEC = [
    ("statusId", "statusId", to_int),
    ("status", "status", to_str),
]

RACE_SPEC = [
    ("raceId", "raceId", to_int),
    ("year", "year", to_int),
    ("round", "round", to_int),
    ("name", "name", to_str),
    ("date", "date", to_date),
    ("time", "time", to_str),
]

RESULT_SPEC = [
    ("resultId", "resultId", to_int),
    ("number", "number", to_int),
    ("grid", "grid", to_int),
    ("position", "position", to_int),
    ("positionText", "positionText", to_str),
    ("positionOrder", "positionOrder", to_int),
    ("points", "points", to_float),
    ("laps", "laps", to_int),
    ("time", "time", to_str),
    ("milliseconds", "milliseconds", to_int),
    ("fastestLap", "fastestLap", to_int),
    ("rank", "rank", to_int),
    ("fastestLapTime", "fastestLapTime", to_str),
    ("fastestLapSpeed", "fastestLapSpeed", to_float),
]

QUALIFYING_SPEC = [
    ("qualifyId", "qualifyId", to_int),
    ("number", "number", to_int),
    ("position", "position", to_int),
    ("q1", "q1", to_str),
    ("q2", "q2", to_str),
    ("q3", "q3", to_str),
]

PITSTOP_SPEC = [
    ("stop", "stop", to_int),
    ("lap", "lap", to_int),
    ("time", "time", to_str),
    ("duration", "duration", to_str),
    ("milliseconds", "milliseconds", to_int),
]


# ---------------------------------------------------------------------------
# Cypher. MERGE on the unique key + SET += props makes every step re-runnable
# without creating duplicate nodes or relationships.
# ---------------------------------------------------------------------------
CONSTRAINTS = [
    ("Driver", "driverId"),
    ("Constructor", "constructorId"),
    ("Circuit", "circuitId"),
    ("Season", "year"),
    ("Status", "statusId"),
    ("Race", "raceId"),
    ("Result", "resultId"),
    ("Qualifying", "qualifyId"),
    ("PitStop", "eventId"),
]


def entity_query(label, key):
    return f"""
    UNWIND $rows AS row
    MERGE (n:{label} {{{key}: row.key}})
    SET n += row.props
    """


RACE_QUERY = """
UNWIND $rows AS row
MERGE (r:Race {raceId: row.key})
SET r += row.props
WITH r, row
MATCH (c:Circuit {circuitId: row.circuitId})
MATCH (s:Season {year: row.year})
MERGE (r)-[:AT_CIRCUIT]->(c)
MERGE (r)-[:IN_SEASON]->(s)
"""

RESULT_QUERY = """
UNWIND $rows AS row
MERGE (res:Result {resultId: row.key})
SET res += row.props
WITH res, row
MATCH (r:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MATCH (c:Constructor {constructorId: row.constructorId})
MATCH (s:Status {statusId: row.statusId})
MERGE (res)-[:FOR_RACE]->(r)
MERGE (res)-[:BY_DRIVER]->(d)
MERGE (res)-[:FOR_CONSTRUCTOR]->(c)
MERGE (res)-[:HAS_STATUS]->(s)
"""

QUALIFYING_QUERY = """
UNWIND $rows AS row
MERGE (q:Qualifying {qualifyId: row.key})
SET q += row.props
WITH q, row
MATCH (r:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MATCH (c:Constructor {constructorId: row.constructorId})
MERGE (q)-[:FOR_RACE]->(r)
MERGE (q)-[:BY_DRIVER]->(d)
MERGE (q)-[:FOR_CONSTRUCTOR]->(c)
"""

PITSTOP_QUERY = """
UNWIND $rows AS row
MERGE (p:PitStop {eventId: row.key})
SET p += row.props
WITH p, row
MATCH (r:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MERGE (p)-[:FOR_RACE]->(r)
MERGE (p)-[:BY_DRIVER]->(d)
"""


# ---------------------------------------------------------------------------
# Row builders: each row = {key, props, and the foreign keys for relationships}
# ---------------------------------------------------------------------------
def entity_rows(filename, spec, key_prop):
    rows = []
    for raw in read_csv(filename):
        props = build_props(raw, spec)
        rows.append({"key": props[key_prop], "props": props})
    return rows


def race_rows():
    rows = []
    for raw in read_csv("races.csv"):
        props = build_props(raw, RACE_SPEC)
        rows.append({"key": props["raceId"], "props": props,
                     "circuitId": to_int(raw["circuitId"]), "year": props["year"]})
    return rows


def result_rows():
    rows = []
    for raw in read_csv("results.csv"):
        props = build_props(raw, RESULT_SPEC)
        rows.append({"key": props["resultId"], "props": props,
                     "raceId": to_int(raw["raceId"]),
                     "driverId": to_int(raw["driverId"]),
                     "constructorId": to_int(raw["constructorId"]),
                     "statusId": to_int(raw["statusId"])})
    return rows


def qualifying_rows():
    rows = []
    for raw in read_csv("qualifying.csv"):
        props = build_props(raw, QUALIFYING_SPEC)
        rows.append({"key": props["qualifyId"], "props": props,
                     "raceId": to_int(raw["raceId"]),
                     "driverId": to_int(raw["driverId"]),
                     "constructorId": to_int(raw["constructorId"])})
    return rows


def pitstop_rows():
    rows = []
    for raw in read_csv("pit_stops.csv"):
        race_id, driver_id, stop = to_int(raw["raceId"]), to_int(raw["driverId"]), to_int(raw["stop"])
        props = build_props(raw, PITSTOP_SPEC)
        props["eventId"] = f"{race_id}:{driver_id}:{stop}"   # string, built as raceId:driverId:stop
        rows.append({"key": props["eventId"], "props": props,
                     "raceId": race_id, "driverId": driver_id})
    return rows


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def run_in_batches(session, query, rows, label):
    for start in range(0, len(rows), BATCH_SIZE):
        session.run(query, rows=rows[start:start + BATCH_SIZE]).consume()
    print(f"  {label:<12} {len(rows):>6} rows")


def create_constraints(session):
    for label, key in CONSTRAINTS:
        session.run(
            f"CREATE CONSTRAINT {label.lower()}_{key.lower()}_unique IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        ).consume()


def build_graph(session):
    print("Creating uniqueness constraints...")
    create_constraints(session)

    print("Loading entity nodes (parents first)...")
    run_in_batches(session, entity_query("Driver", "driverId"),
                   entity_rows("drivers.csv", DRIVER_SPEC, "driverId"), "Driver")
    run_in_batches(session, entity_query("Constructor", "constructorId"),
                   entity_rows("constructors.csv", CONSTRUCTOR_SPEC, "constructorId"), "Constructor")
    run_in_batches(session, entity_query("Circuit", "circuitId"),
                   entity_rows("circuits.csv", CIRCUIT_SPEC, "circuitId"), "Circuit")
    run_in_batches(session, entity_query("Season", "year"),
                   entity_rows("seasons.csv", SEASON_SPEC, "year"), "Season")
    run_in_batches(session, entity_query("Status", "statusId"),
                   entity_rows("status.csv", STATUS_SPEC, "statusId"), "Status")
    run_in_batches(session, RACE_QUERY, race_rows(), "Race")

    print("Loading fact nodes...")
    run_in_batches(session, RESULT_QUERY, result_rows(), "Result")
    run_in_batches(session, QUALIFYING_QUERY, qualifying_rows(), "Qualifying")
    run_in_batches(session, PITSTOP_QUERY, pitstop_rows(), "PitStop")


def print_counts(session):
    nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    print(f"\nGraph now has {nodes} nodes and {rels} relationships "
          f"(expected 51113 and 163510).")


def main():
    config = read_config(CONFIG_FILE)
    database = config.get("DATABASE") or None   # use it only if config.txt provides one
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    try:
        driver.verify_connectivity()
        session_args = {"database": database} if database else {}
        with driver.session(**session_args) as session:
            build_graph(session)
            print_counts(session)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
