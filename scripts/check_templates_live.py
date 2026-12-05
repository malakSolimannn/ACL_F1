"""
Run every Cypher template against YOUR Neo4j graph and check the answers.

    python -m scripts.check_templates_live --queries path/to/milestone2/queries.txt

What it does
  1. runs each template (and its subgraph query) with real parameters -> rows, latency, errors
  2. cross-checks the templates that generalise a Milestone 2 query against that query
     (same graph, two different queries, must give the same numbers)
  3. checks a few well-known facts
  4. saves everything to logs/template_check.json
Exit code 1 if any template errors or any cross-check fails.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from src.kg.db import KGClient
from src.kg.templates import TEMPLATES
from scripts._ids import load_ids

FAILS = []


def check(cond, label):
    print(("  PASS " if cond else "  FAIL ") + label)
    if not cond:
        FAILS.append(label)


def close(a, b, tol=0.01):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def read_m2_queries(path):
    text = Path(path).read_text(encoding="utf-8")
    parts = re.split(r"^//\s*(\d+)\.\s*Query\s*\d+\s*$", text, flags=re.M)
    return {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.txt")
    ap.add_argument("--queries", help="Milestone 2 queries.txt (enables the cross-checks)")
    args = ap.parse_args()

    client = KGClient.from_config(args.config)
    D, T, C = load_ids(client)

    def race(name, year):
        rows = client.run("resolve_race", {"raceName": name, "year": year}).rows
        return rows[0]["raceId"] if rows else None

    german19, abu21, monza21 = race("German Grand Prix", 2019), race("Abu Dhabi Grand Prix", 2021), race("Italian Grand Prix", 2021)
    qatar23, monaco88 = race("Qatar Grand Prix", 2023), race("Monaco Grand Prix", 1988)

    # ------------------------------------------------------------------ 1. every template
    samples = {
        "driver_season_stats": {"driverId": D["leclerc"], "yearFrom": 2022, "yearTo": 2022},
        "driver_stats_by_season": {"driverId": D["max_verstappen"], "yearFrom": 2019, "yearTo": 2023},
        "driver_at_circuit": {"driverId": D["hamilton"], "circuitId": C["silverstone"], "yearTo": 2019},
        "constructor_stats": {"constructorId": T["williams"], "yearFrom": 2014, "yearTo": 2021},
        "constructor_stats_by_season": {"constructorId": T["red_bull"], "yearFrom": 2010, "yearTo": 2014},
        "head_to_head_teammates": {"driverId": D["norris"], "driverId2": D["ricciardo"], "constructorId": T["mclaren"]},
        "head_to_head_all_races": {"driverId": D["hamilton"], "driverId2": D["max_verstappen"]},
        "resolve_race": {"raceName": "German Grand Prix", "year": 2019},
        "race_result": {"raceId": german19, "maxPosition": 3},
        "race_fastest_lap": {"raceId": german19},
        "circuit_info": {"circuitId": C["hungaroring"]},
        "circuit_top_winners": {"circuitId": C["monaco"]},
        "race_qualifying": {"raceId": monza21, "maxPosition": 10},
        "race_grid_order": {"raceId": monaco88, "maxPosition": 10},
        "race_grid_gains": {"raceId": monza21, "limit": 5},
        "driver_qualifying_summary": {"driverId": D["albon"], "yearFrom": 2023, "yearTo": 2023},
        "driver_grid_vs_finish": {"driverId": D["perez"], "yearFrom": 2022, "yearTo": 2022},
        "season_poles": {"year": 2014},
        "season_pole_starts": {"year": 1988},
        "race_fastest_pitstops": {"raceId": qatar23, "limit": 5},
        "race_pitstop_summary": {"raceId": qatar23},
        "race_stops_per_driver": {"raceId": qatar23},
        "driver_pitstop_summary": {"driverId": D["russell"], "yearFrom": 2023, "yearTo": 2023},
        "season_driver_table": {"year": 2016, "limit": 10},
        "season_constructor_table": {"year": 2009, "limit": 10},
        "season_overview": {"year": 2012},
        "team_changes": {"yearFrom": 2020, "yearTo": 2021},
        "driver_profile": {"driverId": D["piastri"]},
        "actual_finish": {"raceId": abu21, "driverId": D["max_verstappen"]},
        "lookup_drivers": {}, "lookup_constructors": {}, "lookup_circuits": {}, "lookup_race_names": {},
    }
    missing = set(TEMPLATES) - set(samples)
    assert not missing, f"no sample parameters for {missing}"

    report = {}
    print("\n=== 1. Every template on the live graph")
    for name, params in samples.items():
        try:
            run = client.run(name, params)
            sub = client.run_subgraph(name, params) if TEMPLATES[name].graph else None
            flag = "EMPTY" if run.empty else "ok"
            extra = f" | subgraph {len(sub.nodes)} nodes / {len(sub.edges)} edges" if sub else ""
            print(f"  {flag:<5} {name:<28} {len(run.rows):>4} rows {run.latency_ms:>7.1f} ms{extra}")
            if not name.startswith("lookup"):
                for row in run.rows[:3]:
                    print("          ", row)
            if sub:
                for st in sub.statements[:3]:
                    print("          ", st)
            report[name] = {"params": run.params, "rows": run.rows[:25], "latency_ms": run.latency_ms}
            if run.empty:
                FAILS.append(f"{name} returned no rows for its sample question")
        except Exception as e:                                   # noqa: BLE001
            print(f"  ERROR {name}: {e}")
            FAILS.append(f"{name} raised {e}")

    # ------------------------------------------------------------------ 2. cross-checks vs Milestone 2
    if args.queries:
        print("\n=== 2. Cross-checks against the Milestone 2 queries")
        m2 = read_m2_queries(args.queries)
        with client._session() as s:
            q = {k: [r.data() for r in s.run(v)] for k, v in m2.items()}

        # Q1 2021 points/wins  vs  season_driver_table(2021)
        table = {r["Driver"]: r for r in client.run("season_driver_table", {"year": 2021, "limit": 25}).rows}
        for r in q[1][:10]:
            t = table.get(r["Driver"])
            check(t is not None and close(t["Points"], r["Points"]) and t["Wins"] == r["Wins"],
                  f"Q1 {r['Driver']}: {r['Points']} pts / {r['Wins']} wins")
        verst = client.run("driver_season_stats", {"driverId": D["max_verstappen"], "yearFrom": 2021, "yearTo": 2021}).rows[0]
        q1v = next(r for r in q[1] if r["Driver"] == "Max Verstappen")
        check(close(verst["Points"], q1v["Points"]) and verst["Wins"] == q1v["Wins"], "Q1 vs driver_season_stats (Verstappen 2021)")

        # Q2 reliability 2014-2021  vs  constructor_stats
        by_name = {r["name"]: r["constructorId"] for r in client.run("lookup_constructors").rows}
        for r in q[2][:6]:
            t = client.run("constructor_stats", {"constructorId": by_name[r["Constructor"]],
                                                 "yearFrom": 2014, "yearTo": 2021}).rows[0]
            check(t["Entries"] == r["Entries"] and t["Classified"] == r["Classified"]
                  and close(t["Reliability"], r["Reliability"], 1e-3), f"Q2 {r['Constructor']} reliability")

        # Q3 Hamilton vs Bottas  vs  head_to_head_teammates
        h2h = {r["Constructor"]: r for r in client.run("head_to_head_teammates",
                                                       {"driverId": 1, "driverId2": 822}).rows}
        for r in q[3]:
            t = h2h.get(r["Constructor"])
            check(t is not None and t["Shared_Races"] == r["Shared_Races"]
                  and t["Driver_A_Ahead"] == r["Hamilton_Ahead"] and t["Driver_B_Ahead"] == r["Bottas_Ahead"],
                  f"Q3 {r['Constructor']}")

        # Q4 Monaco before 2020  vs  driver_at_circuit(beforeDate)
        drivers = {f"{r['forename']} {r['surname']}": r["driverId"] for r in client.run("lookup_drivers").rows}
        for r in q[4][:5]:
            t = client.run("driver_at_circuit", {"driverId": drivers[r["Driver"]], "circuitId": 6,
                                                 "beforeDate": "2020-01-01"}).rows[0]
            check(t["Starts"] == r["Starts"] and close(t["Avg_Finish"], r["Avg_Finish"]) and t["Wins"] == r["Wins"],
                  f"Q4 {r['Driver']} at Monaco")

        # Q5 team changes 2020 -> 2021  vs  team_changes
        rows = client.run("team_changes", {"yearFrom": 2020, "yearTo": 2021}).rows
        check(rows[0]["Drivers_Changed"] == q[5][0]["Drivers_Changed"]
              and sorted(r["Driver"] for r in rows) == sorted(q[5][0]["Drivers"]), "Q5 team changes 2020->2021")

    # ------------------------------------------------------------------ 3. well-known facts
    print("\n=== 3. Well-known facts")
    rr = client.run("race_result", {"raceId": german19, "maxPosition": 1}).rows
    check(rr and rr[0]["Driver"] == "Max Verstappen", "2019 German GP won by Max Verstappen")
    pod = [r["Driver"] for r in client.run("race_result", {"raceId": abu21, "maxPosition": 3}).rows]
    check(pod == ["Max Verstappen", "Lewis Hamilton", "Carlos Sainz"], "2021 Abu Dhabi podium")
    hs = client.run("driver_at_circuit", {"driverId": D["hamilton"], "circuitId": C["silverstone"], "yearTo": 2019}).rows[0]
    check(hs["Wins"] == 6, "Hamilton: 6 wins at Silverstone before 2020")
    top16 = client.run("season_driver_table", {"year": 2016, "limit": 2}).rows
    check(top16[0]["Driver"] == "Nico Rosberg", "2016 points leader Nico Rosberg")
    prof = client.run("driver_profile", {"driverId": D["hamilton"]}).rows[0]
    check(prof["Nationality"] == "British" and prof["Date_Of_Birth"] == "1985-01-07", "Hamilton profile")

    Path("logs").mkdir(exist_ok=True)
    Path("logs/template_check.json").write_text(json.dumps(report, indent=2, default=str))
    client.close()
    print(f"\nSaved logs/template_check.json. {len(FAILS)} problem(s).")
    for f in FAILS:
        print("  -", f)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
