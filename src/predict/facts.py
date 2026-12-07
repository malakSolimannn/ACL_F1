"""
Pre-race graph facts for the explanation (Section 4.c), retrieved with the SAME Cypher templates as
the chat, restricted to races strictly before the scored race ($beforeDate):

  driver_at_circuit       the driver's record at this circuit before this race
  driver_season_stats     the driver's season so far (empty for round 1)
  constructor_stats       the team's season so far, incl. reliability (classified / entries)
And, only for display next to the prediction (never given to the model or the explanation):
  actual_finish           what really happened, when the race is in the data
"""


def pre_race_facts(kg, driver_id, race, constructor_id=None, circuit_id=None):
    """race: {'raceId', 'Date' or 'date', 'Year' or 'year'} - returns list of TemplateRun (non-empty only)."""
    date = race.get("Date") or race.get("date")
    year = race.get("Year") or race.get("year")
    calls = []
    if circuit_id is not None:
        calls.append(("driver_at_circuit", {"driverId": driver_id, "circuitId": circuit_id, "beforeDate": date}))
    calls.append(("driver_season_stats", {"driverId": driver_id, "yearFrom": year, "yearTo": year, "beforeDate": date}))
    if constructor_id is not None:
        calls.append(("constructor_stats", {"constructorId": constructor_id, "yearFrom": year, "yearTo": year,
                                            "beforeDate": date}))
    runs = []
    for template, params in calls:
        run = kg.run(template, params)
        if run.rows:
            runs.append(run)
    return runs


def actual_finish(kg, race_id, driver_id):
    run = kg.run("actual_finish", {"raceId": race_id, "driverId": driver_id})
    if not run.rows:
        return None
    row = dict(run.rows[0])
    row.setdefault("Position_Text", row.get("Finish", "?"))
    row.setdefault("Status", "")
    return row
