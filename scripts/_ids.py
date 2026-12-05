"""Resolve the ids used by the check scripts from stable *Ref values (no hard-coded ids)."""
DRIVER_REFS = ["hamilton", "max_verstappen", "leclerc", "norris", "ricciardo", "bottas", "perez",
               "russell", "albon", "vettel", "alonso", "rosberg", "piastri", "hulkenberg", "sainz"]
TEAM_REFS = ["mercedes", "williams", "mclaren", "red_bull", "ferrari", "haas"]
CIRCUIT_REFS = ["monaco", "silverstone", "monza", "hungaroring", "spa", "suzuka", "interlagos",
                "hockenheimring", "losail", "zandvoort", "miami", "yas_marina", "red_bull_ring"]


def load_ids(client):
    d = {r["driverRef"]: r["driverId"] for r in client.run("lookup_drivers").rows}
    t = {r["constructorRef"]: r["constructorId"] for r in client.run("lookup_constructors").rows}
    c = {r["circuitRef"]: r["circuitId"] for r in client.run("lookup_circuits").rows}
    missing = ([x for x in DRIVER_REFS if x not in d] + [x for x in TEAM_REFS if x not in t]
               + [x for x in CIRCUIT_REFS if x not in c])
    if missing:
        print("WARNING: refs not found in the graph:", missing)
    return d, t, c
