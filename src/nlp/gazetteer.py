"""
Gazetteer: every name a user may type, mapped to the graph ids.

Built once from the knowledge graph with the lookup templates (scripts/build_gazetteer.py)
and saved to artifacts/gazetteer.json, so the app starts without four extra queries.

An alias is a tuple of normalised tokens, for example ("red", "bull") or ("redbull",).
Each alias maps to one or more candidates: (entity_type, id, kind)
    entity_type  driver | constructor | circuit | race
    kind         full | surname | code | ref | alias | name | location | compact | country
"""
import json
from collections import defaultdict
from pathlib import Path

from .normalize import COMMON_WORDS, normalize

# --------------------------------------------------------------------------- hand-made aliases
DRIVER_NICKNAMES = {          # alias -> driverRef
    "checo": "perez", "kimi": "raikkonen", "schumi": "michael_schumacher",
    "seb": "vettel", "danny ric": "ricciardo", "kmag": "kevin_magnussen", "hulk": "hulkenberg",
    "lewis": "hamilton", "lando": "norris", "fernando": "alonso", "max": None,  # None = not unique
}
CONSTRUCTOR_ALIASES = {       # alias -> constructorRef
    "redbull": "red_bull", "red bull racing": "red_bull", "rbr": "red_bull", "oracle red bull": "red_bull",
    "mercedes amg": "mercedes", "mercedesamg": "mercedes", "amg": "mercedes", "merc": "mercedes",
    "mercedes benz": "mercedes", "scuderia ferrari": "ferrari", "alpha tauri": "alphatauri",
    "tororosso": "toro_rosso", "str": "toro_rosso", "aston": "aston_martin", "amr": "aston_martin",
    "racing bulls": "rb", "visa cash app rb": "rb", "vcarb": "rb", "kick sauber": "sauber",
    "stake": "sauber", "alfa": "alfa", "alpine": "alpine", "haas": "haas", "force india": "force_india",
}
CIRCUIT_ALIASES = {           # alias -> circuitRef
    "cota": "americas", "circuit of the americas": "americas", "austin": "americas",
    "interlagos": "interlagos", "sao paulo": "interlagos", "paul ricard": "ricard",
    "gilles villeneuve": "villeneuve", "montreal": "villeneuve", "barcelona": "catalunya",
    "catalunya": "catalunya", "imola": "imola", "albert park": "albert_park", "melbourne": "albert_park",
    "singapore": "marina_bay", "marina bay": "marina_bay", "yas marina": "yas_marina",
    "abu dhabi": "yas_marina", "jeddah": "jeddah", "losail": "losail", "lusail": "losail",
    "zandvoort": "zandvoort", "spielberg": "red_bull_ring", "red bull ring": "red_bull_ring",
    "a1 ring": "red_bull_ring", "osterreichring": "red_bull_ring", "spa": "spa",
    "spa francorchamps": "spa", "nurburgring": "nurburgring", "hockenheim": "hockenheimring",
    "sakhir": "bahrain", "baku": "baku", "sochi": "sochi", "suzuka": "suzuka", "monza": "monza",
    "silverstone": "silverstone", "hungaroring": "hungaroring", "budapest": "hungaroring",
    "mexico city": "rodriguez", "hermanos rodriguez": "rodriguez", "las vegas strip": "vegas",
    "miami": "miami", "portimao": "portimao", "mugello": "mugello", "istanbul park": "istanbul",
    "shanghai": "shanghai", "sepang": "sepang",
}
# Country / short names users put in front of "GP" -> official race name words
RACE_COUNTRY = {
    "brazil": ["Brazilian Grand Prix", "São Paulo Grand Prix"], "britain": ["British Grand Prix"],
    "uk": ["British Grand Prix"], "england": ["British Grand Prix"], "italy": ["Italian Grand Prix"],
    "germany": ["German Grand Prix"], "france": ["French Grand Prix"], "spain": ["Spanish Grand Prix"],
    "austria": ["Austrian Grand Prix"], "hungary": ["Hungarian Grand Prix"],
    "japan": ["Japanese Grand Prix"], "mexico": ["Mexican Grand Prix", "Mexico City Grand Prix"],
    "usa": ["United States Grand Prix"], "us": ["United States Grand Prix"],
    "america": ["United States Grand Prix"], "canada": ["Canadian Grand Prix"],
    "australia": ["Australian Grand Prix"], "belgium": ["Belgian Grand Prix"],
    "netherlands": ["Dutch Grand Prix"], "holland": ["Dutch Grand Prix"],
    "portugal": ["Portuguese Grand Prix"], "russia": ["Russian Grand Prix"],
    "china": ["Chinese Grand Prix"], "turkey": ["Turkish Grand Prix"],
    "malaysia": ["Malaysian Grand Prix"], "saudi": ["Saudi Arabian Grand Prix"],
    "saudi arabia": ["Saudi Arabian Grand Prix"], "korea": ["Korean Grand Prix"],
    "india": ["Indian Grand Prix"], "argentina": ["Argentine Grand Prix"],
    "south africa": ["South African Grand Prix"], "sweden": ["Swedish Grand Prix"],
    "switzerland": ["Swiss Grand Prix"], "europe": ["European Grand Prix"],
    "qatar": ["Qatar Grand Prix"], "bahrain": ["Bahrain Grand Prix"],
    "azerbaijan": ["Azerbaijan Grand Prix"], "monaco": ["Monaco Grand Prix"],
    "styria": ["Styrian Grand Prix"], "tuscany": ["Tuscan Grand Prix"],
    "vegas": ["Las Vegas Grand Prix"], "indy 500": ["Indianapolis 500"],
    "indy": ["Indianapolis 500"],
}
GENERIC_CIRCUIT_WORDS = {
    "circuit", "circuito", "international", "internacional", "autodromo", "autodrom", "nazionale",
    "di", "de", "del", "du", "la", "le", "of", "the", "grand", "prix", "street", "raceway",
    "speedway", "motor", "motorsport", "racing", "course", "e", "dino", "enzo",
}
CONSTRUCTOR_SUFFIXES = [("f1", "team"), ("f1",), ("team",), ("racing", "team")]
CONSTRUCTOR_PREFIXES = [("team",), ("scuderia",)]


def _tok(s):
    return tuple(normalize(s).split())


class Gazetteer:
    def __init__(self, data):
        self.data = data
        self.drivers = {d["driverId"]: d for d in data["drivers"]}
        self.constructors = {c["constructorId"]: c for c in data["constructors"]}
        self.circuits = {c["circuitId"]: c for c in data["circuits"]}
        self.races = {r["name"]: r for r in data["races"]}
        self.aliases = defaultdict(set)
        self.codes = {}
        self._build()
        self.max_len = max(len(a) for a in self.aliases)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_json(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_client(cls, client):
        data = {
            "drivers": client.run("lookup_drivers").rows,
            "constructors": client.run("lookup_constructors").rows,
            "circuits": client.run("lookup_circuits").rows,
            "races": client.run("lookup_race_names").rows,
        }
        return cls(data)

    def save(self, path):
        Path(path).write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ alias index
    def _add(self, alias, etype, eid, kind):
        if alias and all(alias):
            self.aliases[alias].add((etype, eid, kind))

    def _build(self):
        by_dref = {d["driverRef"]: d["driverId"] for d in self.data["drivers"]}
        for d in self.data["drivers"]:
            i = d["driverId"]
            full = _tok(f"{d['forename']} {d['surname']}")
            self._add(full, "driver", i, "full")
            sur = _tok(d["surname"])
            if not (len(sur) == 1 and sur[0] in COMMON_WORDS):
                self._add(sur, "driver", i, "surname")
            ref = tuple(d["driverRef"].replace("_", " ").split())
            if ref != full and not (len(ref) == 1 and ref[0] in COMMON_WORDS):
                self._add(ref, "driver", i, "ref")
            if d.get("code"):
                self.codes.setdefault(d["code"].upper(), set()).add(i)
        for alias, dref in DRIVER_NICKNAMES.items():
            if dref and dref in by_dref:
                self._add(_tok(alias), "driver", by_dref[dref], "alias")

        by_cref = {c["constructorRef"]: c["constructorId"] for c in self.data["constructors"]}
        for c in self.data["constructors"]:
            i = c["constructorId"]
            name = _tok(c["name"])
            self._add(name, "constructor", i, "name")
            short = name
            for suf in CONSTRUCTOR_SUFFIXES:
                if len(short) > len(suf) and short[-len(suf):] == suf:
                    short = short[:-len(suf)]
                    break
            for pre in CONSTRUCTOR_PREFIXES:
                if len(short) > len(pre) and short[:len(pre)] == pre:
                    short = short[len(pre):]
            if short != name and not (len(short) == 1 and short[0] in COMMON_WORDS):
                self._add(short, "constructor", i, "name")
            if len(short) > 1:
                self._add(("".join(short),), "constructor", i, "compact")
            ref = tuple(c["constructorRef"].replace("_", " ").split())
            if not (len(ref) == 1 and ref[0] in COMMON_WORDS):
                self._add(ref, "constructor", i, "ref")
        for alias, cref in CONSTRUCTOR_ALIASES.items():
            if cref in by_cref:
                self._add(_tok(alias), "constructor", by_cref[cref], "alias")

        by_circ = {c["circuitRef"]: c["circuitId"] for c in self.data["circuits"]}
        for c in self.data["circuits"]:
            i = c["circuitId"]
            name = _tok(c["name"])
            self._add(name, "circuit", i, "name")
            core = tuple(t for t in name if t not in GENERIC_CIRCUIT_WORDS)
            # a shortened name must not steal a team or driver name ("Autodromo Enzo e Dino Ferrari" -> "ferrari")
            if core and core != name and not self._taken(core):
                self._add(core, "circuit", i, "name")
            if c.get("location"):
                loc = _tok(c["location"])
                if not self._taken(loc):
                    self._add(loc, "circuit", i, "location")
            ref = tuple(c["circuitRef"].replace("_", " ").split())
            if not (len(ref) == 1 and ref[0] in COMMON_WORDS):
                self._add(ref, "circuit", i, "ref")
        for alias, cref in CIRCUIT_ALIASES.items():
            if cref in by_circ:
                self._add(_tok(alias), "circuit", by_circ[cref], "alias")

        for r in self.data["races"]:
            name = r["name"]
            toks = _tok(name)
            self._add(toks, "race", name, "name")
            if toks[-2:] == ("grand", "prix"):
                stem = toks[:-2]
                self._add(stem + ("gp",), "race", name, "name")
                self._add(stem + ("grand", "prix"), "race", name, "name")
        for alias, names in RACE_COUNTRY.items():
            for name in names:
                if name in self.races:
                    a = _tok(alias)
                    self._add(a + ("gp",), "race", name, "country")
                    self._add(a + ("grand", "prix"), "race", name, "country")
                    if len(alias) > 3:                       # "us", "uk" alone are ordinary words
                        self._add(a, "race", name, "country")

    def _taken(self, alias):
        if len(alias) == 1 and alias[0] in COMMON_WORDS:
            return True
        return any(c[0] in ("constructor", "driver") for c in self.aliases.get(alias, ()))

    # ------------------------------------------------------------------ helpers for display
    def driver_name(self, i):
        d = self.drivers.get(i)
        return f"{d['forename']} {d['surname']}" if d else str(i)

    def constructor_name(self, i):
        c = self.constructors.get(i)
        return c["name"] if c else str(i)

    def circuit_name(self, i):
        c = self.circuits.get(i)
        return c["name"] if c else str(i)

    def seasons(self, etype, i):
        e = {"driver": self.drivers, "constructor": self.constructors, "circuit": self.circuits}[etype].get(i, {})
        first = e.get("First_Season", e.get("First_Year"))
        last = e.get("Last_Season", e.get("Last_Year"))
        return first, last

    def races_count(self, etype, i):
        e = {"driver": self.drivers, "constructor": self.constructors, "circuit": self.circuits}[etype].get(i, {})
        return e.get("Races") or 0

    def describe(self, etype, i):
        first, last = self.seasons(etype, i)
        span = f"{first}–{last}" if first else "no races"
        if etype == "driver":
            return f"{self.driver_name(i)} ({span})"
        if etype == "constructor":
            return f"{self.constructor_name(i)} (team, {span})"
        return f"{self.circuit_name(i)} ({span})"
