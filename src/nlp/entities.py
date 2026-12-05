"""
Entity extraction (Milestone 3, Section 1.b).

    ex = EntityExtractor(gazetteer)
    out = ex.extract("How many wins did Hamilton have at Silverstone before 2020?")
    out.slots        {'driverId': 1, 'circuitId': 9, 'yearTo': 2019}
    out.mentions     what was recognised, for the UI / trace
    out.ambiguities  names that match several entities -> the app asks the user
    out.masked       "how many wins did driver have at circuit before year" (for the embedding classifier)

What it accepts
  drivers       full name, surname, 3-letter code in capitals (HAM), driverRef, a few nicknames (Checo)
  constructors  official name, short name (Alpine F1 Team -> alpine), compact alias (redbull),
                hand-made aliases (mercedes amg, merc, alpha tauri)
  circuits      circuit name, city / location, circuitRef, hand-made aliases (COTA, Interlagos)
  races         Grand Prix name ("German Grand Prix", "German GP") or country + GP ("Brazil GP")
  seasons       one year, a range (between / from-to / 2014-2021), since / after / before / until
  positions     "finished fifth", "P5", "top 10"; for predictions "starting from P3", "qualified 2nd"

How a name that matches several entities is resolved, in order (never a silent guess):
  1. a candidate already in the session cache wins ("Verstappen" after talking about Max),
  2. only candidates active in the season(s) of the question are kept,
  3. a candidate with at least DOMINANCE x more races than every other candidate is taken
     ("Hamilton": Lewis 356 races vs Duncan 5) - the alternative is recorded in notes,
  4. otherwise the name is ambiguous and the app asks ("Schumacher": Michael, Ralf or Mick?).
"""
import re
from dataclasses import dataclass, field

from .normalize import normalize, strip_accents

DOMINANCE = 10          # race-count ratio needed to resolve a same-type name collision
CROSS_TYPE_RATIO = 2    # a surname beats a team name only with 2x more races ("Prost")
MIN_YEAR, MAX_YEAR = 1950, 2024

ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
    "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "last": None,
}
CARDINALS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
             "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20}
_ORD = "|".join(k for k in ORDINALS if k != "last")
_NUM = rf"(?:(?:p\s?)?(\d{{1,2}})(?:st|nd|rd|th)?\b|({_ORD})\b)"
YEAR = r"(1[89]\d\d|20\d\d)"

MASK_WORD = {"driver": "driver", "constructor": "team", "circuit": "circuit", "race": "grand prix"}
SLOT_OF = {"driver": "driverId", "constructor": "constructorId", "circuit": "circuitId", "race": "raceName"}


@dataclass
class Extraction:
    slots: dict = field(default_factory=dict)
    mentions: list = field(default_factory=list)      # {"text", "type", "id", "name", "how"}
    ambiguities: list = field(default_factory=list)   # {"text", "slot", "candidates": [(type, id, label)]}
    notes: list = field(default_factory=list)
    masked: str = ""
    year_out_of_range: list = field(default_factory=list)

    @property
    def has_entity(self):
        return bool(self.mentions) or any(k in self.slots for k in ("year", "yearFrom", "yearTo"))

    def entity_types(self):
        return [m["type"] for m in self.mentions]


def _num(m):
    """value of a match produced by _NUM"""
    if m is None:
        return None
    if m.group(1):
        return int(m.group(1))
    return ORDINALS[m.group(2)]


class EntityExtractor:
    def __init__(self, gazetteer):
        self.g = gazetteer

    # ================================================================== public
    def extract(self, message, cache=None):
        cache = cache or {}
        out = Extraction()
        low = strip_accents(message or "").lower()

        self._years(low, out)
        self._positions(low, out)

        toks = normalize(message).split()
        spans = self._match_spans(toks)
        spans += self._codes(message, toks, spans)
        spans += self._family_forename(toks, spans, cache)
        spans.sort(key=lambda s: s["start"])

        years = self._year_window(out.slots, cache)
        drivers = []
        for sp in spans:
            res = self._resolve(sp, toks, years, cache, out)
            if res is None:
                continue
            etype, eid, how = res
            sp["type"] = etype
            if etype == "driver":
                if eid not in drivers:
                    drivers.append(eid)
            elif etype == "race":
                out.slots.setdefault("raceName", eid)
            else:
                out.slots.setdefault(SLOT_OF[etype], eid)
            out.mentions.append({"text": " ".join(toks[sp["start"]:sp["end"]]), "type": etype,
                                 "id": eid, "name": self._label(etype, eid), "how": how})
        if drivers:
            out.slots["driverId"] = drivers[0]
        if len(drivers) > 1:
            out.slots["driverId2"] = drivers[1]

        out.masked = self._mask(toks, spans)
        return out

    def resolve_choice(self, message, candidates):
        """The user answers a clarifying question ("Michael", "the second one", "Mick Schumacher").
        candidates: [(type, id, label)]. Returns the chosen (type, id, label) or None."""
        text = normalize(message)
        words = set(text.split())
        for idx, word in enumerate(["first", "second", "third", "fourth"]):
            if word in words and idx < len(candidates):
                return candidates[idx]
        m = re.search(r"\b(\d)\b", text)
        if m and 1 <= int(m.group(1)) <= len(candidates):
            return candidates[int(m.group(1)) - 1]
        hits = []
        for cand in candidates:
            label_words = set(normalize(cand[2].split("(")[0]).split())
            if label_words and label_words <= words:
                return cand                                  # full name typed
            first_word = normalize(cand[2]).split()[0]
            if first_word in words:
                hits.append(cand)
        if len(hits) == 1:
            return hits[0]
        if "team" in words:
            teams = [c for c in candidates if c[0] == "constructor"]
            if len(teams) == 1:
                return teams[0]
        return None

    # ================================================================== years & positions
    def _years(self, low, out):
        s = out.slots
        used = []

        def take(m):
            used.append(m.span())

        for m in re.finditer(rf"\b(?:between|from)\s+{YEAR}\s+(?:and|to|until|till|through|-|–)\s+{YEAR}\b", low):
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            s["yearFrom"], s["yearTo"] = a, b
            take(m)
        if "yearFrom" not in s:
            m = re.search(rf"\b{YEAR}\s*(?:-|–|to|until|through)\s*{YEAR}\b", low)
            if m:
                a, b = sorted((int(m.group(1)), int(m.group(2))))
                s["yearFrom"], s["yearTo"] = a, b
                take(m)
        free = lambda m: not any(a <= m.start() < b for a, b in used)
        for m in re.finditer(rf"\b(since|from|after|starting(?: in| from)?)\s+(?:the\s+)?(?:season\s+)?{YEAR}\b", low):
            if free(m):
                s["yearFrom"] = int(m.group(2)) + (1 if m.group(1) == "after" else 0)
                take(m)
        for m in re.finditer(rf"\b{YEAR}\s+(?:onwards|and later|or later|and after)\b", low):
            if free(m):
                s["yearFrom"] = int(m.group(1))
                take(m)
        for m in re.finditer(rf"\b(before|prior to|until|till|up to|through|by)\s+(?:the\s+)?(?:season\s+)?{YEAR}\b", low):
            if free(m):
                y = int(m.group(2))
                s["yearTo"] = y - 1 if m.group(1) in ("before", "prior to") else y
                take(m)
        rest = sorted({int(m.group(1)) for m in re.finditer(rf"\b{YEAR}\b", low) if free(m)})
        if rest and "yearFrom" not in s and "yearTo" not in s:
            if len(rest) == 1:
                s["year"] = rest[0]
            else:
                s["yearFrom"], s["yearTo"] = rest[0], rest[-1]
        all_years = [int(y) for y in re.findall(rf"\b{YEAR}\b", low)]
        out.year_out_of_range = [y for y in all_years if not MIN_YEAR <= y <= MAX_YEAR]

    def _positions(self, low, out):
        s = out.slots
        if re.search(r"\b(start\w*|from|on)\s+(?:the\s+)?pole\b", low):
            s["grid"] = 1
        m = re.search(rf"\b(?:start\w*\s+(?:from\s+|in\s+)?|from\s+)(?:the\s+)?(?:grid\s+)?(?:position\s+)?{_NUM}", low)
        if m and "grid" not in s:
            s["grid"] = _num(m)
        m = re.search(rf"\bqualif\w*\s+(?:in\s+|on\s+|as\s+)?(?:the\s+)?(?:pole|{_NUM})", low)
        if m:
            s["quali_pos"] = 1 if "pole" in m.group(0) else _num(m)
        m = re.search(rf"\b(?:finish\w*|came|placed|ended up|was|position)\s+(?:in\s+)?(?:the\s+)?{_NUM}", low)
        if m and _num(m):
            s["position"] = _num(m)
        elif "grid" not in s:
            m = re.search(r"\bp(\d{1,2})\b", low)
            if m:
                s["position"] = int(m.group(1))
        m = re.search(r"\btop\s+(\d{1,2}|" + "|".join(CARDINALS) + r")\b", low)
        if m:
            v = m.group(1)
            s["limit"] = int(v) if v.isdigit() else CARDINALS[v]

    # ================================================================== span matching
    def _match_spans(self, toks):
        found = []
        for n in range(min(self.g.max_len, len(toks)), 0, -1):
            for i in range(len(toks) - n + 1):
                key = tuple(toks[i:i + n])
                if key in self.g.aliases:
                    found.append({"start": i, "end": i + n, "cands": set(self.g.aliases[key])})
        chosen, taken = [], set()
        for sp in sorted(found, key=lambda s: (-(s["end"] - s["start"]), s["start"])):
            rng = set(range(sp["start"], sp["end"]))
            if rng & taken:
                continue
            taken |= rng
            chosen.append(sp)
        return chosen

    def _codes(self, message, toks, spans):
        taken = {i for sp in spans for i in range(sp["start"], sp["end"])}
        extra = []
        for code in set(re.findall(r"\b[A-Z]{3}\b", message)):
            ids = self.g.codes.get(code)
            if not ids:
                continue
            for i, t in enumerate(toks):
                if t == code.lower() and i not in taken:
                    extra.append({"start": i, "end": i + 1, "cands": {("driver", d, "code") for d in ids}})
        return extra

    def _family_forename(self, toks, spans, cache):
        """'And Mick?' after Michael Schumacher -> Mick Schumacher: a first name alone counts only
        when it belongs to a driver with the same surname as a driver in the cache."""
        surnames = {normalize(self.g.drivers[cache[k]]["surname"]) for k in ("driverId", "driverId2")
                    if cache.get(k) in self.g.drivers}
        if not surnames:
            return []
        taken = {i for sp in spans for i in range(sp["start"], sp["end"])}
        extra = []
        for d in self.g.drivers.values():
            if normalize(d["surname"]) in surnames and d["driverId"] not in (cache.get("driverId"), cache.get("driverId2")):
                fore = normalize(d["forename"]).split()
                for i in range(len(toks) - len(fore) + 1):
                    if toks[i:i + len(fore)] == fore and i not in taken:
                        extra.append({"start": i, "end": i + len(fore), "cands": {("driver", d["driverId"], "family")}})
        return extra

    # ================================================================== resolution
    def _year_window(self, slots, cache):
        src = slots if any(k in slots for k in ("year", "yearFrom", "yearTo")) else cache
        if src.get("year") is not None:
            return src["year"], src["year"]
        if src.get("yearFrom") is not None or src.get("yearTo") is not None:
            return src.get("yearFrom") or MIN_YEAR, src.get("yearTo") or MAX_YEAR
        return None

    def _active(self, etype, eid, years):
        if years is None:
            return True
        if etype == "race":
            r = self.g.races.get(eid, {})
            yrs = set(r.get("Years") or range(r.get("First_Year", 0), (r.get("Last_Year") or 0) + 1))
            return any(years[0] <= y <= years[1] for y in yrs)
        first, last = self.g.seasons(etype, eid)
        if first is None:
            return False
        return first <= years[1] and last >= years[0]

    def _resolve(self, sp, toks, years, cache, out):
        cands = sp["cands"]
        types = {c[0] for c in cands}
        text = " ".join(toks[sp["start"]:sp["end"]])
        prev = toks[sp["start"] - 1] if sp["start"] > 0 else ""

        # ---- collisions between types on the same words
        if "circuit" in types and "race" in types:
            cands = {c for c in cands if c[0] != "race"}                   # "monaco": circuit + year finds the race
        types = {c[0] for c in cands}
        if "constructor" in types and "circuit" in types:
            keep = "circuit" if prev in ("at", "in", "around", "on") else "constructor"
            cands = {c for c in cands if c[0] == keep}
        types = {c[0] for c in cands}
        if "driver" in types and "circuit" in types:
            keep = "circuit" if prev in ("at", "in", "around", "on") else "driver"
            cands = {c for c in cands if c[0] == keep}
        types = {c[0] for c in cands}
        if "driver" in types and "constructor" in types:
            d_max = max(self.g.races_count("driver", c[1]) for c in cands if c[0] == "driver")
            k_max = max(self.g.races_count("constructor", c[1]) for c in cands if c[0] == "constructor")
            full_name = any(c[2] in ("full", "alias") for c in cands if c[0] == "driver")
            if full_name:                                        # "Bruce McLaren"
                keep = "driver"
            elif prev in ("for", "with", "team", "at"):           # "drove for McLaren", "at McLaren"
                keep = "constructor"
            elif d_max >= CROSS_TYPE_RATIO * k_max:               # "Prost": Alain 202 races vs team 83
                keep = "driver"
            elif k_max >= CROSS_TYPE_RATIO * d_max:               # "Williams", "Brabham"
                keep = "constructor"
            else:
                keep = None                                      # comparable -> ask the user
            if keep:
                cands = {c for c in cands if c[0] == keep}
        types = {c[0] for c in cands}

        ids = sorted({(c[0], c[1]) for c in cands}, key=lambda x: str(x))
        if len(ids) == 1:
            etype, eid = ids[0]
            return etype, eid, next(c[2] for c in cands if c[1] == eid)

        # ---- several candidates of one or two types
        # 1. the session cache
        cached = {("driver", cache.get("driverId")), ("driver", cache.get("driverId2")),
                  ("constructor", cache.get("constructorId")), ("circuit", cache.get("circuitId")),
                  ("race", cache.get("raceName"))}
        in_cache = [x for x in ids if x in cached]
        if len(in_cache) == 1:
            return in_cache[0][0], in_cache[0][1], "cache"
        # 2. active in the question's seasons
        active = [x for x in ids if self._active(x[0], x[1], years)]
        if years is not None and active:
            ids = active
            if len(ids) == 1:
                return ids[0][0], ids[0][1], "season"
        # races: several official names for one country ("Brazil" -> Brazilian / Sao Paulo)
        if types == {"race"}:
            best = max(ids, key=lambda x: self.g.races.get(x[1], {}).get("Editions", 0))
            return best[0], best[1], "most editions"
        # 3. dominance by number of races
        counted = sorted(ids, key=lambda x: self.g.races_count(x[0], x[1]), reverse=True)
        top, second = counted[0], counted[1]
        if self.g.races_count(*top) >= DOMINANCE * max(1, self.g.races_count(*second)):
            others = ", ".join(self.g.describe(t, i) for t, i in counted[1:4])
            out.notes.append(f"'{text}' read as {self.g.describe(*top)}; also matches {others}.")
            return top[0], top[1], "most races"
        # 4. ask the user
        slot = SLOT_OF[counted[0][0]] if len(types) == 1 else "entity"
        out.ambiguities.append({"text": text, "slot": slot,
                                "candidates": [(t, i, self.g.describe(t, i)) for t, i in counted[:6]]})
        return None

    # ================================================================== display / masking
    def _label(self, etype, eid):
        if etype == "driver":
            return self.g.driver_name(eid)
        if etype == "constructor":
            return self.g.constructor_name(eid)
        if etype == "circuit":
            return self.g.circuit_name(eid)
        return eid

    def _mask(self, toks, spans):
        out, i = [], 0
        by_start = {sp["start"]: sp for sp in spans}
        while i < len(toks):
            sp = by_start.get(i)
            if sp and sp.get("type"):
                out.append(MASK_WORD[sp["type"]])
                i = sp["end"]
                continue
            out.append("year" if re.fullmatch(r"(19|20)\d\d", toks[i]) else toks[i])
            i += 1
        return " ".join(out)
