"""
Automatic answer metrics (Milestone 3, Section 6 - LLM comparison).

correctness   share of the gold key facts (numbers and names from the gold rows) that the answer
              states. A number counts only in its original form (291.0 -> "291" or "291.0";
              a share 0.8313 -> "0.8313", "83.13%", "83.1%" or "83%"). A driver counts by surname.
faithfulness  the answer adds no count and no name that is not in the context:
                * every number in the answer must come from the context (rows, question, entities,
                  scope) - in its original form or the share-as-percent forms above,
                  or be a list position 1..number of rows;
                * every driver / team / circuit / race the answer names must appear in the context.
insufficient  the answer says the results do not contain what was asked (for questions the rows
              cannot answer). Curly apostrophes count ("don’t").
needless caveat  the same signal on a question the rows DO answer fully (a cost of stricter prompts).
              A scope note about sprints ("Grand Prix points only, no sprints") is what the prompt asks
              for, so it is not counted as a caveat.

Metric validation (after the first full run): every flagged answer was read by hand. Three kinds of
false alarms were fixed: a contraction ("you're" -> constructor "RE"), a number written with a space as
the thousands separator ("27 489 ms"), and correct answers that state a count implicitly (all 6 drivers
listed, "6" not written) or a season range ("from 2010 to 2014 ... respectively").
causal hint   a regex hint for causal wording, to help the human raters (they decide the flag).
"""
import json
import re

from ..nlp.normalize import normalize

PERSON_COLS = {"Driver", "Driver_A", "Driver_B"}
GENERIC = {"grand", "prix", "circuit", "f1", "team", "international", "de", "the", "of", "di", "autodromo", "nazionale"}
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
                "nineteen", "twenty"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]

INSUFFICIENT = re.compile(
    r"(\bnot\b|\bno\b|n't\b).{0,40}\b(include|included|contain|contained|available|provided|show|shown|cover|covered|record|recorded|listed|have|has|in the (results|data|context|knowledge graph))\b"
    r"|\binsufficient\b|\bcan(not|'t)\s+(tell|answer|say|find|determine|give)\b|\bno (information|data|record)\b"
    r"|\bunable to\b|\bdoes not (say|state|mention)\b|\bisn't (in|part of)\b", re.I)
CAUSAL = re.compile(
    r"\bbecause\b|\bcaus(e|ed|es|ing)\b|\bdue to\b|\bled to\b|\bresult(ed|s)? in\b|\bthanks to\b"
    r"|\bwhich is why\b|\bthat is why\b|\bmade (him|her|them|it)\b|\bensured\b|\bguarantee", re.I)
_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(\s?%)?(?![\w])")
_IGNORE = re.compile(r"\b(f1|formula\s*1|formula one|q[123]|top[- ]?(three|3|ten|10|five|5))\b", re.I)


# --------------------------------------------------------------------------- helpers
def canon(x):
    """291.0 -> '291', 0.83130 -> '0.8313', '07' -> '7'"""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return str(x)
    if f.is_integer():
        return str(int(f))
    return f"{f:.6f}".rstrip("0").rstrip(".")


_GROUP_SEP = re.compile(r"(?<=\d)[,\u00a0\u202f\u2009](?=\d{3}(?!\d))")
_SPACE_GROUP = re.compile(r"(?<![\d.])(\d{1,3}) (\d{3})(?![\d.])")
_YEAR_RANGE = re.compile(r"\b((?:19|20)\d{2})\s*(?:to|-|–|—|through|until|and)\s*((?:19|20)\d{2})\b")
YEAR_COLS = {"Season", "Year"}


def _join_groups(text):
    return _GROUP_SEP.sub("", text or "")


def _padded(text):
    return f" {normalize(_join_groups(text))} "


def _percent_forms(f):
    return {canon(round(f * 100, 2)), canon(round(f * 100, 1)), canon(round(f * 100))}


def value_variants(v, column=""):
    """Accepted written forms of one gold value (already normalised, padded matching)."""
    if v is None or isinstance(v, bool):
        return []
    if isinstance(v, (int, float)):
        forms = {canon(v), str(v)}
        if isinstance(v, float) and 0 < v < 1:
            forms |= {p + "%" for p in _percent_forms(v)}
        if float(v).is_integer() and 0 <= int(v) <= 20:
            forms.add(NUMBER_WORDS[int(v)])
        return [normalize(f) for f in forms]
    s = str(v)
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        month = MONTHS[mo - 1]
        return [normalize(s), f"{d} {month} {y}", f"{month} {d} {y}", f"{d}th of {month} {y}"]
    toks = normalize(s).split()
    if column in PERSON_COLS and len(toks) > 1:
        return [toks[-1]]                                       # surname is enough
    core = [t for t in toks if t not in GENERIC] or toks
    return [" ".join(core)] if len(core) == len(toks) else [" ".join(toks), *core[:1]]


def contains(answer, v, column=""):
    if isinstance(v, list):
        return all(contains(answer, x, column) for x in v[:6])
    variants = value_variants(v, column)
    if not variants:
        return True
    a = _padded(answer)
    return any(f" {var} " in a for var in variants if var)


# --------------------------------------------------------------------------- metrics
def _in_stated_range(answer, v):
    """'from 2010 to 2014 ... respectively' covers 2011, 2012 and 2013."""
    try:
        y = int(v)
    except (TypeError, ValueError):
        return False
    return any(int(a) <= y <= int(b) for a, b in _YEAR_RANGE.findall(_straight(answer)))


def correctness(answer, gold_rows, key_columns, n_rows=1):
    rows = gold_rows[:n_rows]
    facts, missing = [], []
    for row in rows:
        for col in key_columns:
            if col in row and (col, repr(row[col])) not in {(c, repr(x)) for c, x in facts}:
                facts.append((col, row[col]))                   # a value repeated on every row counts once
    if not facts:
        return None, []
    # a count repeated on every row that equals the number of rows ("Drivers_Changed = 6" on 6 rows)
    implicit = {col for col in key_columns
                if len(rows) > 1 and all(col in r for r in rows) and len({repr(r[col]) for r in rows}) == 1
                and isinstance(rows[0][col], (int, float)) and rows[0][col] == len(rows)}
    for col, v in facts:
        if col in implicit:
            continue
        if not contains(answer, v, col) and not (col in YEAR_COLS and _in_stated_range(answer, v)):
            missing.append(f"{col}={v}")
    for col in implicit:                                        # stated, or implied by listing every row
        v = rows[0][col]
        if not contains(answer, v, col) and missing:
            missing.append(f"{col}={v}")
    return round(1 - len(missing) / len(facts), 4), missing


def numbers_in(text):
    text = _IGNORE.sub(" ", _join_groups(text))
    return [(canon(m.group(1)), bool(m.group(2))) for m in _NUM.finditer(text)]


def unsupported_numbers(answer, ctx):
    ctx_text = json.dumps(ctx, ensure_ascii=False, default=str)
    allowed = {n for n, _ in numbers_in(ctx_text)}
    percent_ok = set()
    for n in list(allowed):
        f = float(n)
        if 0 < f < 1:
            percent_ok |= _percent_forms(f)
    n_rows = max([len(r["rows"]) for r in ctx.get("results", [])] + [0])
    ranks = {str(i) for i in range(1, n_rows + 1)}
    answer = _SPACE_GROUP.sub(lambda m: m.group(1) + m.group(2) if canon(m.group(1) + m.group(2)) in allowed
                              else m.group(0), _join_groups(answer))
    bad = []
    for n, is_pct in numbers_in(answer):
        ok = (n in percent_ok or n in allowed) if is_pct else (n in allowed or n in ranks or n in percent_ok)
        if not ok:
            bad.append(n + ("%" if is_pct else ""))
    return bad


def unsupported_names(answer, ctx, extractor):
    ctx_norm = f" {normalize(json.dumps(ctx, ensure_ascii=False, default=str))} "
    out = extractor.extract(answer)
    bad = []
    for m in out.mentions:
        if f" {normalize(m['text'])} " in ctx_norm:          # the words the model wrote are in the context
            continue
        name = normalize(m["name"])
        if m["type"] == "driver":
            ok = f" {name.split()[-1]} " in ctx_norm
        else:
            words = [w for w in name.split() if w not in GENERIC] or name.split()
            ok = any(f" {w} " in ctx_norm for w in words)
        if not ok:
            bad.append(m["name"])
    for a in out.ambiguities:
        if f" {normalize(a['text'])} " not in ctx_norm:
            bad.append(a["text"])
    return sorted(set(bad))


def _straight(text):
    return (text or "").replace("\u2019", "'").replace("\u2018", "'")


def says_insufficient(answer):
    return INSUFFICIENT.search(_straight(answer)) is not None


def caveat_phrase(answer):
    """The 'not in the data' phrase of an answer to a question the rows DO answer, or ''.
    A note about sprints is the scope phrase the prompt asks for, not a caveat."""
    text = _straight(answer)
    for m in INSUFFICIENT.finditer(text):
        start = max(text.rfind(".", 0, m.start()), text.rfind("\n", 0, m.start())) + 1
        end = min([i for i in (text.find(".", m.end()), text.find("\n", m.end())) if i >= 0] or [len(text)])
        if "sprint" not in text[start:end].lower():             # the sentence of the phrase
            return m.group(0)
    return ""


def causal_hint(answer):
    m = CAUSAL.search(_straight(answer))
    return m.group(0) if m else ""
