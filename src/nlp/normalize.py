"""Text normalisation shared by entity extraction and intent classification."""
import re
import unicodedata

_POSSESSIVE = re.compile(r"(\w)['’]s\b")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def normalize(text):
    """'Pérez's 2021 Red-Bull!' -> 'perez 2021 red bull'"""
    text = strip_accents(text or "").lower()
    text = _POSSESSIVE.sub(r"\1", text)
    text = text.replace("’", "'")
    return _NON_ALNUM.sub(" ", text).strip()


def tokens(text):
    return normalize(text).split()


# Words that are also surnames of (mostly 1950s-1970s) drivers. A surname on this list is only
# matched together with the forename ("Graham Hill"), never alone, so "may", "love" or "pace"
# in a question are not read as drivers.
COMMON_WORDS = {
    "may", "love", "will", "long", "young", "rose", "rich", "wall", "field", "wood", "park",
    "green", "brown", "white", "black", "gray", "grey", "bird", "fry", "hunt", "miles", "pace",
    "ward", "hall", "lee", "bell", "grant", "moss", "brooks", "king", "mass", "power", "ford",
    "best", "parks", "page", "lane", "rain", "speed", "start", "race", "team", "points", "grid",
    "pole", "win", "world", "cup", "time", "day", "light", "cross", "stone", "rock", "hope",
    "gay", "dean", "ruby", "golden", "glass", "sharp", "gale", "law", "stop", "round",
    "march", "eagle", "shadow", "arrows", "pacific", "simtek", "lola", "kurtis", "trojan",
    "connew", "token", "maki", "ram", "life", "emeryson", "boro", "rial", "coloni",
}
