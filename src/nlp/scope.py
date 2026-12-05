"""
Scope and follow-up rules shared by BOTH intent classifiers.

Out of scope is decided by rules, never by low similarity alone (brief, Section 1.a):
  1. explicit_oos(): a topic the graph cannot answer (sprints, salaries, lap-by-lap times,
     tyres, weather, other sports, opinions, "why" questions ...)
  2. in_domain(): no Formula 1 word and no recognised entity -> not about F1
A message that is about F1 but that no classifier is sure about gets "please rephrase", not a refusal.
"""
import re

from .normalize import strip_accents

OOS_RULES = [
    ("sprint races are not in the graph", r"\bsprints?\b|\bsprint (race|shootout|qualifying)\b"),
    ("money is not in the graph",
     r"\b(salar(y|ies)|net worth|wages?|money|contracts?|sponsor\w*|budget|ticket\w*|prices?|cost)\b"
     r"|\bhow much (does|did|do|is|was) .{0,40}\b(earn|make|paid|worth|cost)\b|\$|\bdollars?\b|\beuros?\b"),
    ("lap-by-lap and timing data are not in the graph",
     r"\blap \d+\b|\blap[- ]by[- ]lap\b|(?<!fastest )\blap times? (on|in lap|per)\b|\bsector\w*\b"
     r"|\btelemetry\b|\btop speed\b|\bspeed traps?\b|\bgaps? (to|between)\b|\bintervals?\b|\blap charts?\b"),
    ("tyres, cars and incidents are not in the graph",
     r"\btyres?\b|\btires?\b|\bcompounds?\b|\bengines?\b|\bpower units?\b|\bhorsepower\b|\bdownforce\b"
     r"|\bdrs\b|\bsafety cars?\b|\bred flags?\b|\bpenalt(y|ies)\b|\bcrash\w*\b|\binjur\w*\b|\bovertakes?\b"
     r"|\bweight of the car\b|\bcar (setup|design|weight|livery)\b|\bfuel\b"),
    ("personal life is not in the graph",
     r"\b(girlfriend|wife|husband|married|kids|children|instagram|twitter|tiktok|social media|house|hobby|hobbies)\b"),
    ("opinions are not facts in the graph",
     r"\b(greatest|goat|favou?rite|overrated|underrated|best driver ever|best ever|should i|do you think|your opinion|in your opinion)\b"),
    ("causes and reasons are not in the graph", r"^\s*why\b|\bwhy did\b|\bwhy was\b|\bwhy is\b|\breason\w* (for|why)\b"),
    ("live and future data are not in the graph",
     r"\b(live|right now|today|tonight|tomorrow|this weekend|next race|next season|next year|upcoming|currently|current standings)\b"),
    ("not about Formula 1",
     r"\b(weather|temperature|rain forecast|football|soccer|fifa|world cup|champions league|premier league|uefa|nba|nfl|tennis|golf|cricket|basketball"
     r"|olympics?|motogp|nascar|indycar|formula e|le mans|wec|rally|recipe|cook\w*|poem|song|lyrics|joke|movie|film"
     r"|stock|bitcoin|crypto|capital of|president|election|translate|homework|essay|python|javascript)\b"),
]
_OOS = [(reason, re.compile(p, re.I)) for reason, p in OOS_RULES]

DOMAIN = re.compile(
    r"\b(f1|formula ?(1|one)|grand prix|gp|races?|raced|racing|drivers?|teams?|constructors?|circuits?|tracks?"
    r"|seasons?|champion\w*|podiums?|poles?|qualif\w*|grid|pit\w*|laps?|wins?|won|winner|victor\w*|points?"
    r"|finish\w*|retire\w*|dnfs?|predict\w*|teammates?|standings|stops?)\b", re.I)

FOLLOWUP = re.compile(
    r"^\s*(and|also|what about|how about|what of|same (for|question)|then|ok(ay)?,? (and|what about)|now)\b"
    r"|\b(he|his|him|she|her|they|their|them)\b"
    r"|\b(that|this|the same) (race|season|year|team|driver|circuit|grand prix|gp|period)\b|\bthere\b", re.I)

# words that carry no intent: a message made only of these + entities is a bare follow-up
FILLER = {
    "and", "in", "what", "about", "how", "the", "for", "of", "at", "then", "also", "same", "question",
    "please", "again", "one", "is", "was", "it", "that", "this", "there", "so", "ok", "okay", "now",
    "instead", "with", "a", "an", "to", "from", "between", "since", "before", "after", "until", "year",
    "driver", "team", "circuit", "grand", "prix", "season", "too", "as", "well", "him", "her", "them",
    "his", "he", "they", "do", "does", "did", "on", "vs", "or", "abt", "hmm", "race", "races", "gp",
}


def explicit_oos(message):
    """Reason string if the message asks for something the graph cannot answer, else None."""
    text = strip_accents(message or "").lower()
    for reason, pat in _OOS:
        if pat.search(text):
            return reason
    return None


def in_domain(message, extraction):
    return extraction.has_entity or DOMAIN.search(strip_accents(message or "")) is not None


def is_followup(message):
    return FOLLOWUP.search(strip_accents(message or "").lower()) is not None


def is_bare_followup(masked_text):
    """'what about driver', 'and in year', 'year' -> True: no word that names an intent."""
    words = [w for w in masked_text.split() if w not in FILLER]
    return len(words) == 0
