"""
Rule-based intent classifier (Milestone 3, Section 1.a, approach 1).

Every intent has weighted keyword / paraphrase patterns. A message gets the sum of the weights
of the patterns it matches, plus small bonuses from the SHAPE of the extracted entities
(two drivers -> head_to_head, a circuit and nothing else -> circuit_facts ...).
The highest total wins. If no keyword pattern matched at all, the message does not name an
intent (result.intent = None) - the pipeline then treats it as a follow-up or asks to rephrase.

Out of scope is NOT decided here: scope.explicit_oos() and scope.in_domain() run first,
the same for both classifiers.
"""
import re
from dataclasses import dataclass, field

from .normalize import strip_accents

P = {
    "podium_prediction": [
        (r"\bpredict\w*\b|\bprediction\b|\bforecast\w*\b", 8),
        (r"\b(chances?|probabilit\w*|odds|likelihood)\b", 8),
        (r"\b(how |is it |is a |be )?likely\b|\brealistic\b", 6),
        (r"\bwill \w+( \w+)? (finish|get|make|be|end up|reach|take|score|win|land)\b", 6),
        (r"\b(can|could|would) \w+( \w+)? (finish|get|make|be|reach) .{0,25}\b(podium|top (three|3))\b", 6),
        (r"\bif \w+( \w+)? (starts?|qualif\w*)\b", 5),
        (r"\b(the |podium |use the |run the )model\b", 8),
        (r"\bestimate\b", 4),
    ],
    "driver_profile": [
        (r"\bnationality\b|\bwhich country is \w+( \w+)? from\b|\bwhat country (is|does) \w+( \w+)? (from|come)\b"
         r"|\bwhere is \w+( \w+)? from\b|\bcome from\b|\bis \w+( \w+)? from\b", 6),
        (r"\bborn\b|\bbirth\w*\b|\bhow old\b|\bage of\b|\bbirthday\b|\bdate of birth\b", 6),
        (r"\b(car|race|racing|permanent|driver|his) number\b|\bwhat number\b|\bnumber (does|did) \w+( \w+)? (race|drive|use)\b", 6),
        (r"\b(driver |three[- ]letter |3[- ]letter )?code\b|\babbreviation\b", 5),
        (r"\b(which|what|every|all the|list the) teams?\b.{0,40}\b(drive|drove|driven|race|raced|been) (for|with)\b"
         r"|\bteams? .{0,20}(drove|driven|raced) for\b", 6),
        (r"\bwho (is|was|exactly is)\b|\btell me about\b|\bprofile\b|\bbio(graphy)?\b|\bintroduce\b", 4),
        (r"\bdebut\w*\b|\bcareer span\b|\bwhich seasons did\b|\bwhen did \w+( \w+)? (start|begin|retire)\b|\bstart racing in\b", 4),
    ],
    "head_to_head": [
        (r"\bhead[ -]?to[ -]?head\b", 6),
        (r"\b(vs|versus|v)\b|\bagainst\b", 4),
        (r"\bcompar\w*\b|\bstacks? up\b|\bmeasure up\b|\bupper hand\b|\bcame out on top\b|\bfare\w* against\b", 4),
        (r"\b(ahead|in front)\b.{0,20}\b(more|often|times)\b|\bmore often\b|\bahead of\b", 4),
        (r"\bbeat\w*\b|\boutperform\w*\b|\bout(qualif|scor|finish|rac|pac)\w*\b|\bwho beat whom\b", 4),
        (r"\bteam ?mates?\b|\bteammate battle\b|\bintra[- ]team\b", 4),
        (r"\bbetween \w+ and \w+\b", 1),
        (r"\bshared?\b|\bboth (ran|raced|entered|drove)\b", 3),
    ],
    "race_results": [
        (r"\bwho won\b|\bwinner\b|\bwon the\b|\btook (the )?(victory|win)\b|\bchequered flag\b|\bcheckered flag\b|\bdid \w+( \w+)? win\b", 4),
        (r"\b(on|made) the podium\b|\bpodium finishers\b|\bwho (was|were|finished) on the podium\b|\btop (three|3) of\b|\bpodium (at|in|of) the\b", 4),
        (r"\b(finish\w*|end(ed)? up|came|placed|ended)\b.{0,15}\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(st|nd|rd|th)|p\d+)\b", 4),
        (r"\b(what|which) position did\b|\bwhere did \w+( \w+)? finish\b|\bdid \w+( \w+)? finish\b", 4),
        (r"\bfastest lap\b", 6),
        (r"\bwon (in|at)\b", 3),
        (r"\bresults? (of|for)\b|\bclassification\b|\bfinishing order\b|\bfull (result|order)\b|\btop (ten|10) of\b", 4),
        (r"\b(race|grand prix|gp)\b", 1),
    ],
    "circuit_facts": [
        (r"\bwhere (is|exactly is|'s)\b|\blocat\w*\b|\bwhat city\b|\bin which city\b", 4),
        (r"\b(which|what) country (hosts|is)\b|\bin which country\b|\bcountry hosts\b", 4),
        (r"\b(held|hosted|host|staged|stage)\b", 4),
        (r"\b(first|last)\b.{0,20}\b(race|grand prix|gp|time|appear\w*|host\w*|calendar)\b|\bfirst appear\w*\b", 3),
        (r"\b(most|record) (wins|victories)\b|\bwon the most\b|\bmost successful\b|\bmost victories at\b|\bwho (has )?won .{0,15} at\b"
         r"|\bwhich drivers (have )?won (at|in)\b", 4),
        (r"\b(altitude|elevation|above sea level|coordinates|latitude|longitude|how high)\b", 6),
        (r"\b(circuits?|tracks?|venues?)\b", 2),
    ],
    "qualifying_grid": [
        (r"\bpoles?\b|\bpole positions?\b|\bpole[- ]?sitters?\b", 5),
        (r"\bqualif\w*\b|\bq[123]\b|\bshoot[- ]?out\b", 5),
        (r"\bgrid\b|\bstarting (grid|position|order)\b|\bfront row\b", 3),
        (r"\bstart(ed|ing)? (from|on|in)\b|\bwhere he started\b|\bthan where \w+ started\b", 2),
        (r"\b(gain\w*|climb\w*|climber|made up|moved up|positions? (gained|lost)|places? (gained|lost)|lost the most)\b", 4),
        (r"\bfinish(ed)? better than\b|\bgrid (vs|versus|to) (finish|result)\b", 3),
    ],
    "pit_stops": [
        (r"\bpit[ -]?stops?\b|\bpitstops?\b|\bpit visits?\b", 6),
        (r"\bpit(ted|ting|s)?\b|\bvisit(ed)? the pits\b|\bbox(ed)?\b", 5),
        (r"\bstops?\b|\bstopped\b", 3),
        (r"\bpit lane\b|\bstrateg\w*\b|\b(one|two|three)[- ]stop\w*\b", 3),
    ],
    "season_history": [
        (r"\b(changed|change|switched|switch|moved|move|swapped|joined)\b.{0,20}\bteams?\b|\bteam (changes?|switch\w*|moves?)\b|\bnew teams?\b|\bswitched teams\b", 7),
        (r"\bchampion\w*\b|\btitle\b|\bstandings\b|\bpoints (leader|table)\b|\bleading the\b|\bled the\b|\bleader\b|\btopped\b|\btop the\b", 5),
        (r"\b(scored|got|had|earned|amassed|collected) the most points\b|\bmost points\b|\bhighest points\b", 5),
        (r"\bhow many (drivers|races|rounds|constructors|teams|grands? prix|gps|different (race )?winners)\b(?!.{0,20}\b(did|has|have)\b)", 5),
        (r"\b(top|best) (\d+|three|five|ten) (drivers|teams|constructors)\b|\branking\b|\btable\b|\bon the .{0,10}calendar\b", 4),
        (r"\b(season|calendar|competed)\b", 1),
    ],
    "constructor_performance": [
        (r"\breliab\w*\b|\bdependab\w*\b|\bfinish(ing)? rate\b|\bdnfs?\b|\bretire\w*\b|\bclassified\b|\bpercentage of\b|\bshare of\b", 5),
        (r"\b(team|constructor)('?s)? (points|wins|results|performance|record)\b|\bconstructor record\b|\bpoints haul\b", 3),
        (r"\b(cars?)\b", 2),
    ],
    "driver_performance": [
        (r"\bhow many (wins|points|podiums|races|victories|grands? prix|gps|top[- ](three|3|ten|10) finishes)\b", 3),
        (r"\b(win|won|wins|points|podiums?|victories|scored|score|tally|total)\b", 2),
        (r"\bhow many times\b|\bever win\b|\bever won\b", 3),
        (r"\baverage (finish\w*|position|result)\b|\btypical finish\w*\b|\bcareer\b|\bper season\b|\byear by year\b"
         r"|\bseason by season\b|\beach season\b|\byearly\b|\bper year\b|\brecord at\b|\bstats\b|\bstatistics\b|\bhow successful\b|\bperform\w*\b"
         r"|\bhow (did|has) \w+( \w+)? (do|go)\b|\btop[- ]three finishes\b", 3),
    ],
}
_P = {k: [(re.compile(p, re.I), w) for p, w in v] for k, v in P.items()}


@dataclass
class RuleResult:
    intent: str = None
    scores: dict = field(default_factory=dict)
    matched: dict = field(default_factory=dict)   # intent -> patterns that fired (for the trace)
    named: bool = False                           # did a keyword pattern fire at all?


class RuleIntentClassifier:
    name = "rules"

    def classify(self, message, extraction=None):
        text = strip_accents(message or "").lower()
        scores, matched = {}, {}
        for intent, pats in _P.items():
            hits = [(p.pattern[:40], w) for p, w in pats if p.search(text)]
            scores[intent] = sum(w for _, w in hits)
            if hits:
                matched[intent] = hits
        named = any(v > 1 for v in scores.values())
        if extraction is not None:
            self._entity_bonus(scores, extraction)
        best = max(scores, key=scores.get)
        res = RuleResult(scores=scores, matched=matched, named=named)
        if named and scores[best] > 0:
            res.intent = best
        return res

    @staticmethod
    def _entity_bonus(scores, ex):
        s = ex.slots
        n_drivers = sum(1 for k in ("driverId", "driverId2") if k in s)
        has_team, has_circ, has_race = "constructorId" in s, "circuitId" in s, "raceName" in s
        single_year = "year" in s
        # generic stats words ("points", "wins", "how many") describe performance; WHO it is about
        # decides whose performance: two drivers -> comparison, a team and no driver -> team
        if n_drivers >= 2:
            scores["head_to_head"] += 5 + scores["driver_performance"]
            scores["driver_performance"] = 0
        elif n_drivers == 1:
            scores["driver_performance"] += 2
            scores["driver_profile"] += 1
            scores["podium_prediction"] += 1
        if has_team and n_drivers == 0:
            scores["constructor_performance"] += 4 + scores["driver_performance"]
            scores["driver_performance"] = 0
        if has_circ and n_drivers == 0 and not has_team and not single_year:
            scores["circuit_facts"] += 3
        if (has_race or has_circ) and single_year:
            scores["race_results"] += 2
            scores["qualifying_grid"] += 1
            scores["pit_stops"] += 1
        if single_year and n_drivers == 0 and not (has_team or has_circ or has_race):
            scores["season_history"] += 2
        if "position" in s:
            scores["race_results"] += 2
        if ("grid" in s or "quali_pos" in s) and n_drivers:
            scores["podium_prediction"] += 2
        if ex.ambiguities:                       # a name we could not resolve is still a driver/team
            scores["driver_performance"] += 1
