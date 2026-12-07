"""
Explanation fidelity (Section 6): the features named in the explanation match the top local contributions.

For one explanation and its prediction:
  top          the 3 features with the largest |SHAP| (ignoring |SHAP| < 0.01)
  named        top features the text mentions: the form label, a synonym, or a paraphrase pattern
               ("McLaren's recent team podium rate" = Team's podium rate, last 10 races)
  direction    a sentence that names the feature says up for a positive contribution
               ("pushed up", "boost", "+9.3") or down for a negative one ("weighed against", "-1.5")
  fidelity     share of the top features named WITH the correct direction  (0-1)
  coverage     share of the top features named at all
  probability  the stated probability matches the model's (85.9%, 86%, 85.9 %, 0.859)
  causal       causal wording that presents a contribution as a cause; a negated disclaimer
               ("not a guarantee", "not causes") is the opposite and is not flagged
  numbers      numbers not in the context; sizes rounded from the context ("about +36" for +36.4)
               are allowed, because the task asks for rough sizes

Metric validation (first live run): unicode spaces and hyphens written by GPT-OSS ("85.9 %",
"‑1.5"), negated disclaimers and paraphrased feature names were false alarms; fixed and re-scored.
"""
import re

from ..predict.features import feature_synonyms
from .metrics import canon, causal_hint, numbers_in

UP = re.compile(r"\b(up|upward|raise[sd]?|raising|increas\w*|boost\w*|lift\w*|help\w*|higher|positive\w*|"
                r"in (his|her|their) favou?r|adds?|added|adding|plus|strengthen\w*|support\w*|favou?r\w*)\b"
                r"|\+\s?\d", re.I)
DOWN = re.compile(r"\b(down|downward|lower\w*|reduc\w*|decreas\w*|hurt\w*|drag\w*|pull\w*|cut|cuts|negative\w*|"
                  r"against|weigh\w* (against|on)|subtract\w*|costs?|took|takes|minus|weaken\w*|hold\w* back|"
                  r"held back|offset\w*|count\w* against)\b|(?<![\w.])-\s?\d", re.I)

_TEAM = r"(?:team|constructor|car|squad|outfit|{team})"
# paraphrases the form labels miss (used only for scoring, not for reading the chat)
PATTERNS = {
    "grid_pos": r"\bgrid\b|\bstart(?:s|ing)?\b[^.;]{0,25}\b(?:p\d+|\d+(?:st|nd|rd|th)|pole|front|position|slot|spot|"
                r"first|second|third|fourth|fifth|sixth)\b|\bp\d{1,2}\b",
    "grid_is_zero": r"\bpit[- ]lane\b",
    "grid_drop": r"\bpenalt\w*|\bgrid drop|\bplaces? lost",
    "quali_pos": r"\bqualif\w*\b[^.;]{0,20}\b(?:position|place|result|p\d+|\d+(?:st|nd|rd|th))\b|\bqualified\b",
    "quali_gap_pct": r"\bgap\b[^.;]{0,25}\bpole\b|\bpole\b[^.;]{0,15}\b(?:time|lap|gap)\b|\bqualifying "
                     r"(?:pace|gap|deficit|lap|time|speed)|\bslower than\b|\boff (?:the )?pole\b|\bbehind (?:the )?pole\b",
    "drv_podium_last10": r"\b(?:his|her|driver.s|own)\b[^.;]{0,25}\b(?:recent|last (?:10|ten))\b[^.;]{0,25}\bpodium"
                         r"|\bpodiums?\b[^.;]{0,30}\b(?:his|her) (?:last|recent)",
    "drv_finish_last5": r"\baverag\w*\b[^.;]{0,25}\bfinish|\bfinish\w*\b[^.;]{0,25}\b(?:last (?:5|five)|recent)\b"
                        r"|\brecent (?:finishes|results|form)\b",
    "drv_podium_career": r"\bcareer\b[^.;]{0,25}\bpodium|\bpodium\w*\b[^.;]{0,25}\bcareer\b",
    "drv_races_before": r"\bexperience\b|\b(?:races|starts|entries) (?:before|so far|to (?:his|her) name)",
    "con_podium_last10": r"\b" + _TEAM + r"\W[^.;]{0,40}\bpodium|\bpodium\w*\b[^.;]{0,30}\b" + _TEAM + r"\b",
    "con_races_before": r"\b" + _TEAM + r"\W[^.;]{0,25}\b(?:experience|history|races before|races so far)\b",
    "drv_std_pos": r"\b(?:championship|standings?)\b[^.;]{0,20}\b(?:position|place|p\d+|\d+(?:st|nd|rd|th))\b"
                   r"|\b(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth) (?:place )?in the (?:championship|standings)",
    "drv_std_points_share": r"\bpoints?\b[^.;]{0,30}\b(?:leader|leading driver)\b",
    "con_std_pos": r"\b" + _TEAM + r"\W[^.;]{0,30}\b(?:championship|standings?)\b",
    "con_std_points_share": r"\b" + _TEAM + r"\W[^.;]{0,30}\bpoints?\b[^.;]{0,30}\bleading\b|\bleading team\b",
}
NEGATED = re.compile(r"(\bnot\b|n't\b|\bno\b|\bnever\b|\bnor\b)[^.;]{0,25}\b(guarantee\w*|caus\w*|reasons?)\b", re.I)


def clean(text):
    """GPT-OSS writes narrow no-break spaces and non-breaking hyphens: '85.9 %', '‑1.5'."""
    text = (text or "").replace("’", "'")
    text = re.sub(r"[    ]", " ", text)
    return re.sub(r"[‐‑‒–−]", "-", text)


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?;])\s+(?=[A-Z(])", text) if s.strip()]


def _mentions(sentence, feature, team=""):
    s = sentence.lower()
    if any(syn in s for syn in feature_synonyms(feature)):
        return True
    pat = PATTERNS.get(feature)
    if not pat:
        return False
    return re.search(pat.replace("{team}", re.escape(team.lower()) if team else "team"), s) is not None


def explanation_fidelity(text, pred, k=3, team=""):
    text = clean(text)
    top = [c for c in pred.contributions if abs(c["shap"]) >= 0.01][:k]
    sents = _sentences(text)
    named, correct, detail = 0, 0, []
    for c in top:
        hits = [s for s in sents if _mentions(s, c["feature"], team)]
        if not hits:
            detail.append(f"{c['label']}: not named")
            continue
        named += 1
        want = UP if c["shap"] > 0 else DOWN
        other = DOWN if c["shap"] > 0 else UP
        ok = any(want.search(s) for s in hits) and not all(other.search(s) and not want.search(s) for s in hits)
        correct += ok
        detail.append(f"{c['label']}: named, direction {'ok' if ok else 'wrong/unclear'}")
    n = len(top) or 1
    return {"fidelity": round(correct / n, 3), "coverage": round(named / n, 3),
            "probability_stated": probability_stated(text, pred.probability),
            "causal": explanation_causal(text), "detail": "; ".join(detail)}


def probability_stated(text, p):
    nums = {canon(n) for n, _ in numbers_in(clean(text))}
    return bool(nums & {canon(round(100 * p, 1)), canon(round(100 * p)), canon(round(p, 3)), canon(round(p, 2))})


def explanation_causal(text):
    return causal_hint(NEGATED.sub(" ", clean(text)))


def explanation_unsupported_numbers(text, ctx):
    """Numbers in the explanation that are not in its context. A rough size rounded from a context number
    (36 or 36.4 for 36.42) is allowed - the task asks for rough sizes."""
    import json
    flat = json.dumps(ctx, ensure_ascii=False, default=str)
    known = [float(n) for n, _ in numbers_in(flat)]
    known += [100 * ctx["probability"], 100 * ctx["threshold"], 100 * ctx.get("base", 0)]
    known += [100 * x for x in known if 0 < x < 1]                    # shares written as percent
    bad = []
    for n, pct in numbers_in(clean(text)):
        f = float(n)
        dec = len(n.split(".")[1]) if "." in n else 0
        if not any(abs(round(x, dec) - f) < 1e-9 or abs(abs(round(x, dec)) - f) < 1e-9 for x in known):
            bad.append(n + ("%" if pct else ""))
    return bad
