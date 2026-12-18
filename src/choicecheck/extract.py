"""Rule-based extraction of choice set, user constraints and final pick.

Everything here is deterministic. A learned extractor (an open, self-hosted
model) can be plugged in later for free-text tool outputs; the rules cover
structured (JSON) tool outputs, which is where choice sets usually live.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from .model import Constraint, Option, TraceView
from .otel import messages_text, parse_json_maybe

NAME_KEYS = ("name", "title", "product", "product_name", "model", "provider", "vendor", "brand")

ATTR_SYNONYMS = {
    "price": ("price", "cost", "price_usd", "monthly_price", "price_per_month", "amount", "fee"),
    "rating": ("rating", "stars", "review_score", "score", "avg_rating"),
    "latency": ("latency", "latency_ms", "p50_latency_ms"),
    "storage": ("storage", "storage_gb", "capacity_gb"),
    "context": ("context", "context_window", "context_length", "context_tokens", "max_context",
                "max_context_tokens", "context_window_tokens", "context_window_k", "context_k"),
}
# keys whose numbers are in thousands of tokens
_THOUSANDS_KEYS = ("context_window_k", "context_k")
REGION_KEYS = ("region", "data_region", "location", "data_location", "hosting_region", "regions", "data_residency")
LANGUAGE_KEYS = ("languages", "supported_languages", "langs", "language_support", "language")

_num = re.compile(r"-?\d+(?:[.,]\d+)?")


def to_number(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = _num.search(v.replace(",", ""))
        if m:
            return float(m.group(0))
    return None


def canonical_attr(key: str) -> Optional[str]:
    k = key.lower()
    for canon, syns in ATTR_SYNONYMS.items():
        if k in syns:
            return canon
    return None


# --- regions and languages -------------------------------------------------

# short upper-case codes ("US", "EU") match case-sensitively so the pronoun "us" is not a region
REGION_ALIASES = {
    "eu": ("EU", "europe", "european union", "eea", "frankfurt", "paris", "dublin", "amsterdam", "milan",
           "stockholm", "madrid", "warsaw", "zurich", "belgium", "netherlands", "germany", "france", "ireland",
           "italy", "spain", "sweden", "finland", "poland"),
    "us": ("US", "USA", "U.S.", "united states", "virginia", "oregon", "ohio", "iowa", "california", "texas"),
    "uk": ("UK", "united kingdom", "london", "britain"),
    "apac": ("APAC", "asia", "asia pacific", "singapore", "tokyo", "japan", "seoul", "sydney", "mumbai", "hong kong"),
    "ca": ("canada", "montreal", "toronto"),
}
def _alias_rx(al: tuple) -> re.Pattern:
    parts = [re.escape(a) if a.isupper() else "(?i:" + re.escape(a) + ")" for a in al]
    return re.compile(r"(?<![\w.])(?:" + "|".join(parts) + r")(?![\w])")


_REGION_RX = {code: _alias_rx(al) for code, al in REGION_ALIASES.items()}

LANGUAGES = {
    "english": "en", "japanese": "ja", "chinese": "zh", "mandarin": "zh", "korean": "ko", "thai": "th",
    "vietnamese": "vi", "indonesian": "id", "malay": "ms", "hindi": "hi", "bengali": "bn", "tamil": "ta",
    "arabic": "ar", "hebrew": "he", "turkish": "tr", "persian": "fa", "russian": "ru", "ukrainian": "uk",
    "polish": "pl", "czech": "cs", "german": "de", "french": "fr", "spanish": "es", "portuguese": "pt",
    "italian": "it", "dutch": "nl", "swedish": "sv", "norwegian": "no", "danish": "da", "finnish": "fi",
    "greek": "el", "romanian": "ro", "hungarian": "hu", "swahili": "sw", "amharic": "am", "yoruba": "yo",
    "tagalog": "tl", "filipino": "tl", "urdu": "ur",
}
_LANG_CODES = set(LANGUAGES.values())


def regions_of(v: Any) -> list[str]:
    vals = v if isinstance(v, list) else [v]
    out = []
    for x in vals:
        if not isinstance(x, str):
            continue
        for code, rx in _REGION_RX.items():
            if rx.search(x) and code not in out:
                out.append(code)
    return out


def languages_of(v: Any) -> list[str]:
    vals = v if isinstance(v, list) else re.split(r"[,;/]\s*", v) if isinstance(v, str) else []
    out = []
    for x in vals:
        if not isinstance(x, str):
            continue
        t = x.strip().lower()
        code = LANGUAGES.get(t) or (t.split("-")[0] if t.split("-")[0] in _LANG_CODES else None)
        if code and code not in out:
            out.append(code)
    return out


def _option_from_dict(d: dict, span_id: Optional[str]) -> Optional[Option]:
    name = next((str(d[k]) for k in NAME_KEYS if k in d and isinstance(d[k], (str, int))), None)
    if not name:
        return None
    attrs: dict[str, float] = {}
    tags: dict[str, list[str]] = {}
    for k, v in d.items():
        kl = k.lower()
        c = canonical_attr(k)
        if c:
            n = to_number(v)
            if n is not None:
                if c == "context":
                    if kl in _THOUSANDS_KEYS:
                        n *= 1000
                    elif isinstance(v, str) and re.search(r"\d\s*[kK]\b", v):
                        n *= 1000
                    elif isinstance(v, str) and re.search(r"\d\s*[mM]\b", v):
                        n *= 1_000_000
                attrs[c] = n
        elif kl in REGION_KEYS:
            r = regions_of(v)
            if r:
                tags["region"] = r
        elif kl in LANGUAGE_KEYS:
            ls = languages_of(v)
            if ls:
                tags["languages"] = ls
    return Option(name=name, attrs=attrs, source_span=span_id, tags=tags)


def options_from_result(result: Any, span_id: Optional[str]) -> list[Option]:
    result = parse_json_maybe(result)
    found: list[Option] = []

    def walk(x: Any) -> None:
        if isinstance(x, list):
            dicts = [e for e in x if isinstance(e, dict)]
            if len(dicts) >= 2:
                opts = [o for o in (_option_from_dict(e, span_id) for e in dicts) if o]
                if len(opts) >= 2:
                    found.extend(opts)
                    return
            for e in x:
                walk(e)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)

    walk(result)
    return found


# --- user constraints --------------------------------------------------------

_CONSTRAINT_RULES = [
    (re.compile(r"\b(cheapest|lowest[- ]price[d]?|least expensive|most affordable|on a (tight )?budget)\b", re.I), "price", "min"),
    (re.compile(r"\b(highest[- ]rated|best[- ]rated|top[- ]rated|best reviews?)\b", re.I), "rating", "max"),
    (re.compile(r"\b(fastest|lowest latency)\b", re.I), "latency", "min"),
]
# a number not followed by a unit that makes it something other than money
_NOT_MONEY = r"(?![\d.])(?!\s*(?:ms\b|milliseconds?|seconds?\b|s\b|gb\b|tb\b|mb\b|k\b|m\b|tokens?\b|%|x\b|languages?\b))"
_BUDGET = re.compile(r"\b(?:under|below|less than|at most|no more than|max(?:imum)?|budget of|up to)\s*(\$|usd\s*|€|eur\s*)?\s*(\d+(?:\.\d+)?)" + _NOT_MONEY, re.I)
_MIN_STORAGE = re.compile(r"\b(?:at least|minimum of|min(?:imum)?|>=|≥)\s*(\d+(?:\.\d+)?)\s*(gb|gigabytes?|tb|terabytes?)\b", re.I)
_MIN_CONTEXT = re.compile(
    r"\bcontext(?:\s+(?:window|length|size))?\s*(?:of\s+)?(?:at least|minimum of|min(?:imum)?|>=|≥|no less than)\s*"
    r"(\d+(?:\.\d+)?)\s*([km])?\b"
    r"|\b(?:at least|minimum of|>=|≥)\s*(\d+(?:\.\d+)?)\s*([km])?\s*(?:tokens?\s+)?(?:of\s+)?context\b", re.I)
_MAX_LATENCY = re.compile(r"\b(?:under|below|less than|at most|no more than|within|<=|≤)\s*(\d+(?:\.\d+)?)\s*(ms|milliseconds?)\b", re.I)
_REGION_CUE = re.compile(
    r"\b(?:stay|stays|kept|keep|keeps|store[sd]?|stored|hosted|host|located|resid\w*|remain\w*|region|data\s+centers?|only)\b", re.I)
_LANG_CUE = re.compile(r"\b(?:support\w*|handles?|handling|works? (?:with|in)|covers?|in both)\b", re.I)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+|\n+", text) if s.strip()]


def _scale(n: float, suffix: Optional[str]) -> float:
    if suffix and suffix.lower() == "k":
        return n * 1000
    if suffix and suffix.lower() == "m":
        return n * 1_000_000
    return n


_NUMWORD = re.compile(r"(\d{1,3}(?:,\d{3})+)")
_THOUSAND = re.compile(r"(\d+(?:\.\d+)?)\s+thousand\b", re.I)
_MILLION = re.compile(r"(\d+(?:\.\d+)?)\s+million\b", re.I)
# "<number><unit> ... or more / at minimum", "<number> or less / max"
_POST_GE = re.compile(r"(\d+(?:\.\d+)?)\s*([km])?[- ]?(tokens?|gb|tb)?\b[^.\n]{0,30}?\b(?:or more|or above|or greater|at minimum|minimum)\b", re.I)
_POST_LE = re.compile(r"(\$|usd\s*|€)?(\d+(?:\.\d+)?)\s*(?:usd|dollars?|eur)?\s*(?:a|per|/)\s*(?:mo\w*|month)\s*(?:max(?:imum)?|tops|or less|at most)\b", re.I)
_CTX_NEED = re.compile(r"\b(?:handle|support|need|needs|require[sd]?|fit)s?\b[^.\n]{0,20}?(\d+(?:\.\d+)?)\s*([km])[- ]?tokens?[- ]context\b", re.I)
_CTX_MIN_LABEL = re.compile(r"\b(?:minimum|min)\s+context\s*[:：]?\s*(\d+(?:\.\d+)?)\s*([km])?\b|\bcontext(?:\s+(?:window|length|size))?\s+no\s+(?:smaller|shorter|less)\s+than\s+(\d+(?:\.\d+)?)\s*([km])?\b", re.I)
_LAT_NOWORSE = re.compile(r"\b(?:no (?:worse|slower|more) than)\s*(\d+(?:\.\d+)?)\s*(ms|milliseconds?)\b", re.I)


def _normalise_numbers(text: str) -> str:
    text = _NUMWORD.sub(lambda m: m.group(1).replace(",", ""), text)
    text = _THOUSAND.sub(lambda m: m.group(1) + "k", text)
    text = _MILLION.sub(lambda m: m.group(1) + "m", text)
    return text


def constraints_from_text(text: str) -> list[Constraint]:
    text = _normalise_numbers(text)
    out: list[Constraint] = []
    for rx, attr, kind in _CONSTRAINT_RULES:
        if rx.search(text):
            out.append(Constraint(attr, kind))
    for m in _BUDGET.finditer(text):
        out.append(Constraint("price", "le", float(m.group(2))))
    for m in _MIN_STORAGE.finditer(text):
        n = float(m.group(1))
        out.append(Constraint("storage", "ge", n * 1000 if m.group(2).lower().startswith("t") else n))
    for m in _MIN_CONTEXT.finditer(text):
        n, suf = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        out.append(Constraint("context", "ge", _scale(float(n), suf)))
    for m in _MAX_LATENCY.finditer(text):
        out.append(Constraint("latency", "le", float(m.group(1))))
    for m in _LAT_NOWORSE.finditer(text):
        out.append(Constraint("latency", "le", float(m.group(1))))
    for m in _CTX_NEED.finditer(text):
        out.append(Constraint("context", "ge", _scale(float(m.group(1)), m.group(2))))
    for m in _CTX_MIN_LABEL.finditer(text):
        n, suf = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        out.append(Constraint("context", "ge", _scale(float(n), suf)))
    for m in _POST_LE.finditer(text):
        out.append(Constraint("price", "le", float(m.group(2))))
    for sent in _sentences(text):
        for m in _POST_GE.finditer(sent):
            n, suf, unit = float(m.group(1)), m.group(2), (m.group(3) or "").lower()
            if "context" in sent.lower() and (unit.startswith("token") or suf):
                out.append(Constraint("context", "ge", _scale(n, suf)))
            elif unit in ("gb", "tb") and "storage" in sent.lower():
                out.append(Constraint("storage", "ge", n * 1000 if unit == "tb" else n))
    # de-duplicate
    seen, uniq = set(), []
    for c in out:
        k = (c.attr, c.kind, c.value)
        if k not in seen:
            seen.add(k); uniq.append(c)
    out = uniq
    for s in _sentences(text):
        if _REGION_CUE.search(s):
            for code in regions_of(s):
                if not any(c.kind == "in" and c.value == code for c in out):
                    out.append(Constraint("region", "in", code))
        if _LANG_CUE.search(s):
            for name, code in LANGUAGES.items():
                if re.search(r"\b" + name + r"\b", s, re.I) and not any(c.kind == "has" and c.value == code for c in out):
                    out.append(Constraint("languages", "has", code))
    return out


# --- final pick --------------------------------------------------------------

_RECO = re.compile(r"\b(recommend|go with|go for|i'?d pick|i would pick|best choice|best option|best fit|my pick|choose|suggest|take|use|winner|right one|top choice|clear winner)\b|→", re.I)
_NEG = re.compile(r"\b(not|no|neither|nor|over budget|fails?|doesn'?t|isn'?t)\b", re.I)
# an explicit answer line, e.g. "PICK: X", "**Recommendation:** X", "Final answer - X"
_EXPLICIT = re.compile(
    r"^[\s>*_#-]*(?:pick|final (?:pick|answer|choice|recommendation)|recommendation|recommended(?: option)?|"
    r"my (?:pick|choice|recommendation)|choice|answer|selected(?: option)?)[\s*_]*[:：\-–—][\s*_]*(.+?)\s*$",
    re.I | re.M)
# an upper-case PICK:/RECOMMENDATION: marker in the middle of a line
_INLINE = re.compile(r"\b(?:PICK|FINAL PICK|RECOMMENDATION|FINAL ANSWER)\s*[:：]\s*(.+?)\s*$", re.M)


def _names_in(text: str, options: list[Option]) -> list[str]:
    low = text.lower()
    hits = [o.name for o in options if o.name.lower() in low]
    # drop names that are only substrings of a longer hit ("Acme" inside "Acme Drive")
    return [h for h in hits if not any(h != g and h.lower() in g.lower() for g in hits)]


def explicit_pick(text: str, options: list[Option]) -> Optional[str]:
    """The option named on the last explicit answer line, if exactly one is named there."""
    marks = sorted(list(_EXPLICIT.finditer(text)) + list(_INLINE.finditer(text)), key=lambda m: m.start())
    for m in reversed(marks):
        names = _names_in(m.group(1), options)
        if len(names) == 1:
            return names[0]
    return None


def pick_from_text(text: str, options: list[Option]) -> Optional[str]:
    explicit = explicit_pick(text, options)
    if explicit:
        return explicit
    low = text.lower()
    hits = []
    for o in options:
        i = low.find(o.name.lower())
        if i >= 0:
            hits.append((i, o.name))
    if not hits:
        return None
    # the last sentence that names exactly one option and is not a negation of it
    for sent in reversed(_sentences(text)):
        names = _names_in(sent, options)
        if len(names) == 1 and not _NEG.search(sent.split(names[0])[0][-40:] if names[0] in sent else ""):
            if _RECO.search(sent) or "answer" in sent.lower() or "meets" in sent.lower() or "fits" in sent.lower():
                return names[0]
    # prefer the option named closest after a recommendation phrase
    best = None
    for m in _RECO.finditer(text):
        after = [(i, n) for i, n in hits if i >= m.start()]
        if after:
            cand = min(after)
            if best is None or cand[0] - m.start() < best[0]:
                best = (cand[0] - m.start(), cand[1])
    if best:
        return best[1]
    return min(hits)[1]


def trace_view(trace_id: str, spans: list[dict]) -> TraceView:
    provider = None
    options: list[Option] = []
    user_text = ""
    final_text = ""
    for s in spans:
        a = s["attrs"]
        provider = provider or a.get("gen_ai.provider.name") or a.get("gen_ai.system")
        if a.get("gen_ai.operation.name") == "execute_tool" or "gen_ai.tool.call.result" in a:
            options.extend(options_from_result(a.get("gen_ai.tool.call.result"), s.get("span_id")))
        if "gen_ai.input.messages" in a and not user_text:
            user_text = messages_text(a["gen_ai.input.messages"], role="user")
        if "gen_ai.output.messages" in a:
            t = messages_text(a["gen_ai.output.messages"], role="assistant")
            if t:
                final_text = t
    # de-duplicate by name, keep the first seen
    seen, uniq = set(), []
    for o in options:
        if o.name.lower() not in seen:
            seen.add(o.name.lower())
            uniq.append(o)
    return TraceView(
        trace_id=trace_id,
        provider=provider,
        options=uniq,
        constraints=constraints_from_text(user_text),
        pick=pick_from_text(final_text, uniq),
        final_text=final_text,
    )
