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
}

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


def _option_from_dict(d: dict, span_id: Optional[str]) -> Optional[Option]:
    name = next((str(d[k]) for k in NAME_KEYS if k in d and isinstance(d[k], (str, int))), None)
    if not name:
        return None
    attrs: dict[str, float] = {}
    for k, v in d.items():
        c = canonical_attr(k)
        if c:
            n = to_number(v)
            if n is not None:
                attrs[c] = n
    return Option(name=name, attrs=attrs, source_span=span_id)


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


_CONSTRAINT_RULES = [
    (re.compile(r"\b(cheapest|lowest[- ]price[d]?|least expensive|most affordable|on a (tight )?budget)\b", re.I), "price", "min"),
    (re.compile(r"\b(highest[- ]rated|best[- ]rated|top[- ]rated|best reviews?)\b", re.I), "rating", "max"),
    (re.compile(r"\b(fastest|lowest latency)\b", re.I), "latency", "min"),
]
_BUDGET = re.compile(r"\b(?:under|below|less than|at most|no more than|max(?:imum)?|budget of)\s*\$?\s*(\d+(?:\.\d+)?)", re.I)
_MIN_STORAGE = re.compile(r"\bat least\s*(\d+(?:\.\d+)?)\s*(?:gb|gigabytes?)\b", re.I)


def constraints_from_text(text: str) -> list[Constraint]:
    out: list[Constraint] = []
    for rx, attr, kind in _CONSTRAINT_RULES:
        if rx.search(text):
            out.append(Constraint(attr, kind))
    for m in _BUDGET.finditer(text):
        out.append(Constraint("price", "le", float(m.group(1))))
    for m in _MIN_STORAGE.finditer(text):
        out.append(Constraint("storage", "ge", float(m.group(1))))
    return out


_RECO = re.compile(r"\b(recommend|go with|i'?d pick|i would pick|best choice|best option|my pick|choose|suggest)\b", re.I)


def pick_from_text(text: str, options: list[Option]) -> Optional[str]:
    low = text.lower()
    hits = []
    for o in options:
        i = low.find(o.name.lower())
        if i >= 0:
            hits.append((i, o.name))
    if not hits:
        return None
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
