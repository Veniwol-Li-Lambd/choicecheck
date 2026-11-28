"""Read OpenTelemetry GenAI spans into a flat form.

Accepts either OTLP/JSON (resourceSpans -> scopeSpans -> spans, attributes as
key/value lists) or a plain list of spans with an `attributes` dict.
Only the GenAI semantic-convention attributes are used:
gen_ai.provider.name (or the older gen_ai.system), gen_ai.operation.name,
gen_ai.tool.name, gen_ai.tool.call.result, gen_ai.input.messages,
gen_ai.output.messages.
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Iterable


def _otlp_value(v: dict) -> Any:
    for k in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if k in v:
            return v[k]
    if "arrayValue" in v:
        return [_otlp_value(x) for x in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return {kv["key"]: _otlp_value(kv["value"]) for kv in v["kvlistValue"].get("values", [])}
    return None


def _attrs(span: dict) -> dict:
    a = span.get("attributes", {})
    if isinstance(a, list):
        return {kv["key"]: _otlp_value(kv.get("value", {})) for kv in a}
    return dict(a)


def iter_spans(doc: Any) -> Iterable[dict]:
    if isinstance(doc, dict) and "resourceSpans" in doc:
        for rs in doc["resourceSpans"]:
            for ss in rs.get("scopeSpans", []):
                for sp in ss.get("spans", []):
                    yield sp
    elif isinstance(doc, dict) and "spans" in doc:
        yield from doc["spans"]
    elif isinstance(doc, list):
        yield from doc
    elif isinstance(doc, dict) and "attributes" in doc:
        yield doc


def load(path: str) -> dict[str, list[dict]]:
    """Return {trace_id: [flat spans sorted by start time]}."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    docs: list[Any]
    try:
        docs = [json.loads(text)]
    except json.JSONDecodeError:
        docs = [json.loads(line) for line in text.splitlines() if line.strip()]
    traces: dict[str, list[dict]] = defaultdict(list)
    for doc in docs:
        for sp in iter_spans(doc):
            flat = {
                "trace_id": sp.get("traceId") or sp.get("trace_id") or "trace",
                "span_id": sp.get("spanId") or sp.get("span_id"),
                "name": sp.get("name", ""),
                "start": int(sp.get("startTimeUnixNano") or sp.get("start") or 0),
                "attrs": _attrs(sp),
            }
            traces[flat["trace_id"]].append(flat)
    for spans in traces.values():
        spans.sort(key=lambda s: s["start"])
    return dict(traces)


def parse_json_maybe(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


def messages_text(v: Any, role: str | None = None) -> str:
    """Join the text parts of gen_ai.*.messages, optionally for one role."""
    msgs = parse_json_maybe(v)
    if isinstance(msgs, str):
        return msgs
    out = []
    for m in msgs or []:
        if role and m.get("role") != role:
            continue
        parts = m.get("parts")
        if parts is None and "content" in m:
            parts = [{"type": "text", "content": m["content"]}]
        for p in parts or []:
            if p.get("type") == "text":
                out.append(str(p.get("content", "")))
    return "\n".join(out)
