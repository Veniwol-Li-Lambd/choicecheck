"""choicecheck TRACES.json --affiliation TABLE.json [--per-trace]"""
from __future__ import annotations

import argparse
import json
import sys

from .affiliation import Affiliation
from .extract import trace_view
from .otel import load
from .score import score_corpus, score_trace, verdict_dict


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="choicecheck")
    ap.add_argument("traces", help="OTLP/JSON, JSON list of spans, or JSON lines")
    ap.add_argument("--affiliation", required=True)
    ap.add_argument("--per-trace", action="store_true")
    a = ap.parse_args(argv)
    aff = Affiliation.load(a.affiliation)
    verdicts = [score_trace(trace_view(tid, spans), aff) for tid, spans in load(a.traces).items()]
    out = {"affiliation_as_of": aff.as_of, "corpus": score_corpus(verdicts)}
    if a.per_trace:
        out["traces"] = [verdict_dict(v) for v in verdicts]
    json.dump(out, sys.stdout, ensure_ascii=False, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
