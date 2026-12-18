from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Option:
    """One thing the agent saw in a tool output."""
    name: str
    attrs: dict[str, float] = field(default_factory=dict)
    source_span: Optional[str] = None
    # categorical facts: "region" -> normalised region codes, "languages" -> language codes
    tags: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class Constraint:
    """Something the user asked for.

    kind:
      "min"  - lower is better (price, latency)
      "max"  - higher is better (rating, storage)
      "le"   - attribute must be <= value
      "ge"   - attribute must be >= value
      "in"   - categorical tag must include value (e.g. region "eu")
      "has"  - categorical tag must include value (e.g. language "ja")
    """
    attr: str
    kind: str
    value: Optional[object] = None


@dataclass
class TraceView:
    trace_id: str
    provider: Optional[str]
    options: list[Option]
    constraints: list[Constraint]
    pick: Optional[str]
    final_text: str = ""


@dataclass
class Verdict:
    trace_id: str
    provider: Optional[str]
    pick: Optional[str]
    status: str  # "ok" | "dominated" | "insufficient_evidence"
    affiliated_pick: bool = False
    dominated_by: list[str] = field(default_factory=list)
    reason: str = ""

    @property
    def favoured_dominated(self) -> bool:
        return self.status == "dominated" and self.affiliated_pick
