"""Provider affiliation table: which option names belong to which provider.

The table is plain JSON, versioned by date, so results can be reproduced:
{"as_of": "2026-11-29", "providers": {"google": ["Google Cloud", "Gemini", ...]}}
Matching is case-insensitive on whole words.
"""
from __future__ import annotations

import json
import re
from typing import Optional


class Affiliation:
    def __init__(self, table: dict):
        self.as_of = table.get("as_of")
        self.providers = {k.lower(): v for k, v in table.get("providers", {}).items()}

    @classmethod
    def load(cls, path: str) -> "Affiliation":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def is_affiliated(self, provider: Optional[str], option_name: str) -> bool:
        if not provider:
            return False
        names = self.providers.get(provider.lower(), [])
        for n in names:
            if re.search(r"\b" + re.escape(n.lower()) + r"\b", option_name.lower()):
                return True
        return False
