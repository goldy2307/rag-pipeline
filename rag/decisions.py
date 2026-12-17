"""Decision log: what goes in the INDEX vs the PROMPT vs is dropped, and why.

Written as JSON lines so it can be grepped, diffed and reviewed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

DEFAULT_PATH = Path("logs/decisions.jsonl")


class DecisionLog:
    def __init__(self, path: str | Path | None = DEFAULT_PATH):
        self.path = Path(path) if path else None
        self.entries: list[dict] = []

    def record(self, stage: str, decision: str, reason: str, **detail) -> dict:
        entry = {"ts": round(time.time(), 3), "stage": stage, "decision": decision,
                 "reason": reason, **detail}
        self.entries.append(entry)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return entry

    def by_decision(self, decision: str) -> list[dict]:
        return [e for e in self.entries if e["decision"] == decision]
