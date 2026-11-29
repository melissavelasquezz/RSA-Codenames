"""Append-only JSONL event log for the human study.

Every line has one event + its context (study, participant, block, seed, condition,
pilot flag) and a wall-clock timestamp, so the log alone can rebuild every game.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable


class StudyLogger:
    def __init__(self, path: str | Path, clock: Callable[[], float] = time.time, **context: Any):
        self.path = Path(path)
        self.clock = clock
        self.context = context

    def bind(self, **context: Any) -> "StudyLogger":
        """A logger writing to the same file with extra context fields."""
        return StudyLogger(self.path, self.clock, **{**self.context, **context})

    def __call__(self, event: str, **fields: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"t": self.clock(), "event": event, **self.context, **fields}
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")


def load_events(path: str | Path, participant: str | None = None) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    events = []
    for line in path.read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            if participant is None or e.get("participant") == participant:
                events.append(e)
    return events
