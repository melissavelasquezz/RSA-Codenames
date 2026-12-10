"""Turn a study log into per-condition results (proposal 3.3).

Each (participant, block) is rebuilt by replaying its events, so the task metrics are the
same `eval.metrics.summarize` numbers used for the automated runs. Time per guess and the
"did this clue make sense?" rating are added on top.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from ..eval.metrics import summarize
from ..game import Board, GameResult
from .session import HumanGame


@dataclass
class BlockRecord:
    participant: str
    block: int
    condition: str
    pilot: bool
    result: GameResult
    finished: bool
    max_clues: int
    rts: list[float] = field(default_factory=list)
    ratings: list[int] = field(default_factory=list)


def blocks_from_events(events: Iterable[dict]) -> list[BlockRecord]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for e in events:
        if "block" in e:
            grouped[(e["participant"], e["block"])].append(e)

    records = []
    for (participant, block), evs in sorted(grouped.items()):
        start = next((e for e in evs if e["event"] == "game_start"), None)
        if start is None:
            continue
        game = HumanGame.replay(Board.from_dict(start["board"]), start["max_clues"], evs)
        records.append(BlockRecord(
            participant=participant, block=block, condition=start["condition"],
            pilot=start.get("pilot", False), result=game.result(),
            finished=any(e["event"] == "game_end" for e in evs),
            max_clues=start["max_clues"],
            rts=[e["rt"] for e in evs if e["event"] == "guess"],
            ratings=[e["score"] for e in evs if e["event"] == "rating"],
        ))
    return records


def summarize_by_condition(records: Iterable[BlockRecord], include_pilot: bool = False,
                           finished_only: bool = True) -> dict[str, dict[str, float]]:
    by_condition: dict[str, list[BlockRecord]] = defaultdict(list)
    for r in records:
        if (include_pilot or not r.pilot) and (r.finished or not finished_only):
            by_condition[r.condition].append(r)

    out = {}
    for condition, recs in sorted(by_condition.items()):
        rts = [rt for r in recs for rt in r.rts]
        ratings = [s for r in recs for s in r.ratings]
        out[condition] = {
            **summarize(r.result for r in recs),
            "n_participants": len({r.participant for r in recs}),
            "mean_rt": float(np.mean(rts)) if rts else float("nan"),
            "median_rt": float(np.median(rts)) if rts else float("nan"),
            "mean_rating": float(np.mean(ratings)) if ratings else float("nan"),
        }
    return out
