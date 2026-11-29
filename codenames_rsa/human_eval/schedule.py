"""Counterbalanced study schedules (proposal 3.3).

Every participant plays the same set of seeded boards. Conditions are interleaved within a
participant (A B A B ...) and the board -> condition assignment rotates across participants,
so across the study each board is seen under every condition. Participants never see the
condition name; it only appears in the schedule file and the log.

The schedule is a JSON file so the exact assignment is fixed before the study starts and
can be inspected or shared with the analysis.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

HUMAN = "human"  # human spymaster (human-human calibration rounds)


@dataclass(frozen=True)
class Block:
    seed: int
    condition: str


@dataclass
class Participant:
    id: str
    blocks: list[Block]
    pilot: bool = False


@dataclass
class Schedule:
    study_id: str
    wordlist: str
    max_clues: int
    participants: dict[str, Participant] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Schedule":
        data = json.loads(Path(path).read_text())
        participants = {
            pid: Participant(id=p["id"], pilot=p.get("pilot", False),
                             blocks=[Block(**b) for b in p["blocks"]])
            for pid, p in data["participants"].items()
        }
        return cls(study_id=data["study_id"], wordlist=data["wordlist"],
                   max_clues=data["max_clues"], participants=participants)


def assign_blocks(index: int, seeds: Sequence[int], conditions: Sequence[str],
                  shuffle_seed: int = 0) -> list[Block]:
    """Blocks for the participant at position `index`.

    Board j gets condition (j + index) mod k, so consecutive participants see each board
    under different conditions. Boards are then shuffled within each condition and
    interleaved round-robin, starting from condition `index mod k`.
    """
    k = len(conditions)
    if len(seeds) % k:
        raise ValueError("Number of boards must be a multiple of the number of conditions")
    rng = random.Random(shuffle_seed * 100_003 + index)
    by_condition: list[list[int]] = [[] for _ in conditions]
    for j, seed in enumerate(seeds):
        by_condition[(j + index) % k].append(seed)
    for group in by_condition:
        rng.shuffle(group)
    order = [(index + r) % k for r in range(k)]
    return [Block(seed=by_condition[c][i], condition=conditions[c])
            for i in range(len(seeds) // k) for c in order]


def make_schedule(
    study_id: str,
    conditions: Sequence[str],
    n_participants: int,
    n_boards: int,
    wordlist: str,
    n_pilot: int = 0,
    seed_offset: int = 1000,
    max_clues: int = 12,
    shuffle_seed: int = 0,
) -> Schedule:
    """Pilot participants (PILOT01, ...) and main participants (P01, ...) share the boards.

    Each group is counterbalanced on its own, so the main study stays balanced no matter
    how many pilot participants there are.
    """
    seeds = list(range(seed_offset, seed_offset + n_boards))
    schedule = Schedule(study_id=study_id, wordlist=wordlist, max_clues=max_clues)
    ids = [(f"PILOT{i + 1:02d}", True, i) for i in range(n_pilot)]
    ids += [(f"P{i + 1:02d}", False, i) for i in range(n_participants)]
    for pid, pilot, index in ids:
        schedule.participants[pid] = Participant(
            id=pid, pilot=pilot, blocks=assign_blocks(index, seeds, conditions, shuffle_seed))
    return schedule
