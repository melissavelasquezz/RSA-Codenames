"""Clue legality and the clue type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Clue:
    word: str
    number: int

    def __str__(self) -> str:
        return f"{self.word}, {self.number}"


def shares_root(a: str, b: str) -> bool:
    """Heuristic "same root" test: a long shared prefix, relative to the shorter word.

    The official rules forbid clues that are a form of a board word ("parachutic" for
    PARACHUTE, "nursing" for NURSE). Without a full morphological analyzer we call two
    words related when their common prefix has at least 4 letters and covers all but at
    most 2 letters of the shorter word. This is deliberately conservative: it also rules
    out some unrelated pairs (COURT / "courage"), which only removes options, while an
    illegal clue would invalidate a game.
    """
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n >= 4 and n >= min(len(a), len(b)) - 2


def is_legal_clue(clue_word: str, board_words: Iterable[str]) -> bool:
    """A clue must be a single word that is not, does not contain or sit inside, and does not
    share a root with (see `shares_root`) a board word.

    Only unrevealed words strictly matter in the real game, but we check against the
    whole board to keep the rule simple and conservative.
    """
    clue_word = clue_word.lower()
    if not clue_word.isalpha():
        return False
    for w in board_words:
        w = w.lower()
        if clue_word == w or clue_word in w or w in clue_word or shares_root(clue_word, w):
            return False
    return True
