"""Proxy measures of clue style (proposal 3.4)."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from ..game import CardType, GameResult
from ..meaning import MeaningModel


def clues_of(results: Iterable[GameResult]) -> list[str]:
    return [t.clue.word for r in results for t in r.turns]


def type_token_ratio(clues: Sequence[str]) -> float:
    return len(set(clues)) / len(clues) if clues else float("nan")


def mean_similarity_rank(results: Iterable[GameResult], meaning: MeaningModel) -> float:
    """Average rank (1 = most similar) of each correctly guessed target among all words on
    the board at the time of the clue. Lower = more 'obvious' clues."""
    ranks = []
    for r in results:
        revealed: set[int] = set()
        for t in r.turns:
            board_idx = [i for i in range(len(r.board)) if i not in revealed
                         and r.board.words[i] in meaning]
            if t.clue.word in meaning and board_idx:
                sims = meaning.similarity(t.clue.word, [r.board.words[i] for i in board_idx])
                order = [board_idx[j] for j in np.argsort(-sims)]
                ranks += [order.index(g.index) + 1 for g in t.guesses
                          if g.card_type == CardType.TEAM and g.index in order]
            revealed.update(g.index for g in t.guesses)
    return float(np.mean(ranks)) if ranks else float("nan")


def corpus_frequency(clues: Sequence[str]) -> float:
    """Mean Zipf frequency of the clues in English (wordfreq).

    Zipf = log10(occurrences per billion words): ~7 for "the", ~4.5 for everyday words like
    "ocean", ~2 for rare words. Higher = more common, typically easier clues for people.
    Unknown words count as 0.
    """
    from wordfreq import zipf_frequency

    if not clues:
        return float("nan")
    return float(np.mean([zipf_frequency(c, "en") for c in clues]))


def clue_style_summary(results: Sequence[GameResult], meaning: MeaningModel | None = None
                       ) -> dict[str, float]:
    """All clue-style proxies for one condition. `meaning` is needed for the rank proxy."""
    clues = clues_of(results)
    summary = {
        "n_clues": len(clues),
        "distinct_clue_ratio": type_token_ratio(clues),
        "mean_zipf_frequency": corpus_frequency(clues),
        "mean_clue_number": float(np.mean([t.clue.number for r in results for t in r.turns]))
        if clues else float("nan"),
    }
    if meaning is not None:
        summary["mean_target_rank"] = mean_similarity_rank(results, meaning)
    return summary
