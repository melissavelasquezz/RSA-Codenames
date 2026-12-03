"""Tune the RSA rationality parameters per meaning model (alpha for L0, beta for S1).

Similarity scales differ between meaning models, so one alpha/beta does not fit all of
them; comparing GloVe and SWOW at the same alpha would partly compare their scales. Each
meaning model gets its own values, chosen on *development* boards whose seeds are disjoint
from the evaluation boards.

Two coordinate steps keep the search cheap:
  1. alpha: the RSA speaker with the literal (L0) guesser. The speaker gives its argmax
     clue, so beta does not matter here; alpha sets how the speaker models the guesser.
  2. beta: the RSA speaker with the pragmatic (L1) guesser, at the chosen alpha. beta sets
     how sharply L1 assumes the speaker picks the best clue.

Objective: win rate, ties broken by fewer clues to completion.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterable, Sequence

from ..agents import LiteralGuesser, PragmaticGuesser, RSASpymaster
from ..game import Board
from ..meaning import MeaningModel
from ..rsa import NeighborCandidates, RSAConfig
from .metrics import summarize
from .simulate import run_matchup


def shared_wordlist(words: Sequence[str], meanings: Iterable[MeaningModel]
                    ) -> tuple[list[str], list[str]]:
    """(kept, dropped): board words known to *every* meaning model.

    A speaker cannot see cards its meaning model does not know (it would ignore an unknown
    assassin), so boards are drawn only from words every compared model covers. Then every
    condition plays the same boards, and none is handicapped by gaps in its vocabulary.
    """
    meanings = list(meanings)
    kept = [w for w in words if all(w in m for m in meanings)]
    return kept, [w for w in words if w not in kept]


def load_board_meanings(registry, keys: Sequence[str]) -> list[MeaningModel]:
    """The meaning models among `keys` whose data files exist (others are reported)."""
    models = []
    for key in keys:
        try:
            models.append(registry.get(key))
        except FileNotFoundError:
            print(f"  ! {key!r} unavailable; boards are not restricted to its vocabulary")
    return models


def _key(metrics: dict) -> tuple[float, float]:
    clues = metrics["clues_to_completion"]
    return (metrics["win_rate"], -(clues if not math.isnan(clues) else math.inf))


def tune_alpha_beta(
    meaning: MeaningModel,
    boards: Sequence[Board],
    alphas: Sequence[float] = (2, 5, 10, 20, 40),
    betas: Sequence[float] = (1, 2, 5, 10),
    base: RSAConfig | None = None,
    verbose: bool = True,
) -> dict:
    """Returns {"alpha", "beta", "alpha_search": [...], "beta_search": [...]}."""
    base = base or RSAConfig()
    candidates = NeighborCandidates(meaning)

    alpha_rows = []
    for a in alphas:
        cfg = replace(base, alpha=a)
        m = summarize(run_matchup(RSASpymaster(meaning, candidates, cfg),
                                  LiteralGuesser(meaning), boards))
        alpha_rows.append({"alpha": a, **m})
        if verbose:
            print(f"  alpha={a:<5} L0 win={m['win_rate']:.2f} clues={m['clues_to_completion']:.2f}")
    best_alpha = max(alpha_rows, key=_key)["alpha"]

    beta_rows = []
    for b in betas:
        cfg = replace(base, alpha=best_alpha, beta=b)
        m = summarize(run_matchup(RSASpymaster(meaning, candidates, cfg),
                                  PragmaticGuesser(meaning, candidates, cfg), boards))
        beta_rows.append({"beta": b, **m})
        if verbose:
            print(f"  beta={b:<5} L1 win={m['win_rate']:.2f} clues={m['clues_to_completion']:.2f}")
    best_beta = max(beta_rows, key=_key)["beta"]

    return {"alpha": best_alpha, "beta": best_beta,
            "alpha_search": alpha_rows, "beta_search": beta_rows}
