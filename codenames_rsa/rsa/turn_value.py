"""Expected value of a whole guessing turn under an L0 guesser.

This is the speaker's utility (proposal, Section 2). Rather than rewarding a clue for
ranking the targets highly, we simulate the turn: L0 samples a word, the turn continues
only if that word was a team card, and the next guess is drawn from L0 renormalized over
the words still on the board. Each card type has a payoff, so the trade-off between
ambition (larger numbers) and risk (hitting the assassin) falls out of the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..game import CardType
from .literal_listener import softmax


@dataclass(frozen=True)
class Payoffs:
    team: float = 1.0
    neutral: float = 0.0
    opponent: float = -1.0
    assassin: float = -10.0

    def of(self, card_type: CardType) -> float:
        return getattr(self, card_type.value)


def expected_turn_values(
    sims: np.ndarray,
    payoffs: np.ndarray,
    continue_probs: np.ndarray,
    max_guesses: int,
    alpha: float,
    top_k: int | None = None,
) -> np.ndarray:
    """Expected turn value for every guess budget 0..max_guesses in one pass.

    Args:
        sims: similarity of the clue to each unrevealed word.
        payoffs: expected payoff of revealing each word.
        continue_probs: probability the turn continues after revealing each word
            (1/0 when the card types are known; fractional under uncertainty, as in L1).
        max_guesses: largest guess budget to evaluate (the clue number).
        alpha: L0 rationality.
        top_k: if set, the turn only *continues* from the k most likely guesses at each
            step. The value of the guess itself is always computed over every word, so the
            risk of the assassin and other bad cards is never dropped; what is lost is the
            follow-up after unlikely guesses (which can be worth more or less than zero).
            This is the main tractability knob; `None` is exact.

    Returns:
        Array `ev` of length max_guesses + 1 where ev[n] is the expected value of a turn
        in which the guesser takes at most n guesses.

    Note: the real rules allow number + 1 guesses; we model the guesser stopping at n.
    """
    sims = np.asarray(sims, dtype=np.float64)

    def rec(available: tuple[int, ...], budget: int) -> np.ndarray:
        ev = np.zeros(budget + 1)
        if budget == 0 or not available:
            return ev
        p = softmax(sims[list(available)], alpha)
        ev[1:] += p @ payoffs[list(available)]  # this guess, over every word
        branch = np.arange(len(available))
        if top_k is not None and top_k < len(available):
            branch = np.argpartition(-p, top_k)[:top_k]
        for j, pj in zip(branch, p[branch]):
            i = available[j]
            if continue_probs[i] > 0 and budget > 1:
                sub = rec(available[:j] + available[j + 1:], budget - 1)
                ev[2:] += pj * continue_probs[i] * sub[1:]
        return ev

    return rec(tuple(range(len(sims))), max_guesses)


def expected_turn_values_batch(
    sims: np.ndarray,
    payoffs: np.ndarray,
    continue_probs: np.ndarray,
    max_guesses: int,
    alpha: float,
    top_k: int | None = None,
) -> np.ndarray:
    """`expected_turn_values` for many clues at once (same result, much faster).

    Args:
        sims: shape (n_clues, n_words), similarity of each clue to each unrevealed word.
        payoffs, continue_probs, max_guesses, alpha, top_k: as in `expected_turn_values`
            (shared by all clues).

    Returns:
        Array of shape (n_clues, max_guesses + 1); row c is `expected_turn_values` for clue c.

    Instead of recursing once per branch, every partial turn ("state") of every clue is a
    row of a matrix, and all states at the same guess depth are expanded together:
    each state holds its clue, the words still on the board, and the probability of
    reaching it. A guess at depth d adds to the value of every budget n >= d.
    """
    sims = np.atleast_2d(np.asarray(sims, dtype=np.float64))
    payoffs = np.asarray(payoffs, dtype=np.float64)
    continue_probs = np.asarray(continue_probs, dtype=np.float64)
    n_clues, n_words = sims.shape
    ev = np.zeros((n_clues, max_guesses + 1))

    clue_of = np.arange(n_clues)  # clue index of each state
    available = np.ones((n_clues, n_words), dtype=bool)  # words still on the board
    weight = np.ones(n_clues)  # probability of reaching each state

    for depth in range(1, min(max_guesses, n_words) + 1):
        if len(clue_of) == 0:
            break
        n_avail = n_words - depth + 1  # every state at this depth has the same count
        logits = np.where(available, alpha * sims[clue_of], -np.inf)
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)

        # The value of this guess is over every available word (p is 0 elsewhere).
        step_value = (p @ payoffs) * weight
        np.add.at(ev[:, depth:], clue_of, step_value[:, None])

        k = n_avail if top_k is None else min(top_k, n_avail)
        if k < n_avail:  # continue only from each state's k most likely guesses
            idx = np.argpartition(-p, k - 1, axis=1)[:, :k]
        else:  # all available words (unavailable ones sort last)
            idx = np.argsort(~available, axis=1, kind="stable")[:, :k]
        pk = np.take_along_axis(p, idx, axis=1)

        if depth == max_guesses:
            break
        # Expand: one child state per (state, guess) where the turn continues.
        child_weight = (weight[:, None] * pk * continue_probs[idx]).ravel()
        parent = np.repeat(np.arange(len(clue_of)), k)
        guessed = idx.ravel()
        keep = child_weight > 0
        parent, guessed, weight = parent[keep], guessed[keep], child_weight[keep]
        available = available[parent].copy()
        available[np.arange(len(parent)), guessed] = False
        clue_of = clue_of[parent]
    return ev
