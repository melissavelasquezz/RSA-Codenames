"""The batched turn value must match the original recursive implementation exactly."""

import numpy as np
import pytest

from codenames_rsa.rsa import expected_turn_values, expected_turn_values_batch


@pytest.mark.parametrize("top_k", [None, 1, 2, 3, 5])
@pytest.mark.parametrize("max_guesses", [1, 2, 4])
def test_batch_matches_recursive(top_k, max_guesses):
    rng = np.random.default_rng(top_k or 0)
    n_clues, n_words = 7, 8
    sims = rng.normal(size=(n_clues, n_words))
    payoffs = rng.choice([1.0, 0.0, -1.0, -10.0], size=n_words)
    continues = (payoffs > 0).astype(float)
    batch = expected_turn_values_batch(sims, payoffs, continues, max_guesses, 3.0, top_k)
    for c in range(n_clues):
        ref = expected_turn_values(sims[c], payoffs, continues, max_guesses, 3.0, top_k)
        np.testing.assert_allclose(batch[c], ref, atol=1e-12)


def test_fractional_continue_probs_as_in_l1():
    rng = np.random.default_rng(1)
    sims = rng.normal(size=(4, 6))
    payoffs = np.array([1.0, 1.0, -0.4, -0.4, -0.4, -0.4])
    continues = np.array([1.0, 1.0, 0.3, 0.3, 0.3, 0.3])
    batch = expected_turn_values_batch(sims, payoffs, continues, 3, 5.0, 2)
    for c in range(4):
        np.testing.assert_allclose(
            batch[c], expected_turn_values(sims[c], payoffs, continues, 3, 5.0, 2), atol=1e-12)


def test_budget_larger_than_board():
    sims = np.array([[0.2, 0.1]])
    ev = expected_turn_values_batch(sims, np.ones(2), np.ones(2), 4, 1.0)
    np.testing.assert_allclose(ev[0], [0, 1, 2, 2, 2])


def test_top_k_never_drops_the_first_guess_risk():
    # The assassin (word 2) is the 3rd most likely guess; top_k=1 must still count it.
    sims = np.array([1.0, 0.9, 0.8])
    payoffs, continues = np.array([1.0, 1.0, -10.0]), np.array([1.0, 1.0, 0.0])
    exact = expected_turn_values(sims, payoffs, continues, 2, 2.0)
    pruned = expected_turn_values(sims, payoffs, continues, 2, 2.0, top_k=1)
    assert pruned[1] == exact[1] < 0  # the first guess is always exact
