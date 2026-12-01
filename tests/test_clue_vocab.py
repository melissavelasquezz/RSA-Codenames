"""Clue candidates are restricted to common English words (see common_clue_words)."""

import numpy as np

from codenames_rsa.meaning import EmbeddingModel
from codenames_rsa.rsa import NeighborCandidates
from codenames_rsa.rsa.candidates import common_clue_words


def test_common_clue_words():
    vocab = common_clue_words()
    assert 25_000 < len(vocab) < 30_000
    assert {"ocean", "music", "animal"} <= vocab
    assert "acephalocheiria" not in vocab and "a" not in vocab


def _model():
    # "zzqrare" is nearest to "river" but is not a common word.
    words = ["river", "zzqrare", "stream", "water", "dog"]
    vecs = np.array([[1, 0], [1, 0.01], [1, 0.1], [1, 0.2], [0, 1]], float)
    return EmbeddingModel(words, vecs)


def test_rare_neighbors_are_skipped():
    gen = NeighborCandidates(_model(), k_per_word=2)
    assert gen.generate(["river"], ["river", "dog"]) == ["stream", "water"]


def test_unrestricted_vocabulary():
    gen = NeighborCandidates(_model(), k_per_word=2, vocabulary=None)
    assert gen.generate(["river"], ["river", "dog"]) == ["zzqrare", "stream"]


def test_falls_back_when_vocabulary_leaves_nothing():
    gen = NeighborCandidates(_model(), k_per_word=2, vocabulary={"nothing"})
    assert gen.generate(["river"], ["river", "dog"]) == ["zzqrare", "stream"]
    assert gen.n_unrestricted == 1
