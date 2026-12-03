import numpy as np

from codenames_rsa.eval.tuning import shared_wordlist
from codenames_rsa.meaning import EmbeddingModel


def test_shared_wordlist_keeps_words_every_model_knows():
    a = EmbeddingModel(["sea", "dog", "tokyo"], np.eye(3))
    b = EmbeddingModel(["sea", "dog"], np.eye(2))
    assert shared_wordlist(["sea", "tokyo", "dog"], [a, b]) == (["sea", "dog"], ["tokyo"])
