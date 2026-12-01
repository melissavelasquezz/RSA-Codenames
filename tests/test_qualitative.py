import pytest

from codenames_rsa.agents import LiteralGuesser, RSASpymaster
from codenames_rsa.eval.qualitative import clue_style_summary, corpus_frequency
from codenames_rsa.game import play_game
from codenames_rsa.rsa import FixedVocabCandidates

pytest.importorskip("wordfreq")


def test_corpus_frequency_orders_common_above_rare():
    assert corpus_frequency(["water", "dog"]) > corpus_frequency(["zygote", "quasar"])
    assert corpus_frequency(["notawordxyz"]) == 0.0


def test_clue_style_summary(toy_meaning, toy_board):
    spymaster = RSASpymaster(toy_meaning, FixedVocabCandidates(["sea", "wet", "pet", "song"]))
    result = play_game(spymaster, LiteralGuesser(toy_meaning), toy_board)
    s = clue_style_summary([result], toy_meaning)
    assert s["n_clues"] == result.n_clues
    assert 0 < s["distinct_clue_ratio"] <= 1
    assert s["mean_zipf_frequency"] > 3
    assert s["mean_target_rank"] >= 1
