"""End-to-end run of the experiment pipeline on the toy semantic space."""

import json

from codenames_rsa.conditions import MeaningRegistry
from codenames_rsa.eval import make_boards
from codenames_rsa.eval.experiments import (cell_name, config_for, exact_vs_approximate,
                                            intervals, run_cell)
from codenames_rsa.eval.report import write_report
from codenames_rsa.game import SMALL_BOARD, play_game
from codenames_rsa.agents import LiteralGuesser, SimilaritySpymaster
from codenames_rsa.rsa import NeighborCandidates

BOARD_WORDS = ["river", "ocean", "lake", "shark", "dog", "horse", "flame", "piano", "moon"]


def test_config_for_uses_tuning():
    cfg = config_for("glove", {"glove": {"alpha": 3.0, "beta": 7.0}})
    assert (cfg.alpha, cfg.beta) == (3.0, 7.0)
    assert config_for("swow", {"glove": {"alpha": 3.0, "beta": 7.0}}).alpha == 10.0


def test_cells_are_saved_and_resumed(tmp_path, toy_meaning):
    registry = MeaningRegistry()
    registry.register("glove", toy_meaning)
    boards = make_boards(BOARD_WORDS, range(3), SMALL_BOARD)
    rec = run_cell("rsa", "L1", boards, registry, tmp_path)
    assert rec["n_games"] == 3 and 0 <= rec["win_rate"] <= 1
    assert rec["win_rate_lo"] <= rec["win_rate"] <= rec["win_rate_hi"]
    assert len((tmp_path / "games" / "rsa__L1.jsonl").read_text().splitlines()) == 3

    # A finished cell is loaded, not replayed.
    (tmp_path / "cells" / "rsa__L1.json").write_text(json.dumps({**rec, "win_rate": -1}))
    assert run_cell("rsa", "L1", boards, registry, tmp_path)["win_rate"] == -1


def test_report_writes_tables_and_figures(tmp_path, toy_meaning):
    registry = MeaningRegistry()
    registry.register("glove", toy_meaning)
    boards = make_boards(BOARD_WORDS, range(2), SMALL_BOARD)
    for s in ("baseline", "rsa"):
        for l in ("L0", "L1"):
            run_cell(s, l, boards, registry, tmp_path)
    exact = exact_vs_approximate(toy_meaning, boards, vocab_size=16)
    assert exact["n_boards"] == 2
    assert 0 <= exact["speaker_tv"] <= 1 and 0 <= exact["listener_tv"] <= 1
    assert exact["speaker_regret"] >= 0 and 0 <= exact["speaker_optimal"] <= 1
    (tmp_path / "exact_vs_approx.json").write_text(json.dumps(exact))

    summary = write_report(tmp_path).read_text(encoding="utf8")
    assert "| rsa | L1 |" in summary and "Exact vs approximate" in summary
    assert "| rsa__L0 | baseline__L0 | 2 |" in summary  # paired comparison
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "figures" / "crossplay_clues.png").exists()


def test_intervals_bracket_the_rate(toy_meaning, toy_board):
    results = [play_game(SimilaritySpymaster(toy_meaning, NeighborCandidates(toy_meaning)),
                         LiteralGuesser(toy_meaning), toy_board)] * 5
    iv = intervals(results)
    assert iv["win_rate_lo"] <= sum(r.won for r in results) / 5 <= iv["win_rate_hi"]


def test_cell_name_is_filesystem_safe():
    assert cell_name("a+b", "lm", None, "swow") == "aplusb__lm@swow"


def test_mismatched_speaker_only_uses_clues_the_guesser_knows(toy_meaning):
    import numpy as np
    from codenames_rsa.agents import RSASpymaster
    from codenames_rsa.eval.experiments import restrict_clues_to
    from codenames_rsa.meaning import EmbeddingModel

    listener = EmbeddingModel(["sea", "river"], np.eye(2))
    spymaster = RSASpymaster(toy_meaning, NeighborCandidates(toy_meaning, vocabulary=None))
    assert restrict_clues_to(spymaster, listener)
    assert spymaster.speaker.candidates.vocabulary == {"sea", "river"}


def test_interrupted_cell_resumes_from_logged_games(tmp_path, toy_meaning):
    registry = MeaningRegistry()
    registry.register("glove", toy_meaning)
    boards = make_boards(BOARD_WORDS, range(4), SMALL_BOARD)
    full = run_cell("rsa", "L0", boards, registry, tmp_path / "a")

    # Simulate an interruption after two games plus a half-written line.
    games = (tmp_path / "a" / "games" / "rsa__L0.jsonl").read_text().splitlines()
    part = tmp_path / "b" / "games" / "rsa__L0.jsonl"
    part.parent.mkdir(parents=True)
    part.write_text("\n".join(games[:2]) + "\n" + games[2][:40])
    resumed = run_cell("rsa", "L0", boards, registry, tmp_path / "b")
    assert len(part.read_text().splitlines()) == 4
    for k in ("n_games", "win_rate", "clues_to_completion"):
        assert resumed[k] == full[k]
