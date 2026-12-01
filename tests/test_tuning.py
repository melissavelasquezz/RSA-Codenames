from codenames_rsa.eval import make_boards
from codenames_rsa.eval.tuning import tune_alpha_beta
from codenames_rsa.game import SMALL_BOARD

BOARD_WORDS = ["river", "ocean", "lake", "shark", "dog", "horse", "flame", "piano", "moon"]


def test_tune_alpha_beta_picks_from_grid(toy_meaning):
    boards = make_boards(BOARD_WORDS, range(4), SMALL_BOARD)
    out = tune_alpha_beta(toy_meaning, boards, alphas=(1, 10), betas=(1, 5), verbose=False)
    assert out["alpha"] in (1, 10) and out["beta"] in (1, 5)
    assert len(out["alpha_search"]) == 2 and len(out["beta_search"]) == 2
    assert all(row["n_games"] == 4 for row in out["alpha_search"] + out["beta_search"])
