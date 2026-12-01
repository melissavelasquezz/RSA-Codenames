from codenames_rsa.game import is_legal_clue
from codenames_rsa.game.rules import shares_root


def test_word_forms_of_board_words_are_illegal():
    board = ["parachute", "nurse", "theater", "fire"]
    for clue in ("parachutic", "nursing", "theatre"):
        assert not is_legal_clue(clue, board), clue


def test_unrelated_words_stay_legal():
    board = ["parachute", "nurse", "theater", "fire", "head", "card"]
    for clue in ("sky", "hospital", "stage", "first", "heal", "cart"):
        assert is_legal_clue(clue, board), clue


def test_shares_root_threshold():
    assert shares_root("nursing", "nurse")      # "nurs" = 4 letters, shorter word has 5
    assert not shares_root("first", "fire")     # only "fir" in common
    assert not shares_root("court", "cover")    # only "co"
    assert shares_root("courage", "court")      # conservative false positive, by design
