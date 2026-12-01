from codenames_rsa.conditions import DATA_DIR
from codenames_rsa.game import generate_board, load_wordlist


def test_committed_wordlist():
    words = load_wordlist(DATA_DIR / "wordlists" / "codenames.txt")
    assert len(words) == 396
    assert len(set(words)) == len(words)
    assert all(w.isalpha() and w.islower() for w in words)
    assert len(generate_board(words, seed=0).words) == 25
