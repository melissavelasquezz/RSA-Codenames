"""Drive human_eval/app.py headlessly with Streamlit's AppTest.

A toy wordlist and toy GloVe-format vectors stand in for the real data, so the real
baseline spymaster runs through the real MeaningRegistry loading path.
"""

from pathlib import Path
from string import ascii_lowercase

import numpy as np
import pytest

pytest.importorskip("streamlit")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from codenames_rsa.human_eval import load_events, make_schedule  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "human_eval" / "app.py")
BOARD_WORDS = [f"card{a}{b}" for a in "abc" for b in ascii_lowercase[:10]]
HINT_WORDS = [f"hint{a}{b}" for a in "abc" for b in ascii_lowercase[:10]]


@pytest.fixture
def study(tmp_path, monkeypatch):
    (tmp_path / "words.txt").write_text("\n".join(BOARD_WORDS))
    emb = tmp_path / "data" / "embeddings"
    emb.mkdir(parents=True)
    rng = np.random.default_rng(0)
    (emb / "glove.6B.300d.txt").write_text("\n".join(
        w + " " + " ".join(f"{x:.4f}" for x in rng.normal(size=8))
        for w in BOARD_WORDS + HINT_WORDS))
    # P01 starts with the AI condition, P02 with the human spymaster.
    make_schedule("test", ["baseline", "human"], n_participants=2, n_boards=2,
                  wordlist=str(tmp_path / "words.txt"), max_clues=3).save(tmp_path / "s.json")
    monkeypatch.setenv("CODENAMES_SCHEDULE", str(tmp_path / "s.json"))
    monkeypatch.setenv("CODENAMES_STUDY_LOG", str(tmp_path / "log.jsonl"))
    monkeypatch.setenv("CODENAMES_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CODENAMES_TUNING", str(tmp_path / "tuning.json"))  # absent: defaults
    return tmp_path


def start(pid):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input(key="pid_input").input(pid)
    at.button(key="start").click().run()
    assert not at.exception, at.exception
    return at


def card_buttons(at):
    return [b for b in at.button if b.key and b.key.startswith("card-")]


def page_text(at):
    return " ".join(str(e.value) for kind in ("markdown", "caption", "header", "subheader",
                                               "title", "info", "success", "warning")
                    for e in getattr(at, kind))


def finish_turn(at):
    """Guess until the turn ends, then submit a rating."""
    while card_buttons(at):
        card_buttons(at)[0].click().run()
    rating_key = next(r.key for r in at.radio)
    at.radio(key=rating_key).set_value(4).run()
    at.button(key="submit-rating").click().run()
    assert not at.exception, at.exception


def test_unknown_participant_is_rejected(study):
    at = start("nobody")
    assert "Unknown participant ID" in at.warning[0].value
    assert not card_buttons(at)


def test_ai_spymaster_round_is_logged_and_blind(study):
    at = start("p01")
    assert len(card_buttons(at)) == 25
    assert "baseline" not in page_text(at)  # participant never sees the condition

    finish_turn(at)
    events = load_events(study / "log.jsonl", "P01")
    kinds = [e["event"] for e in events]
    assert kinds[:2] == ["game_start", "clue"] and "turn_end" in kinds
    assert {e["condition"] for e in events} == {"baseline"}
    clue = next(e for e in events if e["event"] == "clue")
    guesses = [e for e in events if e["event"] == "guess"]
    assert 1 <= len(guesses) <= clue["number"]
    assert all(e["rt"] >= 0 for e in guesses)
    assert [e["score"] for e in events if e["event"] == "rating"] == [4]


def test_board_completion_advances_to_next_block(study):
    at = start("P01")
    while not any(b.key == "next-board" for b in at.button):
        finish_turn(at)
    at.button(key="next-board").click().run()
    # Block 2 for P01 is the human-spymaster condition.
    assert "Spymaster" in page_text(at)
    assert any(e["event"] == "game_end" for e in load_events(study / "log.jsonl", "P01"))


def test_human_spymaster_handoff(study):
    at = start("P02")
    assert "Spymaster" in page_text(at)
    assert not card_buttons(at)  # key view is read-only

    at.text_input(key="clue_word").input("hintaa")
    at.number_input(key="clue_number").set_value(2)
    next(b for b in at.button if b.label == "Give clue").click().run()
    assert not at.exception, at.exception
    assert not card_buttons(at)  # board hidden until the guesser takes over
    at.button(key="handoff-done").click().run()

    assert "HINTAA · 2" in page_text(at)
    assert len(card_buttons(at)) == 25
    clue = next(e for e in load_events(study / "log.jsonl", "P02") if e["event"] == "clue")
    assert clue["word"] == "hintaa" and clue["condition"] == "human"
    assert clue["spymaster_seconds"] >= 0


def test_illegal_human_clue_shows_error(study):
    at = start("P02")
    at.text_input(key="clue_word").input(BOARD_WORDS[0])
    next(b for b in at.button if b.label == "Give clue").click().run()
    assert any("Illegal clue" in w.value for w in at.warning)
    assert not any(e["event"] == "clue" for e in load_events(study / "log.jsonl", "P02"))


def test_refresh_resumes_same_board(study):
    at = start("P01")
    card_buttons(at)[0].click().run()
    phase_before = at.session_state["game"].phase
    events = load_events(study / "log.jsonl", "P01")
    clue_before = next(e for e in events if e["event"] == "clue")
    guessed = {e["index"] for e in events if e["event"] == "guess"}

    at = start("P01")  # new browser session, same participant
    kinds = [e["event"] for e in load_events(study / "log.jsonl", "P01")]
    assert kinds.count("game_start") == 1 and "resume" in kinds
    assert kinds.count("clue") == 1  # no new clue generated for the turn in progress
    assert f"{clue_before['word'].upper()} · {clue_before['number']}" in page_text(at)
    game = at.session_state["game"]
    assert game.state.revealed == guessed and game.phase == phase_before


def test_rsa_spymaster_uses_tuned_alpha_beta(study, monkeypatch):
    (study / "tuning.json").write_text('{"glove": {"alpha": 33.0, "beta": 2.0}}')
    make_schedule("test", ["rsa"], n_participants=1, n_boards=1,
                  wordlist=str(study / "words.txt"), max_clues=3).save(study / "rsa.json")
    monkeypatch.setenv("CODENAMES_SCHEDULE", str(study / "rsa.json"))
    start("P01")
    clue = next(e for e in load_events(study / "log.jsonl", "P01") if e["event"] == "clue")
    assert (clue["alpha"], clue["beta"]) == (33.0, 2.0)


def test_boards_use_only_words_the_meaning_models_know(study):
    unknown = [f"mystery{c}" for c in "abcdefghij"]  # not in the toy embeddings
    (study / "words.txt").write_text("\n".join(unknown + BOARD_WORDS))
    start("P01")
    board = next(e for e in load_events(study / "log.jsonl", "P01")
                 if e["event"] == "game_start")["board"]
    assert len(board["words"]) == 25 and not set(board["words"]) & set(unknown)


def test_resume_keeps_logged_board_if_vocabulary_changes(study):
    at = start("P01")
    words_before = at.session_state["game"].board.words
    (study / "words.txt").write_text("\n".join(reversed(BOARD_WORDS)))
    st.cache_resource.clear()  # as after restarting the server
    at = start("P01")
    assert at.session_state["game"].board.words == words_before


def test_start_screen_instructions_match_schedule(study, monkeypatch):
    at = AppTest.from_file(APP, default_timeout=60).run()  # mixed AI/human schedule
    assert "one-team game" in page_text(at) and "team of two" not in page_text(at)

    make_schedule("calibration", ["human"], n_participants=1, n_boards=2,
                  wordlist=str(study / "words.txt"), max_clues=3).save(study / "cal.json")
    monkeypatch.setenv("CODENAMES_SCHEDULE", str(study / "cal.json"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert "team of two" in page_text(at) and "Spymaster" in page_text(at)
