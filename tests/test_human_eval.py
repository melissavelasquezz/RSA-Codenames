from collections import Counter

import pytest

from codenames_rsa.game import Board, CardType, Clue
from codenames_rsa.human_eval import (HumanGame, Phase, Schedule, StudyLogger, assign_blocks,
                                      blocks_from_events, load_events, make_schedule,
                                      summarize_by_condition)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class EventList(list):
    def __call__(self, event, **fields):
        self.append({"event": event, **fields})


def idx(board, word):
    return board.words.index(word)


# ------------------------------------------------------------------ schedule

def test_blocks_alternate_and_balance_conditions():
    blocks = assign_blocks(0, list(range(6)), ["a", "b"])
    assert [b.condition for b in blocks] == ["a", "b"] * 3
    assert sorted(b.seed for b in blocks) == list(range(6))
    assert [b.condition for b in assign_blocks(1, list(range(6)), ["a", "b"])][0] == "b"


def test_adjacent_participants_see_each_board_under_both_conditions():
    seeds = list(range(8))
    p0 = {b.seed: b.condition for b in assign_blocks(0, seeds, ["a", "b"])}
    p1 = {b.seed: b.condition for b in assign_blocks(1, seeds, ["a", "b"])}
    assert all(p0[s] != p1[s] for s in seeds)


def test_board_count_must_divide_conditions():
    with pytest.raises(ValueError):
        assign_blocks(0, [1, 2, 3], ["a", "b"])


def test_schedule_round_trip_and_pilot_flags(tmp_path):
    s = make_schedule("s", ["a", "b"], n_participants=4, n_boards=4, wordlist="w.txt", n_pilot=2)
    s.save(tmp_path / "s.json")
    loaded = Schedule.load(tmp_path / "s.json")
    assert loaded.participants == s.participants
    assert [p for p, v in loaded.participants.items() if v.pilot] == ["PILOT01", "PILOT02"]
    # Main group is balanced on its own: every board gets each condition equally often.
    main = [p for p in loaded.participants.values() if not p.pilot]
    per_board = Counter((b.seed, b.condition) for p in main for b in p.blocks)
    assert set(per_board.values()) == {2}


# ------------------------------------------------------------------ game session

def new_game(toy_board, max_clues=12):
    log, clock = EventList(), FakeClock()
    game = HumanGame(toy_board, max_clues, log=log, clock=clock)
    game.start()
    return game, log, clock


def test_guesses_capped_at_clue_number(toy_board):
    game, log, _ = new_game(toy_board)
    game.give_clue(Clue("wet", 2))
    game.guess(idx(toy_board, "river"))
    assert game.phase == Phase.GUESS and game.guesses_left == 1
    game.guess(idx(toy_board, "ocean"))
    assert game.phase == Phase.RATE and game.last_turn_end_reason == "used_all"


def test_wrong_card_ends_turn_and_assassin_ends_game(toy_board):
    game, log, _ = new_game(toy_board)
    game.give_clue(Clue("wet", 3))
    assert game.guess(idx(toy_board, "flame")) == CardType.NEUTRAL
    assert game.phase == Phase.RATE
    game.rate(3)
    game.give_clue(Clue("fin", 1))
    game.guess(idx(toy_board, "shark"))
    game.rate(1)
    assert game.phase == Phase.DONE
    end = log[-1]
    assert end["event"] == "game_end" and end["hit_assassin"] and not end["won"]


def test_rules_are_enforced(toy_board):
    game, _, _ = new_game(toy_board)
    with pytest.raises(ValueError):
        game.give_clue(Clue("river", 1))  # board word
    with pytest.raises(ValueError):
        game.give_clue(Clue("wet", 4))  # only 3 team words
    game.give_clue(Clue("wet", 2))
    with pytest.raises(ValueError):
        game.end_turn()  # must guess at least once
    with pytest.raises(RuntimeError):
        game.rate(3)  # turn still in progress
    game.guess(idx(toy_board, "river"))
    with pytest.raises(ValueError):
        game.guess(idx(toy_board, "river"))
    game.end_turn()
    with pytest.raises(ValueError):
        game.rate(7)


def test_max_clues_ends_game(toy_board):
    game, log, _ = new_game(toy_board, max_clues=1)
    game.give_clue(Clue("wet", 1))
    game.guess(idx(toy_board, "river"))
    game.rate(5)
    assert game.phase == Phase.DONE and log[-1]["n_clues"] == 1


def test_response_times_measured_from_clue_and_previous_guess(toy_board):
    game, log, clock = new_game(toy_board)
    clock.t = 10
    game.give_clue(Clue("wet", 2))
    clock.t = 13.5
    game.guess(idx(toy_board, "river"))
    clock.t = 15
    game.guess(idx(toy_board, "lake"))
    assert [e["rt"] for e in log if e["event"] == "guess"] == [3.5, 1.5]


def test_replay_restores_state(toy_board):
    game, log, _ = new_game(toy_board)
    game.give_clue(Clue("wet", 2))
    game.guess(idx(toy_board, "river"))
    game.end_turn()
    game.rate(4)
    game.give_clue(Clue("star", 1))

    restored = HumanGame.replay(toy_board, 12, log)
    assert restored.phase == Phase.GUESS
    assert restored.state.revealed == game.state.revealed
    assert [str(t.clue) for t in restored.state.turns] == ["wet, 2", "star, 1"]


# ------------------------------------------------------------------ logging + analysis

def play_block(logger, board, condition, block, wrong_first=False, pilot=False):
    log = logger.bind(participant="P01" if not pilot else "PILOT01", block=block,
                      seed=0, condition=condition, pilot=pilot)
    game = HumanGame(board, 12, log=log)
    game.start()
    game.give_clue(Clue("wet", 3))
    for w in (["flame"] if wrong_first else []) + ["river", "ocean", "lake"]:
        if game.phase != Phase.GUESS:
            game.rate(2)
            game.give_clue(Clue("wet", 3))
        game.guess(idx(board, w))
    game.rate(5)
    return game


def test_log_analysis_by_condition(tmp_path, toy_board):
    logger = StudyLogger(tmp_path / "log.jsonl", study_id="s")
    play_block(logger, toy_board, "rsa", 0)
    play_block(logger, toy_board, "baseline", 1, wrong_first=True)
    play_block(logger, toy_board, "rsa", 0, pilot=True)

    events = load_events(tmp_path / "log.jsonl")
    assert {e["event"] for e in events} >= {"game_start", "clue", "guess", "turn_end",
                                           "rating", "game_end"}
    assert len(load_events(tmp_path / "log.jsonl", participant="P01")) < len(events)

    records = blocks_from_events(events)
    assert len(records) == 3 and all(r.finished for r in records)
    summary = summarize_by_condition(records)
    assert summary["rsa"]["n_games"] == 1  # pilot excluded
    assert summary["rsa"]["clues_to_completion"] == 1
    assert summary["baseline"]["clues_to_completion"] == 2
    assert summary["baseline"]["neutral_rate"] == pytest.approx(0.25)
    assert summary["baseline"]["mean_rating"] == pytest.approx(3.5)
    assert summarize_by_condition(records, include_pilot=True)["rsa"]["n_games"] == 2


def test_board_dict_round_trip(toy_board):
    assert Board.from_dict(toy_board.to_dict()) == toy_board


def test_report_files_exclude_pilot(tmp_path):
    import csv

    from codenames_rsa.game import CardType as T, GameResult
    from codenames_rsa.human_eval import BlockRecord
    from codenames_rsa.human_eval.report import write_human_report

    board = Board(words=("x", "y"), types=(T.TEAM, T.ASSASSIN), seed=1)

    def rec(pid, block, condition, won, n_clues, rating, pilot=False):
        return BlockRecord(pid, block, condition, pilot,
                           GameResult(board, won, not won, n_clues), True, 12, [1.0], [rating])

    records = [rec("P01", 0, "baseline", True, 6, 2), rec("P01", 1, "rsa", True, 4, 4),
               rec("P02", 0, "baseline", False, 3, 2), rec("P02", 1, "rsa", True, 8, 5),
               rec("PILOT01", 0, "rsa", True, 1, 1, pilot=True)]
    md = write_human_report(records, tmp_path / "out", "log.jsonl", notes=["NOTE"]).read_text()
    assert "NOTE" in md and "PILOT01" not in md

    games = list(csv.DictReader(open(tmp_path / "out" / "games.csv")))
    assert len(games) == 4
    paired = list(csv.DictReader(open(tmp_path / "out" / "paired.csv")))
    clues = next(r for r in paired if r["measure"].startswith("clues"))
    assert float(clues["mean_diff"]) == -3.0  # P01 4-6, P02 8-12 (loss = cap)

    with pytest.raises(ValueError):
        write_human_report([r for r in records if r.pilot], tmp_path / "none", "log.jsonl")
