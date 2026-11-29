"""One board played by a human guesser, independent of the UI.

The rules match `game.engine.play_game`: at most `number` guesses per clue, the turn ends
on the first non-team card, and the game ends when the board is cleared, the assassin is
revealed, or `max_clues` clues have been given. After each turn the guesser rates whether
the clue made sense (proposal 3.3, secondary measure) before the next clue is shown.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Callable, Iterable

from ..game import Board, CardType, Clue, GameResult, GameState, is_legal_clue
from ..game.state import GuessRecord, TurnRecord

RATING_SCALE = (1, 2, 3, 4, 5)


class Phase(str, Enum):
    CLUE = "clue"  # waiting for the spymaster (AI or human) to give a clue
    GUESS = "guess"
    RATE = "rate"  # turn over, waiting for the "did this clue make sense?" rating
    DONE = "done"


def _no_log(event: str, **fields) -> None:
    pass


class HumanGame:
    def __init__(self, board: Board, max_clues: int,
                 log: Callable[..., None] = _no_log, clock: Callable[[], float] = time.time):
        self.board = board
        self.max_clues = max_clues
        self.log = log
        self.clock = clock
        self.state = GameState(board)
        self.phase = Phase.CLUE
        self.last_turn_end_reason: str | None = None
        self._last_action = clock()

    def start(self) -> None:
        self.log("game_start", board=self.board.to_dict(), max_clues=self.max_clues)

    @property
    def turn(self) -> TurnRecord | None:
        return self.state.turns[-1] if self.state.turns else None

    @property
    def guesses_left(self) -> int:
        if self.phase != Phase.GUESS:
            return 0
        return self.turn.clue.number - len(self.turn.guesses)

    def give_clue(self, clue: Clue, **extra) -> None:
        self._require(Phase.CLUE)
        if not is_legal_clue(clue.word, self.board.words):
            raise ValueError(f"Illegal clue {clue.word!r}")
        if not 1 <= clue.number <= len(self.state.remaining_team):
            raise ValueError(f"Clue number must be between 1 and {len(self.state.remaining_team)}")
        self.state.turns.append(TurnRecord(clue))
        self.phase = Phase.GUESS
        self.log("clue", turn=len(self.state.turns), word=clue.word, number=clue.number, **extra)
        self._last_action = self.clock()

    def mark_shown(self) -> None:
        """Restart the response-time clock, e.g. once a handed-over device shows the board."""
        self._last_action = self.clock()

    def guess(self, index: int) -> CardType:
        self._require(Phase.GUESS)
        if index in self.state.revealed:
            raise ValueError(f"Card {index} is already revealed")
        now = self.clock()
        card_type = self.state.reveal(index)
        self.turn.guesses.append(GuessRecord(index, self.board.words[index], card_type))
        self.log("guess", turn=len(self.state.turns), index=index,
                 word=self.board.words[index], type=card_type.value,
                 rt=round(now - self._last_action, 3))
        self._last_action = now

        if card_type != CardType.TEAM:
            self._end_turn(card_type.value)
        elif self.state.won:
            self._end_turn("won")
        elif self.guesses_left == 0:
            self._end_turn("used_all")
        return card_type

    def end_turn(self) -> None:
        """The guesser stops early. At least one guess is required, as in the real game."""
        self._require(Phase.GUESS)
        if not self.turn.guesses:
            raise ValueError("Make at least one guess before ending the turn")
        self._end_turn("pass")

    def rate(self, score: int) -> None:
        self._require(Phase.RATE)
        if score not in RATING_SCALE:
            raise ValueError(f"Rating must be one of {RATING_SCALE}")
        self.log("rating", turn=len(self.state.turns), score=score)
        if self.state.over or len(self.state.turns) >= self.max_clues:
            self.phase = Phase.DONE
            self.log("game_end", won=self.state.won, hit_assassin=self.state.lost,
                     n_clues=len(self.state.turns))
        else:
            self.phase = Phase.CLUE

    def result(self) -> GameResult:
        return GameResult(board=self.board, won=self.state.won, hit_assassin=self.state.lost,
                          n_clues=len(self.state.turns), turns=self.state.turns)

    def _end_turn(self, reason: str) -> None:
        self.phase = Phase.RATE
        self.last_turn_end_reason = reason
        self.log("turn_end", turn=len(self.state.turns), reason=reason,
                 n_correct=self.turn.n_correct)

    def _require(self, phase: Phase) -> None:
        if self.phase != phase:
            raise RuntimeError(f"Expected phase {phase.value}, game is in {self.phase.value}")

    @classmethod
    def replay(cls, board: Board, max_clues: int, events: Iterable[dict],
               log: Callable[..., None] = _no_log,
               clock: Callable[[], float] = time.time) -> "HumanGame":
        """Rebuild a game from its logged events (e.g. after a browser refresh), then
        attach `log` so new actions are appended to the same log."""
        game = cls(board, max_clues, clock=clock)
        for e in events:
            if e["event"] == "clue":
                game.give_clue(Clue(e["word"], e["number"]))
            elif e["event"] == "guess":
                game.guess(e["index"])
            elif e["event"] == "turn_end" and e["reason"] == "pass":
                game.end_turn()
            elif e["event"] == "rating":
                game.rate(e["score"])
        game.log = log
        game._last_action = clock()
        return game
