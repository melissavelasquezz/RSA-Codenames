"""Human-evaluation interface (proposal 3.3): 25 words, clue, click to reveal.

    python scripts/make_study_schedule.py --conditions baseline rsa   # once, before the study
    streamlit run human_eval/app.py

Participants act as guessers and play the boards in their schedule, with clues from the
spymaster condition assigned to each board. They are never shown the condition. Boards
scheduled with the `human` condition are human-human calibration rounds: a human spymaster
types the clue on the same device, then hands it to the guesser. After every turn the
guesser rates whether the clue made sense. Every action is appended to a JSONL log. If
the page is refreshed, entering the same participant ID resumes where they left off.

Environment overrides (mainly for tests):
    CODENAMES_SCHEDULE   schedule JSON   (default data/human_eval/schedule.json)
    CODENAMES_STUDY_LOG  log file        (default results/human_eval/<study_id>.jsonl)
    CODENAMES_DATA_DIR   data directory  (default data/)
    CODENAMES_TUNING     tuned alpha/beta from scripts/tune_rsa.py (default results/tuning.json)
    CODENAMES_BOARD_MEANINGS  boards use only words all of these meaning models know
                              (default "glove numberbatch swow", as in run_experiments.py)
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import streamlit as st

from codenames_rsa.conditions import (DATA_DIR, SPEAKER_CONDITIONS, MeaningRegistry,
                                      make_spymaster)
from codenames_rsa.eval.experiments import config_for, load_tuning
from codenames_rsa.eval.tuning import load_board_meanings, shared_wordlist
from codenames_rsa.game import Board, CardType, Clue, generate_board, load_wordlist
from codenames_rsa.human_eval import (HUMAN, RATING_SCALE, HumanGame, Phase, Schedule,
                                      StudyLogger, load_events)

ROOT = Path(__file__).resolve().parent.parent
COLORS = {CardType.TEAM: "#2563eb", CardType.NEUTRAL: "#c8b88a",
          CardType.OPPONENT: "#dc2626", CardType.ASSASSIN: "#111827"}
RATING_LABELS = {1: "1 · No sense", 2: "2", 3: "3", 4: "4", 5: "5 · Perfect sense"}
TURN_END_MESSAGES = {
    "won": "You found every blue word!",
    "used_all": "You used all your guesses for this clue.",
    "pass": "You ended the turn.",
    "neutral": "That was a neutral card. The turn is over.",
    "opponent": "That was an opponent card. The turn is over.",
    "assassin": "That was the assassin. The game is over.",
}
INSTRUCTIONS = """
You are the **guesser** in a one-team game of Codenames.

The board has 25 words. Some of them are secretly **blue**, and your job is to find them.
A spymaster who can see which words are blue gives you clues.

- Each clue is **one word and a number**. The word is related in meaning to some of the
  blue words, and the number says how many blue words it points at.
- **Example:** the clue **WATER · 2** means two blue words on the board have something to
  do with water. If the board has OCEAN, RIVER, PIANO and DOCTOR, the spymaster most
  likely means OCEAN and RIVER.
- The clue word itself is never on the board.
- Click words to guess them. You get **at most as many guesses as the number**.
- A **blue** card is correct and you may keep guessing. Any other card ends the turn.
  The **black** card is the assassin and ends the game.
- You may end a turn early after at least one guess.
- After each clue, rate how much it made sense to you.

Try to clear all blue words in as few clues as possible.
"""
HUMAN_INSTRUCTIONS = """
You are a **team of two** in a one-team game of Codenames: one of you is the
**spymaster** and the other is the **guesser**. You share this device and pass it back and
forth.

The board has 25 words. Some of them are secretly **blue**, and your team's job is to find
them. Only the spymaster can see which words are blue.

**Spymaster**
- When it is your turn, the screen shows the board with coloured borders: blue = your
  team, red = opponent, tan = neutral, black = the assassin. Make sure the guesser cannot
  see it.
- Type a clue of **one word and a number**. The word should be related in meaning to some
  of the blue words, and the number says how many blue words it points at.
- **Example:** if the blue words include OCEAN and RIVER, you could give **WATER · 2**.
  Avoid clues that also fit red words or the black word.
- The clue cannot be a word on the board, contain or sit inside a board word, or share a
  root with one (for SNOW, neither SNOW nor SNOWY is allowed). The app rejects such clues.
- Once you give the clue, hand the device to the guesser. Do not say anything else or
  give hints while they guess.

**Guesser**
- Press the button to show the board, then click words to guess them. You get **at most
  as many guesses as the number**.
- A **blue** card is correct and you may keep guessing. Any other card ends the turn.
  The **black** card is the assassin and ends the game.
- You may end a turn early after at least one guess.
- After each clue, rate how much it made sense to you. Then **hand the device back to the
  spymaster before pressing Continue**, because the next screen shows the key.

Try to clear all blue words in as few clues as possible.
"""


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


@st.cache_resource
def load_schedule(path: str) -> Schedule:
    return Schedule.load(path)


@st.cache_resource
def get_registry(data_dir: str) -> MeaningRegistry:
    return MeaningRegistry(Path(data_dir))


@st.cache_resource(show_spinner="Preparing the boards (first time only)...")
def load_words(path: str, data_dir: str, board_meanings: tuple[str, ...]) -> list[str]:
    """The board vocabulary of the automated experiments: wordlist entries that every
    meaning model in `board_meanings` knows (models without data files are skipped)."""
    models = load_board_meanings(get_registry(data_dir), board_meanings)
    return shared_wordlist(load_wordlist(path), models)[0]


@st.cache_resource(show_spinner="Loading the spymaster (first time only)...")
def get_spymaster(condition: str, data_dir: str, tuning_path: str):
    """The spymaster with the alpha/beta tuned for its meaning model, as in the experiments."""
    config = config_for(SPEAKER_CONDITIONS[condition].meaning, load_tuning(tuning_path))
    return make_spymaster(condition, get_registry(data_dir), config)


schedule_path = resolve(os.environ.get("CODENAMES_SCHEDULE", "data/human_eval/schedule.json"))
data_dir = str(resolve(os.environ.get("CODENAMES_DATA_DIR", DATA_DIR)))
tuning_path = str(resolve(os.environ.get("CODENAMES_TUNING", "results/tuning.json")))
board_meanings = tuple(os.environ.get("CODENAMES_BOARD_MEANINGS",
                                      "glove numberbatch swow").split())
st.set_page_config(page_title="Codenames study", layout="wide")
st.markdown("""<style>
div[data-testid="stButton"] button {min-height: 64px; font-weight: 600; text-transform: uppercase;}
.card {min-height: 64px; display: flex; align-items: center; justify-content: center;
       border-radius: 8px; font-weight: 600; text-transform: uppercase; margin-bottom: 1rem;}
.clue {font-size: 2.2rem; font-weight: 700; letter-spacing: .05em;}
</style>""", unsafe_allow_html=True)

if not schedule_path.exists():
    st.error(f"No study schedule at `{schedule_path}`. "
             "Create one with `python scripts/make_study_schedule.py`.")
    st.stop()
schedule = load_schedule(str(schedule_path))
log_path = resolve(os.environ.get("CODENAMES_STUDY_LOG",
                                  f"results/human_eval/{schedule.study_id}.jsonl"))
ss = st.session_state


#  state transitions

def load_block(index: int) -> None:
    participant = schedule.participants[ss.pid]
    ss.block_idx = index
    ss.handoff = False
    if index >= len(participant.blocks):
        ss.game = None
        return
    block = participant.blocks[index]
    log = StudyLogger(log_path, study_id=schedule.study_id, participant=ss.pid, block=index,
                      seed=block.seed, condition=block.condition, pilot=participant.pilot)
    previous = [e for e in load_events(log_path, ss.pid) if e.get("block") == index]
    started = next((e for e in previous if e["event"] == "game_start"), None)
    if started:  # resume on the logged board, whatever the board vocabulary is now
        ss.game = HumanGame.replay(Board.from_dict(started["board"]), schedule.max_clues,
                                   previous, log=log)
        log("resume")
    else:
        words = load_words(str(resolve(schedule.wordlist)), data_dir, board_meanings)
        board = generate_board(words, block.seed)
        ss.game = HumanGame(board, schedule.max_clues, log=log)
        ss.game.start()


def on_start() -> None:
    pid = ss.pid_input.strip().upper()
    if pid not in schedule.participants:
        ss.error = f"Unknown participant ID {pid!r}."
        return
    ss.pid = pid
    done = {e["block"] for e in load_events(log_path, pid) if e["event"] == "game_end"}
    blocks = schedule.participants[pid].blocks
    load_block(next((i for i in range(len(blocks)) if i not in done), len(blocks)))


def guarded(action) -> None:
    """Run a game action, turning rule violations into a message instead of a crash."""
    try:
        action()
    except (ValueError, RuntimeError) as e:
        ss.error = str(e)


def on_human_clue() -> None:
    def action():
        clue = Clue(ss.clue_word.strip().lower(), int(ss.clue_number))
        ss.game.give_clue(clue, spymaster_seconds=round(time.time() - ss.clue_started, 3))
        ss.handoff = True
    guarded(action)


def on_handoff_done() -> None:
    ss.handoff = False
    ss.game.mark_shown()


def on_next_board() -> None:
    if ss.game is not None and ss.game.phase == Phase.DONE:  # ignore double clicks
        load_block(ss.block_idx + 1)


#  rendering

def card_html(word: str, color: str, text: str = "white", border: str = "none") -> str:
    return (f"<div class='card' style='background:{color};color:{text};border:{border}'>"
            f"{word}</div>")


def render_board(game: HumanGame, clickable: bool, show_key: bool = False) -> None:
    cols = st.columns(5)
    for i, word in enumerate(game.board.words):
        card_type = game.board.types[i]
        with cols[i % 5]:
            if i in game.state.revealed:
                st.markdown(card_html(word, COLORS[card_type]), unsafe_allow_html=True)
            elif show_key:
                st.markdown(card_html(word, "#f8fafc", "#0f172a",
                                      f"4px solid {COLORS[card_type]}"), unsafe_allow_html=True)
            elif clickable:
                st.button(word, key=f"card-{i}", width="stretch",
                          on_click=guarded, args=(lambda i=i: game.guess(i),))
            else:
                st.markdown(card_html(word, "#e5e7eb", "#111827"), unsafe_allow_html=True)


def render_clue(game: HumanGame) -> None:
    clue = game.turn.clue
    st.markdown(f"<div class='clue'>{clue.word.upper()} · {clue.number}</div>",
                unsafe_allow_html=True)


def render_start() -> None:
    st.title("Codenames study")
    pass_and_play = all(b.condition == HUMAN for p in schedule.participants.values()
                        for b in p.blocks)
    st.markdown(HUMAN_INSTRUCTIONS if pass_and_play else INSTRUCTIONS)
    st.text_input("Participant ID", key="pid_input")
    st.button("Start", key="start", on_click=on_start, type="primary")


def render_human_spymaster(game: HumanGame) -> None:
    ss.setdefault("clue_started", time.time())
    st.subheader("Spymaster: only you should be looking at the screen")
    st.caption("Coloured borders show the key: blue = your team, red = opponent, "
               "tan = neutral, black = assassin.")
    render_board(game, clickable=False, show_key=True)
    with st.form("human-clue", clear_on_submit=True):
        st.text_input("Clue (one word)", key="clue_word")
        st.number_input("Number", min_value=1, max_value=len(game.state.remaining_team),
                        value=1, step=1, key="clue_number")
        st.form_submit_button("Give clue", on_click=on_human_clue, type="primary")


def render_ai_clue(game: HumanGame, condition: str) -> None:
    with st.spinner("The spymaster is thinking..."):
        spymaster = get_spymaster(condition, data_dir, tuning_path)
        spymaster.reset(game.board)  # shared across sessions; reset before every use
        started = time.time()
        clue = spymaster.give_clue(game.state.spymaster_view())
    config = getattr(getattr(spymaster, "speaker", None), "config", None)  # RSA only
    used = {"alpha": config.alpha, "beta": config.beta} if config else {}
    game.give_clue(clue, spymaster_seconds=round(time.time() - started, 3), **used)


def render_game(game: HumanGame) -> None:
    participant = schedule.participants[ss.pid]
    block = participant.blocks[ss.block_idx]
    clue_no = len(game.state.turns) + (game.phase == Phase.CLUE)
    st.caption(f"Board {ss.block_idx + 1} of {len(participant.blocks)} · "
               f"Clue {clue_no} of at most {game.max_clues} · "
               f"Blue words left: {len(game.state.remaining_team)}")

    if game.phase == Phase.CLUE:
        if block.condition == HUMAN:
            render_human_spymaster(game)
            return
        try:
            render_ai_clue(game, block.condition)
        except Exception as e:  # surfaced to the researcher running the session
            game.log("spymaster_error", message=repr(e))
            st.error(f"The spymaster failed to produce a clue: {e!r}")
            st.stop()

    if ss.handoff:
        ss.pop("clue_started", None)
        st.subheader("Clue given. Hand the device to the guesser.")
        st.button("I'm the guesser, show the board", key="handoff-done",
                  on_click=on_handoff_done, type="primary")
        return

    render_clue(game)
    if game.phase == Phase.GUESS:
        st.write(f"Guesses left: **{game.guesses_left}**")
        render_board(game, clickable=True)
        st.button("End turn", key="end-turn", disabled=not game.turn.guesses,
                  on_click=guarded, args=(game.end_turn,))

    elif game.phase == Phase.RATE:
        message = TURN_END_MESSAGES.get(game.last_turn_end_reason, "")
        if message:
            st.info(message)
        render_board(game, clickable=False)
        rating_key = f"rating-{ss.block_idx}-{len(game.state.turns)}"
        st.radio("Did this clue make sense?", RATING_SCALE, index=None, horizontal=True,
                 format_func=RATING_LABELS.get, key=rating_key)
        if block.condition == HUMAN and not game.state.over:
            st.caption("Hand the device back to the spymaster before pressing Continue: "
                       "the next screen shows the key.")
        st.button("Continue", key="submit-rating", type="primary",
                  disabled=ss.get(rating_key) is None,
                  on_click=guarded, args=(lambda: game.rate(ss[rating_key]),))

    elif game.phase == Phase.DONE:
        render_board(game, clickable=False)
        if game.state.won:
            st.success(f"Board cleared in {len(game.state.turns)} clues!")
        elif game.state.lost:
            st.error("The assassin was revealed. This board is over.")
        else:
            st.warning("Out of clues for this board.")
        last = ss.block_idx + 1 >= len(participant.blocks)
        st.button("Finish" if last else "Next board", key="next-board",
                  on_click=on_next_board, type="primary")


if ss.get("error"):
    st.warning(ss.pop("error"))

if "pid" not in ss:
    render_start()
elif ss.game is None:
    st.title("All done. Thank you for participating!")
    st.caption("You can close this tab.")
else:
    render_game(ss.game)
