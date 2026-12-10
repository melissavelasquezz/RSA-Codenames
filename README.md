# RSA-Codenames
An RSA-Based Machine Learning Study of Codenames

CS 4701 — Tanya Paul, Melissa Velasquez, Carissa Zheng.

**Question:** RSA needs a model of word meaning and a set of candidate utterances. At which
stage does machine learning help most? We build an RSA pipeline (L0 → S1 → L1) for the
single-team Codenames variant and swap one component at a time.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # core + tests
pip install -e ".[ml,ui]"        # LM components + Streamlit study UI
pip install -e ".[analysis]"     # matplotlib for result figures
python scripts/download_data.py  # GloVe + Numberbatch; see data/README.md for SWOW
pytest
```

## Layout

```
codenames_rsa/
  game/        board.py (seeded boards), rules.py (Clue, legality), state.py (views), engine.py (play_game)
  meaning/     MeaningModel interface; GloVe/Numberbatch (embeddings.py); SWOW (swow.py)
  rsa/         literal_listener.py (L0), turn_value.py (speaker utility), speaker.py (S1),
               pragmatic_listener.py (L1), candidates.py (clue-space pruning), config.py
  agents/      baseline.py (similarity spymaster, L0 guesser), rsa_agents.py (S1, L1),
               llm_agents.py (ablation c)
  lm.py        Hugging Face chat wrapper shared by LM candidates (b) and LM agents (c)
  eval/        simulate.py (batch + JSONL), metrics.py, crossplay.py, approximation.py,
               qualitative.py (clue-style proxies), tuning.py (alpha/beta search),
               experiments.py (resumable cells), report.py (tables + figures)
  human_eval/  schedule.py (counterbalancing), session.py (one human-played board),
               study_log.py (JSONL events), analysis.py (per-condition metrics)
  conditions.py  speaker/listener condition registry + meaning-model loading
scripts/       run_experiments.py, tune_rsa.py, run_crossplay.py, play_demo.py,
               download_data.py/.sh, make_study_schedule.py, analyze_human_eval.py
human_eval/    app.py (Streamlit study interface)
tests/         toy semantic space, game + RSA tests, human-eval logic + headless UI tests
```

## Model

- **L0:** `P(w | c) ∝ exp(α · sim(c, w))` over unrevealed words.
- **S1 utility:** expected value of the *whole turn*: L0 guesses sequentially without
  replacement, the turn stops on the first non-team card, and each card type has a payoff
  (`Payoffs`: team +1, neutral 0, opponent −1, assassin −10). `P(c, n | key) ∝ exp(β · EV)`.
- **L1:** infers the intended target set T (|T| = n): `P(T | c) ∝ P_S1(c | T)`, with
  non-target words given the expected payoff of the publicly known remaining card mix.
- **Tractability knobs** (`RSAConfig`): candidate generator (`NeighborCandidates`),
  `top_k` branching in the turn simulation, `l1_hypothesis_words`,
  `l1_max_alternatives`. Setting them to `None` / `FixedVocabCandidates` gives exact
  inference on small boards (`SMALL_BOARD`), and `eval/approximation.py` reports TV/KL
  against it.

## Conditions

| Speaker    | Meaning | Candidates | | Listener | |
|------------|---------|------------|-|----------|-|
| `baseline` | GloVe   | neighbors (no RSA) | | `L0` | literal |
| `rsa`      | GloVe   | neighbors  | | `L1` | pragmatic |
| `a`        | SWOW    | neighbors  | | `lm` | LM guesser |
| `b`        | GloVe   | LM         | | | |
| `a+b`      | SWOW    | LM         | | | |
| `c`        | LM plays directly | — | | | |

```bash
python scripts/run_crossplay.py --speakers baseline rsa --listeners L0 L1 --n-boards 200
python scripts/run_crossplay.py --speaker-meaning glove --listener-meaning numberbatch  # mismatch
python scripts/play_demo.py --seed 3 --speaker rsa --listener L1
```

**Clue rules.** A clue must be one alphabetic word that is not, does not contain or sit
inside, and does not share a root with a board word (`game/rules.py:shares_root`, a
conservative prefix heuristic that blocks forms like "parachutic" for PARACHUTE). Candidate
clues are also limited to ~28.6k common English words (`rsa/candidates.py:common_clue_words`,
from wordfreq); without this the speaker picks rare embedding-vocabulary words such as
"acephalocheiria" that only another model could decode. Every condition uses the same clue
vocabulary.

`--lm <huggingface model>` picks the LM for conditions b, a+b, c and the `lm` guesser
(default `Qwen/Qwen2.5-1.5B-Instruct`).

## Running the full evaluation

```bash
# 1. Tune alpha/beta per meaning model on development boards (seeds 5000+)
python scripts/tune_rsa.py --meanings glove swow --n-boards 30 --alphas 10 20 40 80 --betas 1 5
# 2. Cross-play, partner mismatch, matched SWOW and exact-vs-approximate (test seeds 0+)
python scripts/run_experiments.py --groups crossplay mismatch swow-matched exact --n-boards 200
# 3. LM conditions (slow on CPU, so fewer boards)
python scripts/run_experiments.py --groups lm-crossplay --lm-boards 30
```

Design choices that keep the comparison fair:

- **Same boards everywhere.** Boards are drawn only from the 380 wordlist entries that
  GloVe, Numberbatch and SWOW all know (`results/final/boards.json` lists the 16 dropped);
  a speaker cannot see a card its model does not know, including the assassin.
- **Per-model tuning.** alpha/beta are tuned separately for GloVe and SWOW on development
  boards (seeds 5000+) and read from `results/tuning.json`.
- **Matched and mismatched guessers.** The cross-play guessers use GloVe, so SWOW
  speaker `a` is also run with SWOW guessers (`swow-matched`). In mismatched pairings the
  speaker only gives clues the guesser's model knows (`clues_limited_to_listener_vocab`),
  so mismatch measures differences in meaning rather than vocabulary coverage.
- **Paired statistics.** `summary.md` reports per-board differences in clues used
  against a reference condition, with bootstrap 95% intervals.

Results go to `results/final/`: `cells/*.json` (metrics per speaker/listener pairing, with
95% intervals and clue-style proxies), `games/*.jsonl` (every game), `summary.md` and
`metrics.csv` (tables), and `figures/`. Each cell is saved when it finishes, so re-running
a command resumes; `--report-only` rebuilds the tables and figures.

## Human evaluation

Participants are guessers. Each plays the same seeded boards, with spymaster conditions
interleaved (A B A B ...) and the board-to-condition assignment rotated across participants,
so every board is seen under every condition. Participants never see which condition gave
a clue. Guessing follows the simulator rules (at most `number` guesses per clue). After each
turn the guesser rates "Did this clue make sense?" on a 1–5 scale. The `human` condition is
for the human-human calibration rounds: a human spymaster types the clue on the same device
and hands it over.

```bash
# 1. Schedule: 5 pilot (PILOT01..) + 10 main (P01..) participants, 6 boards each
python scripts/make_study_schedule.py --conditions baseline rsa --pilot 5 --participants 10
# Human-human calibration on the same boards (same --seed-offset)
python scripts/make_study_schedule.py --conditions human --pilot 0 --participants 5 \
    --study-id calibration --out data/human_eval/calibration.json

# 2. Run the study (participants enter their ID; refreshing resumes where they left off)
streamlit run human_eval/app.py
CODENAMES_SCHEDULE=data/human_eval/calibration.json streamlit run human_eval/app.py

# 3. Analyse: same metrics as the simulator + time per guess + mean clue rating
python scripts/analyze_human_eval.py results/human_eval/main.jsonl          # pilot excluded
python scripts/analyze_human_eval.py results/human_eval/main.jsonl --include-pilot
```

Results go to a folder named after the log (`results/human_eval/main/`, or `main-pilot/` with
`--include-pilot`): `summary.md` (tables), `metrics.csv` (per condition), `games.csv` (per
board), `paired.csv` (within-participant differences from `baseline`) and `figures/`.

Logs go to `results/human_eval/<study_id>.jsonl` (git-ignored). Each event (`game_start`,
`clue`, `guess` with response time, `turn_end`, `rating`, `game_end`, `resume`) carries the
participant, board, seed, condition and pilot flag. AI clues are generated live, so the
GloVe/SWOW/LM data for the scheduled conditions must be present on the study machine.

The study matches the automated evaluation: spymasters use the per-model alpha/beta from
`results/tuning.json` (logged on each RSA clue), and boards are drawn only from the
wordlist entries GloVe, Numberbatch and SWOW all know.

## Status / TODO

- [x] Game engine, seeded boards, legality, JSONL logging, metrics
- [x] L0, S1 (expected turn value), L1, baseline agents, cross-play harness
- [x] Exact-vs-approximate divergence on small boards
- [x] Codenames wordlist in `data/wordlists/codenames.txt` (396 single-word entries)
- [x] Learned SWOW embeddings (PPMI + SVD, `meaning/swow.py:train_swow_embeddings`), used by
      conditions `a` / `a+b`; raw association strength is still available as `swow-assoc`
- [x] LM candidate generation (`rsa/candidates.py:LMCandidates`, default `Qwen/Qwen2.5-1.5B-Instruct`)
- [x] LM agents for condition c (`agents/llm_agents.py`)
- [x] Speed: `expected_turn_values_batch` scores all candidate clues at once (~17x faster
      L1 games on a GloVe-sized vocabulary)
- [x] Tune α/β per meaning model on development boards (`scripts/tune_rsa.py`)
- [x] Human-eval interface: schedules, clue-sense rating, human spymaster mode, resume, analysis
- [x] Corpus-frequency proxy (`eval/qualitative.py`, wordfreq Zipf frequency)
- [x] Full experiment runner with tables and figures (`scripts/run_experiments.py`)
