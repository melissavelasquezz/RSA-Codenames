"""Run the full automated evaluation and write tables + figures.

    # everything except the LM conditions (no GPU needed)
    python scripts/run_experiments.py --groups crossplay mismatch exact --n-boards 200

    # LM conditions (slow on CPU: use fewer boards)
    python scripts/run_experiments.py --groups lm-crossplay --lm-boards 30

    # only rebuild results/final/summary.md and figures from finished cells
    python scripts/run_experiments.py --report-only

Groups:
  crossplay     speakers baseline, rsa, a  x  listeners L0, L1          (--n-boards)
  lm-crossplay  b, a+b x L0, L1;  c x L0, lm;  rsa x lm                   (--lm-boards)
  mismatch      speakers baseline, rsa (GloVe) x L0, L1 using --mismatch-meanings
  swow-matched  speaker a (SWOW) x L0, L1 guessers that also use SWOW
  exact         exact vs approximate S1/L1 on small 9-card boards        (--small-boards)

Boards are drawn only from wordlist entries every model in --board-meanings knows (the
dropped words are listed in <out>/boards.json), so all conditions play identical boards.
Every cell is saved as soon as it finishes; re-running the same command skips finished
cells, so an interrupted run can be resumed. Cells whose data files are missing (e.g. no
SWOW download yet) are skipped with a warning.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from codenames_rsa.conditions import DATA_DIR, DEFAULT_LM, SPEAKER_CONDITIONS, MeaningRegistry
from codenames_rsa.eval import make_boards
from codenames_rsa.eval.experiments import (cell_name, config_for, exact_vs_approximate,
                                            load_tuning, run_cell)
from codenames_rsa.eval.report import write_report
from codenames_rsa.eval.tuning import load_board_meanings, shared_wordlist
from codenames_rsa.game import SMALL_BOARD, load_wordlist

GROUPS = {
    "crossplay": [(s, l) for s in ("baseline", "rsa", "a") for l in ("L0", "L1")],
    # LM generation is slow on a CPU, so this group keeps the pairings that answer the
    # research question: LM candidates inside RSA (b, a+b) with both RSA-style guessers,
    # the LM playing alone (c) with a literal and an LM guesser, and RSA clues for an LM.
    "lm-crossplay": [("b", "L0"), ("b", "L1"), ("a+b", "L0"), ("a+b", "L1"),
                     ("c", "L0"), ("c", "lm"), ("rsa", "lm")],
    "mismatch": [(s, l) for s in ("baseline", "rsa") for l in ("L0", "L1")],
    # The cross-play guessers use GloVe, so condition a (SWOW speaker) is mismatched there;
    # this group gives it guessers that share its SWOW meaning model.
    "swow-matched": [("a", "L0"), ("a", "L1")],
}


def available(registry: MeaningRegistry, key: str | None) -> bool:
    if key is None:
        return True
    try:
        registry.get(key)
        return True
    except FileNotFoundError as e:
        print(f"  ! skipping: meaning model {key!r} unavailable ({e.filename})")
        return False


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--groups", nargs="+", default=["crossplay", "mismatch", "exact"],
                   choices=[*GROUPS, "exact"])
    p.add_argument("--n-boards", type=int, default=200)
    p.add_argument("--lm-boards", type=int, default=30)
    p.add_argument("--small-boards", type=int, default=50)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--mismatch-meanings", nargs="+", default=["numberbatch", "swow"],
                   help="listener meaning models for the mismatch group (speaker uses GloVe)")
    p.add_argument("--vocab-size", type=int, default=1000,
                   help="clue vocabulary for exact RSA in the exact group")
    p.add_argument("--tuning", type=Path, default=Path("results") / "tuning.json")
    p.add_argument("--lm", default=DEFAULT_LM)
    p.add_argument("--wordlist", type=Path, default=DATA_DIR / "wordlists" / "codenames.txt")
    p.add_argument("--board-meanings", nargs="+", default=["glove", "numberbatch", "swow"],
                   help="boards use only words all of these models know")
    p.add_argument("--out", type=Path, default=Path("results") / "final")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--only", nargs="+", default=None, metavar="CELL",
                   help="run only these cells, e.g. b__L0 aplusb__L0 c__lm (names as in cells/)")
    args = p.parse_args()

    if not args.report_only:
        run(args)
    print(f"Wrote {write_report(args.out)}")


def run(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    registry = MeaningRegistry()
    words, dropped = shared_wordlist(load_wordlist(args.wordlist),
                                     load_board_meanings(registry, args.board_meanings))
    boards_info = {"n_words": len(words), "dropped": dropped,
                   "board_meanings": args.board_meanings}
    info_path = args.out / "boards.json"
    if info_path.exists() and json.loads(info_path.read_text())["n_words"] != len(words):
        raise SystemExit(f"{info_path} was made with a different board vocabulary; "
                         "use a new --out to avoid mixing boards")
    info_path.write_text(json.dumps(boards_info, indent=2))
    print(f"{len(words)} board words; dropped (unknown to some model): {', '.join(dropped)}")
    tuning = load_tuning(args.tuning)
    print(f"Tuning: {json.dumps({k: {'alpha': v['alpha'], 'beta': v['beta']} for k, v in tuning.items()}) if tuning else 'none (defaults)'}")

    for group in args.groups:
        if group == "exact":
            path = args.out / "exact_vs_approx.json"
            if path.exists() or not available(registry, "glove"):
                continue
            print(f"[exact] {args.small_boards} small boards, vocab {args.vocab_size}")
            boards = make_boards(words, range(args.seed_offset, args.seed_offset + args.small_boards),
                                 SMALL_BOARD)
            start = time.perf_counter()
            result = exact_vs_approximate(registry.get("glove"), boards, args.vocab_size,
                                          config_for("glove", tuning))
            result["seconds"] = round(time.perf_counter() - start, 1)
            path.write_text(json.dumps(result, indent=2))
            print(f"  S1 TV={result['speaker_tv']:.3f}  L1 TV={result['listener_tv']:.3f}")
            continue

        n = args.lm_boards if group == "lm-crossplay" else args.n_boards
        boards = make_boards(words, range(args.seed_offset, args.seed_offset + n))
        listener_meanings = {"mismatch": args.mismatch_meanings,
                             "swow-matched": ["swow"]}.get(group, [None])
        for lm_key in listener_meanings:
            if not available(registry, lm_key):
                continue
            for speaker, listener in GROUPS[group]:
                s_key = "glove" if group == "mismatch" else None
                if not available(registry, s_key or SPEAKER_CONDITIONS[speaker].meaning):
                    continue
                name = cell_name(speaker, listener, s_key, lm_key)
                if args.only and name not in args.only:
                    continue
                print(f"[{group}] {name} on {n} boards ...", flush=True)
                rec = run_cell(speaker, listener, boards, registry, args.out, tuning,
                               speaker_meaning=s_key, listener_meaning=lm_key, lm=args.lm,
                               experiment=group)
                print(f"  win={rec['win_rate']:.2f} assassin={rec['assassin_rate']:.2f} "
                      f"clues={rec['clues_to_completion']:.2f} ({rec['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
