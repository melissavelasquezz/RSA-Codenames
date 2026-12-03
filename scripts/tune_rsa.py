"""Tune alpha (L0) and beta (S1) for each meaning model on development boards.

    python scripts/tune_rsa.py --meanings glove swow --n-boards 30

Writes results/tuning.json, which scripts/run_experiments.py reads. The development seeds
(default 5000+) must not overlap the evaluation seeds (default 0+) or the human-study
seeds (1000+).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from codenames_rsa.conditions import DATA_DIR, MeaningRegistry
from codenames_rsa.eval import make_boards
from codenames_rsa.eval.tuning import load_board_meanings, shared_wordlist, tune_alpha_beta
from codenames_rsa.game import load_wordlist


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--meanings", nargs="+", default=["glove", "swow"])
    p.add_argument("--n-boards", type=int, default=30)
    p.add_argument("--seed-offset", type=int, default=5000)
    p.add_argument("--alphas", type=float, nargs="+", default=[2, 5, 10, 20, 40])
    p.add_argument("--betas", type=float, nargs="+", default=[1, 2, 5, 10])
    p.add_argument("--wordlist", type=Path, default=DATA_DIR / "wordlists" / "codenames.txt")
    p.add_argument("--board-meanings", nargs="+", default=["glove", "numberbatch", "swow"],
                   help="boards use only words all of these models know")
    p.add_argument("--out", type=Path, default=Path("results") / "tuning.json")
    args = p.parse_args()

    registry = MeaningRegistry()
    words, dropped = shared_wordlist(load_wordlist(args.wordlist),
                                     load_board_meanings(registry, args.board_meanings))
    print(f"{len(words)} board words ({len(dropped)} not known to every model)")
    boards = make_boards(words, range(args.seed_offset, args.seed_offset + args.n_boards))
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    for key in args.meanings:
        print(f"Tuning {key} on {len(boards)} development boards")
        out[key] = tune_alpha_beta(registry.get(key), boards, args.alphas, args.betas)
        out[key]["dev_seeds"] = [args.seed_offset, args.seed_offset + args.n_boards]
        print(f"  -> alpha={out[key]['alpha']}, beta={out[key]['beta']}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))  # save after each model
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
