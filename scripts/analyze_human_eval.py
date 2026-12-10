"""Write the results of a human-study log, grouped by spymaster condition.

    python scripts/analyze_human_eval.py results/human_eval/main.jsonl
    python scripts/analyze_human_eval.py results/human_eval/main.jsonl --include-pilot

Output goes to a folder named after the log (here results/human_eval/main/, or main-pilot/
with --include-pilot): summary.md, metrics.csv, games.csv, paired.csv and figures/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from codenames_rsa.human_eval import blocks_from_events, load_events
from codenames_rsa.human_eval.report import write_human_report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--include-pilot", action="store_true")
    p.add_argument("--include-unfinished", action="store_true",
                   help="also count boards the participant did not finish")
    p.add_argument("--out", type=Path, default=None, help="output folder")
    args = p.parse_args()
    if not args.log.exists():
        p.error(f"no such log: {args.log}")

    events = load_events(args.log)
    name = (args.log.stem + ("-pilot" if args.include_pilot else "")
            + ("-unfinished" if args.include_unfinished else ""))
    try:
        path = write_human_report(blocks_from_events(events), args.out or args.log.parent / name,
                                  str(args.log), args.include_pilot,
                                  not args.include_unfinished)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
