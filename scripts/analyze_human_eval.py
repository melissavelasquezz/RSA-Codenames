"""Summarize a human-study log by spymaster condition.

    python scripts/analyze_human_eval.py results/human_eval/main.jsonl
    python scripts/analyze_human_eval.py results/human_eval/main.jsonl --include-pilot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from codenames_rsa.human_eval import blocks_from_events, load_events, summarize_by_condition


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--include-pilot", action="store_true")
    p.add_argument("--include-unfinished", action="store_true",
                   help="also count boards the participant did not finish")
    p.add_argument("--out", type=Path, default=None, help="write the summary as JSON")
    args = p.parse_args()

    records = blocks_from_events(load_events(args.log))
    summary = summarize_by_condition(records, include_pilot=args.include_pilot,
                                     finished_only=not args.include_unfinished)
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
