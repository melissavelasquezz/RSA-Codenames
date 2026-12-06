"""Create the counterbalanced human-study schedule read by human_eval/app.py.

    # pilot (5) + main study (10), two AI spymaster conditions, 6 boards each
    python scripts/make_study_schedule.py --conditions baseline rsa --pilot 5 --participants 10

    # human-human calibration rounds on the same boards
    python scripts/make_study_schedule.py --conditions human --participants 5 \
        --study-id calibration --out data/human_eval/calibration.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from codenames_rsa.conditions import SPEAKER_CONDITIONS
from codenames_rsa.human_eval import HUMAN, make_schedule


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--study-id", default="main")
    p.add_argument("--conditions", nargs="+", default=["baseline", "rsa"],
                   choices=[*SPEAKER_CONDITIONS, HUMAN])
    p.add_argument("--participants", type=int, default=10)
    p.add_argument("--pilot", type=int, default=5)
    p.add_argument("--boards", type=int, default=6,
                   help="boards per participant (a multiple of the number of conditions)")
    p.add_argument("--seed-offset", type=int, default=1000,
                   help="board seeds; keep disjoint from the automated-evaluation seeds")
    p.add_argument("--max-clues", type=int, default=12)
    p.add_argument("--wordlist", default="data/wordlists/codenames.txt")
    p.add_argument("--out", type=Path, default=Path("data/human_eval/schedule.json"))
    args = p.parse_args()

    schedule = make_schedule(
        study_id=args.study_id, conditions=args.conditions, n_participants=args.participants,
        n_boards=args.boards, wordlist=args.wordlist, n_pilot=args.pilot,
        seed_offset=args.seed_offset, max_clues=args.max_clues)
    schedule.save(args.out)
    print(f"Wrote {len(schedule.participants)} participants to {args.out}")


if __name__ == "__main__":
    main()
