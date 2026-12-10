"""Turn study log into tables (Markdown + CSV) and figures."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from ..eval.experiments import intervals
from ..eval.metrics import summarize
from ..eval.report import _ci, _fmt
from .analysis import BlockRecord, summarize_by_condition

CONDITION_ORDER = ["baseline", "rsa", "a", "b", "a+b", "c", "human"]
REFERENCE = "baseline"


def _order(conditions: Iterable[str]) -> list[str]:
    rank = {c: i for i, c in enumerate(CONDITION_ORDER)}
    return sorted(set(conditions), key=lambda c: (rank.get(c, len(rank)), c))


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else float("nan")


def _bootstrap(values: Sequence[float], n_boot: int = 2000) -> tuple[float, float]:
    """95% interval for the mean, resampling whole participants."""
    if len(values) < 2:
        return float("nan"), float("nan")
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(0)
    boot = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _clues(r: BlockRecord) -> int:
    """Clues used; a lost board counts as the clue cap, as in the automated comparisons."""
    return r.result.n_clues if r.result.won else r.max_clues


# (name, label, one participant's boards in one condition -> score)
MEASURES: list[tuple[str, str, Callable[[list[BlockRecord]], float]]] = [
    ("clues", "clues per board (loss = cap)", lambda rs: _mean([_clues(r) for r in rs])),
    ("win_rate", "win rate", lambda rs: _mean([r.result.won for r in rs])),
    ("cards_per_clue", "cards per clue",
     lambda rs: summarize([r.result for r in rs])["cards_per_clue"]),
    ("rating", "clue rating (1-5)", lambda rs: _mean([s for r in rs for s in r.ratings])),
]


def participant_scores(records: Iterable[BlockRecord]) -> dict[str, dict[str, dict[str, float]]]:
    """{condition: {participant: {measure: score}}}"""
    groups: dict[tuple[str, str], list[BlockRecord]] = defaultdict(list)
    for r in records:
        groups[r.condition, r.participant].append(r)
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for (condition, pid), rs in sorted(groups.items()):
        out[condition][pid] = {name: f(rs) for name, _, f in MEASURES}
    return out


def condition_rows(records: list[BlockRecord]) -> list[dict]:
    summary = summarize_by_condition(records, include_pilot=True, finished_only=False)
    scores = participant_scores(records)
    rows = []
    for c in _order(summary):
        ratings = [s["rating"] for s in scores[c].values() if not np.isnan(s["rating"])]
        lo, hi = _bootstrap(ratings)
        rows.append({"condition": c, **summary[c],
                     **intervals([r.result for r in records if r.condition == c]),
                     "mean_rating_lo": lo, "mean_rating_hi": hi})
    return rows


def paired_rows(records: list[BlockRecord]) -> list[dict]:
    """Within-participant differences from the baseline condition."""
    scores = participant_scores(records)
    rows = []
    for c in _order(scores):
        pids = sorted(set(scores[c]) & set(scores.get(REFERENCE, {})))
        if c == REFERENCE or not pids:
            continue
        for name, label, _ in MEASURES:
            d = [scores[c][p][name] - scores[REFERENCE][p][name] for p in pids]
            d = [x for x in d if not np.isnan(x)]
            lo, hi = _bootstrap(d)
            rows.append({"condition": c, "reference": REFERENCE, "measure": label,
                         "n_participants": len(d), "mean_diff": _mean(d), "lo": lo, "hi": hi})
    return rows


def game_rows(records: list[BlockRecord]) -> list[dict]:
    return [{"participant": r.participant, "pilot": r.pilot, "block": r.block,
             "seed": r.result.board.seed, "condition": r.condition, "finished": r.finished,
             "won": r.result.won, "hit_assassin": r.result.hit_assassin,
             "n_clues": r.result.n_clues,
             "cards_per_clue": summarize([r.result])["cards_per_clue"],
             "mean_rating": _mean(r.ratings),
             "median_rt": float(np.median(r.rts)) if r.rts else float("nan")}
            for r in records]


def _cell(rs: list[BlockRecord]) -> str:
    if not rs:
        return "–"
    return (f"{sum(r.result.won for r in rs)}/{len(rs)} won, "
            f"{_fmt(_mean([_clues(r) for r in rs]), 1)} clues, "
            f"rating {_fmt(_mean([s for r in rs for s in r.ratings]), 1)}")


def _breakdown(records: list[BlockRecord], title: str, key: Callable) -> list[str]:
    conditions = _order(r.condition for r in records)
    lines = [f"## By {title}", "", f"| {title} | " + " | ".join(conditions) + " |",
             "|---" * (len(conditions) + 1) + "|"]
    for k in sorted({key(r) for r in records}):
        cells = [_cell([r for r in records if key(r) == k and r.condition == c])
                 for c in conditions]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return [*lines, ""]


def markdown(records: list[BlockRecord], rows: list[dict], paired: list[dict], source: str,
             notes: Sequence[str] = ()) -> str:
    caps = "/".join(str(c) for c in sorted({r.max_clues for r in records}))
    n = len({r.participant for r in records})
    lines = ["# Human evaluation results", "",
             f"Source: `{source}`. {n} participants, {len(records)} boards.", ""]
    for note in notes:
        lines += [f"> **{note}**", ""]
    lines += ["## By condition", "",
              "| condition | participants | games | win rate [95% CI] | clues to win (±SE) | "
              "cards/clue | assassin [95% CI] | opponent | neutral | rating [95% CI] | "
              "median s/guess |", "|---" * 11 + "|"]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['n_participants']} | {r['n_games']} | "
            f"{_ci(r, 'win_rate')} | {_fmt(r['clues_to_completion'])} ± {_fmt(r['clues_se'])} | "
            f"{_fmt(r['cards_per_clue'])} | {_ci(r, 'assassin_rate')} | "
            f"{_fmt(r['opponent_rate'])} | {_fmt(r['neutral_rate'])} | "
            f"{_ci(r, 'mean_rating')} | {_fmt(r['median_rt'])} |")
    lines += ["", "Clues to win counts won boards only. Win and assassin intervals are Wilson "
              "and treat games as independent; the rating interval is a bootstrap over "
              "participants.", ""]
    if paired:
        lines += ["## Paired comparisons (within participant)", "",
                  "Each participant's average in the condition minus their average in the "
                  f"reference. 95% bootstrap CI over participants; a lost board counts as the "
                  f"clue cap ({caps}).", "",
                  "| condition | reference | measure | participants | mean difference [95% CI] |",
                  "|---|---|---|---|---|"]
        for r in paired:
            lines.append(f"| {r['condition']} | {r['reference']} | {r['measure']} | "
                         f"{r['n_participants']} | {r['mean_diff']:+.2f} "
                         f"[{r['lo']:+.2f}, {r['hi']:+.2f}] |")
        lines.append("")
    lines += _breakdown(records, "participant", lambda r: r.participant)
    lines += _breakdown(records, "board", lambda r: r.result.board.seed)
    lines += [f"In the two tables above a lost board counts as the clue cap ({caps}).", ""]
    return "\n".join(lines)


def make_figures(records: list[BlockRecord], rows: list[dict], fig_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    conditions = [r["condition"] for r in rows]
    x = np.arange(len(conditions))
    written = []

    def save(fig, name):
        fig.tight_layout()
        written.append(fig_dir / name)
        fig.savefig(written[-1], dpi=200)
        plt.close(fig)

    # 1. Board outcomes per condition.
    fig, ax = plt.subplots(figsize=(1.5 * len(conditions) + 3, 3.6))
    bottom = np.zeros(len(conditions))
    for label, color, test in (
            ("won", "#4C72B0", lambda g: g.won),
            ("out of clues", "#CCCCCC", lambda g: not g.won and not g.hit_assassin),
            ("hit assassin", "#333333", lambda g: g.hit_assassin)):
        share = np.array([_mean([test(r.result) for r in records if r.condition == c])
                          for c in conditions])
        ax.bar(x, share, 0.6, bottom=bottom, label=label, color=color)
        bottom += share
    ax.set_xticks(x, conditions)
    ax.set_ylabel("share of boards")
    ax.set_title("Board outcomes by spymaster")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "outcomes.png")

    # 2. One line per participant across conditions, for each measure.
    scores = participant_scores(records)
    shown = [m for m in MEASURES if m[0] != "win_rate"]
    fig, axes = plt.subplots(1, len(shown), figsize=(3.4 * len(shown), 3.6), squeeze=False)
    for ax, (name, label, _) in zip(axes[0], shown):
        for pid in sorted({r.participant for r in records}):
            ys = [scores[c].get(pid, {}).get(name, float("nan")) for c in conditions]
            ax.plot(x, ys, "o-", color="#AAAAAA", lw=1, ms=4)
        means = [np.nanmean([s[name] for s in scores[c].values()]) for c in conditions]
        ax.plot(x, means, "o-" if len(x) > 1 else "o", color="#4C72B0", lw=2.5, ms=7)
        ax.set_xticks(x, conditions)
        ax.set_xlim(-0.5, len(conditions) - 0.5)
        ax.set_title(label, fontsize=10)
    fig.suptitle("Each participant (gray) and the mean (blue)")
    save(fig, "by_participant.png")

    # 3. Ratings distribution.
    fig, ax = plt.subplots(figsize=(6, 3.4))
    width = 0.8 / len(conditions)
    for i, c in enumerate(conditions):
        ratings = [s for r in records if r.condition == c for s in r.ratings]
        share = [ratings.count(k) / max(len(ratings), 1) for k in range(1, 6)]
        ax.bar(np.arange(1, 6) + (i - (len(conditions) - 1) / 2) * width, share, width,
               label=c, color=f"C{i}")
    ax.set_xlabel("Did this clue make sense? (1-5)")
    ax.set_ylabel("share of clues")
    ax.set_title("Clue ratings by spymaster")
    ax.legend(fontsize=8)
    save(fig, "ratings.png")
    return written


def _write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_human_report(records: Iterable[BlockRecord], out_dir: str | Path, source: str,
                       include_pilot: bool = False, finished_only: bool = True,
                       notes: Sequence[str] = ()) -> Path:
    """Write summary.md, metrics.csv, games.csv, paired.csv and figures/ to `out_dir`."""
    records = [r for r in records
               if (include_pilot or not r.pilot) and (r.finished or not finished_only)]
    if not records:
        raise ValueError(f"No games to analyse in {source} (pilot and unfinished boards are "
                         "left out by default)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, paired = condition_rows(records), paired_rows(records)
    _write_csv(rows, out_dir / "metrics.csv")
    _write_csv(game_rows(records), out_dir / "games.csv")
    if paired:
        _write_csv(paired, out_dir / "paired.csv")
    else:
        (out_dir / "paired.csv").unlink(missing_ok=True)  # left over from an earlier run
    md = markdown(records, rows, paired, source, notes)
    try:
        figs = make_figures(records, rows, out_dir / "figures")
        md += "\n## Figures\n\n" + "\n".join(f"![]({p.relative_to(out_dir).as_posix()})"
                                             for p in figs) + "\n"
    except ImportError:
        md += "\n(Install the `analysis` extra for figures.)\n"
    (out_dir / "summary.md").write_text(md, encoding="utf8")
    return out_dir / "summary.md"
