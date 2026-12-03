"""Turn an experiment directory into tables (CSV + Markdown) and figures for the report."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

SPEAKER_ORDER = ["baseline", "rsa", "a", "b", "a+b", "c"]
LISTENER_ORDER = ["L0", "L1", "lm"]
COLUMNS = ["cell", "experiment", "speaker", "listener", "speaker_meaning", "listener_meaning",
           "n_games", "win_rate", "win_rate_lo", "win_rate_hi", "clues_to_completion",
           "clues_se", "cards_per_clue", "assassin_rate", "assassin_rate_lo",
           "assassin_rate_hi", "opponent_rate", "neutral_rate", "mean_clue_number",
           "distinct_clue_ratio", "mean_zipf_frequency", "mean_target_rank", "seconds"]
SPEAKER_LABELS = {"baseline": "baseline (similarity)", "rsa": "RSA (GloVe)",
                  "a": "a: RSA + SWOW", "b": "b: RSA + LM candidates",
                  "a+b": "a+b: SWOW + LM candidates", "c": "c: LM alone"}


LOSS_CLUES = 25  # a lost game counts as the clue cap in paired comparisons


def _clues_by_seed(out_dir: Path, cell: str) -> dict[int, int]:
    path = out_dir / "games" / f"{cell}.jsonl"
    out = {}
    for line in path.read_text(encoding="utf8").splitlines():
        g = json.loads(line)
        out[g["board"]["seed"]] = g["n_clues"] if g["won"] else LOSS_CLUES
    return out


def paired_comparisons(out_dir: Path, cells: list[dict], n_boot: int = 2000) -> list[dict]:
    """Per-board difference in clues used (cell minus reference) on the boards both played.

    References: for cross-play cells, the baseline speaker with the same guesser; for
    mismatch cells, the same speaker/guesser with matched meaning models; for swow-matched
    cells, GloVe RSA with the same guesser. Negative = the
    cell needed fewer clues. The 95% interval is a bootstrap over boards.
    """
    import numpy as np

    by_name = {c["cell"]: c for c in cells}
    rows = []
    for c in cells:
        if c["experiment"] == "mismatch":
            ref = next((x for x in cells if x["experiment"] == "crossplay"
                        and x["speaker"] == c["speaker"] and x["listener"] == c["listener"]), None)
        elif c["experiment"] == "swow-matched":  # SWOW RSA vs GloVe RSA, each matched
            ref = by_name.get(f"rsa__{c['listener']}")
        elif c["speaker"] != "baseline":
            ref = by_name.get(f"baseline__{c['listener']}")
        else:
            ref = None
        if ref is None:
            continue
        a, b = _clues_by_seed(out_dir, c["cell"]), _clues_by_seed(out_dir, ref["cell"])
        seeds = sorted(set(a) & set(b))
        if not seeds:
            continue
        d = np.array([a[s] - b[s] for s in seeds], dtype=float)
        rng = np.random.default_rng(0)
        boot = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
        rows.append({"cell": c["cell"], "reference": ref["cell"], "n_boards": len(d),
                     "mean_diff": float(d.mean()), "lo": float(np.percentile(boot, 2.5)),
                     "hi": float(np.percentile(boot, 97.5)), "better": float((d < 0).mean()),
                     "worse": float((d > 0).mean())})
    return rows


def load_cells(out_dir: Path) -> list[dict]:
    cells = [json.loads(p.read_text()) for p in sorted((out_dir / "cells").glob("*.json"))]
    order = {s: i for i, s in enumerate(SPEAKER_ORDER)}
    lorder = {s: i for i, s in enumerate(LISTENER_ORDER)}
    return sorted(cells, key=lambda c: (c["experiment"], order.get(c["speaker"], 99),
                                        lorder.get(c["listener"], 99), c["cell"]))


def _fmt(x, digits=2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{digits}f}" if isinstance(x, float) else str(x)


def _ci(c: dict, key: str) -> str:
    return f"{_fmt(c[key])} [{_fmt(c[key + '_lo'])}, {_fmt(c[key + '_hi'])}]"


def markdown_tables(cells: list[dict], exact: dict | None, boards: dict | None = None,
                    paired: list[dict] | None = None) -> str:
    lines = ["# Automated evaluation results", ""]
    if boards:
        lines += [f"Boards use {boards['n_words']} wordlist entries known to every meaning model "
                  f"({', '.join(boards['board_meanings'])}); dropped: "
                  f"{', '.join(boards['dropped']) or 'none'}.", ""]
    for experiment in dict.fromkeys(c["experiment"] for c in cells):
        rows = [c for c in cells if c["experiment"] == experiment]
        lines += [f"## {experiment}", "",
                  "| speaker | listener | meanings (S/L) | games | win rate [95% CI] | "
                  "clues to win (±SE) | cards/clue | assassin [95% CI] | opponent | neutral |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for c in rows:
            lines.append(
                f"| {c['speaker']} | {c['listener']} | {c['speaker_meaning'] or 'LM'}/"
                f"{c['listener_meaning'] or 'LM'} | {c['n_games']} | {_ci(c, 'win_rate')} | "
                f"{_fmt(c['clues_to_completion'])} ± {_fmt(c['clues_se'])} | "
                f"{_fmt(c['cards_per_clue'])} | {_ci(c, 'assassin_rate')} | "
                f"{_fmt(c['opponent_rate'])} | {_fmt(c['neutral_rate'])} |")
        lines.append("")

    lines += ["## Clue style (per speaker, pooled over its listeners)", "",
              "| speaker | clues | mean clue number | distinct-clue ratio | mean Zipf frequency |",
              "|---|---|---|---|---|"]
    for s in SPEAKER_ORDER:
        rows = [c for c in cells if c["speaker"] == s and c["experiment"] != "mismatch"]
        if not rows:
            continue
        n = sum(c["n_clues"] for c in rows)
        avg = lambda k: sum(c[k] * c["n_clues"] for c in rows) / max(n, 1)  # noqa: E731
        lines.append(f"| {s} | {n} | {_fmt(avg('mean_clue_number'))} | "
                     f"{_fmt(avg('distinct_clue_ratio'))} | {_fmt(avg('mean_zipf_frequency'))} |")
    lines.append("")

    if paired:
        lines += ["## Paired comparisons (same boards)", "",
                  "Clues used by the cell minus clues used by the reference on each board "
                  f"(a loss counts as {LOSS_CLUES}); negative = fewer clues. 95% bootstrap CI.", "",
                  "| cell | reference | boards | mean difference [95% CI] | fewer clues | more clues |",
                  "|---|---|---|---|---|---|"]
        for r in paired:
            lines.append(f"| {r['cell']} | {r['reference']} | {r['n_boards']} | "
                         f"{r['mean_diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | "
                         f"{r['better']:.0%} | {r['worse']:.0%} |")
        lines.append("")

    lm_cells = [c for c in cells if any(k.endswith(("fallbacks", "invalid")) for k in c)]
    if lm_cells:
        lines += ["## LM reliability", "", "| cell | counters |", "|---|---|"]
        for c in lm_cells:
            counters = ", ".join(f"{k}={v}" for k, v in c.items()
                                 if k.endswith(("fallbacks", "invalid")))
            lines.append(f"| {c['cell']} | {counters} |")
        lines.append("")

    if exact:
        lines += ["## Exact vs approximate RSA (small boards)", "",
                  f"{exact['n_boards']} boards; exact clue vocabulary = {exact['vocab_size']} "
                  "words (frequent common words + every approximate candidate).", "",
                  f"- Speaker: the approximate clue is optimal under exact RSA on "
                  f"{exact['speaker_optimal']:.0%} of boards; mean regret "
                  f"{exact['speaker_regret']:.3f} (in expected cards, exact model).",
                  f"- Listener: same most likely target set on "
                  f"{exact['listener_same_best']:.0%} of boards.", "",
                  "| | TV distance | KL(exact ‖ approx) | exact mass pruned away |",
                  "|---|---|---|---|"]
        for role, label in (("speaker", "speaker S1 (clue)"), ("listener", "listener L1 (targets)")):
            lines.append(f"| {label} | {_fmt(exact[role + '_tv'], 3)} | "
                         f"{_fmt(exact[role + '_kl'], 3)} | {_fmt(exact[role + '_pruned_mass'], 3)} |")
        lines.append("")
    return "\n".join(lines)


def write_csv(cells: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(cells)


def make_figures(cells: list[dict], fig_dir: Path, paired: list[dict] | None = None
                 ) -> list[Path]:
    """Win rates are near 100% in the single-team variant, so the figures focus on clues
    needed to clear the board (lower is better) and on paired per-board differences."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []
    cross = [c for c in cells if c["experiment"] in ("crossplay", "lm-crossplay")]
    speakers = [s for s in SPEAKER_ORDER if any(c["speaker"] == s for c in cross)]
    listeners = [l for l in LISTENER_ORDER if any(c["listener"] == l for c in cross)]

    def save(fig, name):
        fig.tight_layout()
        written.append(fig_dir / name)
        fig.savefig(written[-1], dpi=200)
        plt.close(fig)

    # 1. Cross-play heatmap: clues to clear the board (win rate printed underneath).
    if speakers and listeners:
        grid = np.full((len(speakers), len(listeners)), np.nan)
        wins = np.full_like(grid, np.nan)
        for c in cross:
            i, j = speakers.index(c["speaker"]), listeners.index(c["listener"])
            grid[i, j], wins[i, j] = c["clues_to_completion"], c["win_rate"]
        fig, ax = plt.subplots(figsize=(1.7 * len(listeners) + 3.2, 0.65 * len(speakers) + 1.6))
        im = ax.imshow(grid, cmap="Blues_r")
        ax.set_xticks(range(len(listeners)), [f"guesser: {l}" for l in listeners])
        ax.set_yticks(range(len(speakers)), [SPEAKER_LABELS.get(s, s) for s in speakers])
        lo, hi = np.nanmin(grid), np.nanmax(grid)
        for i in range(len(speakers)):
            for j in range(len(listeners)):
                if not np.isnan(grid[i, j]):
                    dark = hi > lo and (grid[i, j] - lo) / (hi - lo) < 0.5
                    ax.text(j, i, f"{grid[i, j]:.2f}\nwin {wins[i, j]:.0%}", ha="center",
                            va="center", fontsize=8, color="white" if dark else "black")
        ax.set_title("Clues to clear the board (lower is better)")
        fig.colorbar(im, ax=ax, fraction=0.04)
        save(fig, "crossplay_clues.png")

    # 2. Clues to clear the board per speaker, one panel per guesser (±1.96 SE).
    if speakers and listeners:
        fig, axes = plt.subplots(1, len(listeners), figsize=(4 * len(listeners), 3.6),
                                 sharey=True, squeeze=False)
        for ax, l in zip(axes[0], listeners):
            rows = [next((c for c in cross if c["speaker"] == s and c["listener"] == l), None)
                    for s in speakers]
            xs = [i for i, r in enumerate(rows) if r and not math.isnan(r["clues_to_completion"])]
            ax.bar(xs, [rows[i]["clues_to_completion"] for i in xs],
                   yerr=[1.96 * rows[i]["clues_se"] for i in xs], capsize=3, color="#4C72B0")
            ax.set_xticks(range(len(speakers)), speakers)
            ax.set_title(f"guesser: {l}")
        axes[0][0].set_ylabel("clues to clear the board")
        fig.suptitle("Clues needed by spymaster condition (95% CI)")
        save(fig, "clues_by_speaker.png")

    # 3. Paired per-board differences (forest plot).
    if paired:
        fig, ax = plt.subplots(figsize=(6.5, 0.38 * len(paired) + 1.4))
        y = np.arange(len(paired))[::-1]
        means = [r["mean_diff"] for r in paired]
        ax.errorbar(means, y, xerr=[[m - r["lo"] for m, r in zip(means, paired)],
                                    [r["hi"] - m for m, r in zip(means, paired)]],
                    fmt="o", color="#4C72B0", capsize=3)
        ax.axvline(0, color="gray", lw=1, ls="--")
        ax.set_yticks(y, [f"{r['cell']}  vs  {r['reference']}" for r in paired], fontsize=8)
        ax.set_xlabel("difference in clues per board (negative = fewer clues)")
        ax.set_title("Paired per-board differences (95% bootstrap CI)")
        save(fig, "paired_differences.png")

    # 4. Partner mismatch: matched vs mismatched win rate (clues-to-win only counts wins).
    mism = [c for c in cells if c["experiment"] == "mismatch"]
    labels, matched, mismatched = [], [], []
    for c in mism:
        base = next((x for x in cross if x["speaker"] == c["speaker"]
                     and x["listener"] == c["listener"]), None)
        if base:
            labels.append(f"{c['speaker']}→{c['listener']}\n({c['listener_meaning']})")
            matched.append(base["win_rate"])
            mismatched.append(c["win_rate"])
    if labels:
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(1.7 * len(labels) + 2, 3.6))
        ax.bar(x - 0.2, matched, 0.4, label="guesser uses GloVe (matched)", color="#4C72B0")
        ax.bar(x + 0.2, mismatched, 0.4, label="guesser uses another model", color="#DD8452")
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_ylabel("win rate")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, loc="lower left")
        ax.set_title("Partner mismatch: speaker uses GloVe, guesser uses another model")
        save(fig, "mismatch_win_rate.png")
    return written


def write_report(out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    cells = load_cells(out_dir)
    exact_path = out_dir / "exact_vs_approx.json"
    exact = json.loads(exact_path.read_text()) if exact_path.exists() else None
    write_csv(cells, out_dir / "metrics.csv")
    boards_path = out_dir / "boards.json"
    boards = json.loads(boards_path.read_text()) if boards_path.exists() else None
    paired = paired_comparisons(out_dir, cells)
    (out_dir / "paired.json").write_text(json.dumps(paired, indent=2))
    md = markdown_tables(cells, exact, boards, paired)
    try:
        figs = make_figures(cells, out_dir / "figures", paired)
        md += "\n## Figures\n\n" + "\n".join(f"![]({p.relative_to(out_dir).as_posix()})"
                                             for p in figs) + "\n"
    except ImportError:
        md += "\n(Install the `analysis` extra for figures.)\n"
    (out_dir / "summary.md").write_text(md, encoding="utf8")
    return out_dir / "summary.md"
