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


def markdown_tables(cells: list[dict], exact: dict | None) -> str:
    lines = ["# Automated evaluation results", ""]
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
                  "| | same top choice | TV distance | KL(exact ‖ approx) | exact mass pruned away |",
                  "|---|---|---|---|---|"]
        for role, label in (("speaker", "speaker S1 (clue)"), ("listener", "listener L1 (targets)")):
            lines.append(f"| {label} | {_fmt(exact[role + '_same_best'], 2)} | "
                         f"{_fmt(exact[role + '_tv'], 3)} | {_fmt(exact[role + '_kl'], 3)} | "
                         f"{_fmt(exact[role + '_pruned_mass'], 3)} |")
        lines.append("")
    return "\n".join(lines)


def write_csv(cells: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(cells)


def make_figures(cells: list[dict], fig_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []
    cross = [c for c in cells if c["experiment"] in ("crossplay", "lm-crossplay")]

    # 1. Cross-play heatmap of win rate.
    speakers = [s for s in SPEAKER_ORDER if any(c["speaker"] == s for c in cross)]
    listeners = [l for l in LISTENER_ORDER if any(c["listener"] == l for c in cross)]
    if speakers and listeners:
        grid = np.full((len(speakers), len(listeners)), np.nan)
        for c in cross:
            grid[speakers.index(c["speaker"]), listeners.index(c["listener"])] = c["win_rate"]
        fig, ax = plt.subplots(figsize=(1.6 * len(listeners) + 3, 0.6 * len(speakers) + 1.5))
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(listeners)), listeners)
        ax.set_yticks(range(len(speakers)), [SPEAKER_LABELS.get(s, s) for s in speakers])
        ax.set_xlabel("guesser (listener)")
        for i in range(len(speakers)):
            for j in range(len(listeners)):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                            color="white" if grid[i, j] > 0.6 else "black")
        ax.set_title("Win rate, cross-play")
        fig.colorbar(im, ax=ax, fraction=0.04)
        fig.tight_layout()
        written.append(fig_dir / "crossplay_win_rate.png")
        fig.savefig(written[-1], dpi=200)
        plt.close(fig)

    # 2. Win rate and assassin rate per speaker, one panel per listener.
    for metric, title in (("win_rate", "Win rate"), ("assassin_rate", "Assassin rate")):
        fig, axes = plt.subplots(1, len(listeners), figsize=(4 * len(listeners), 3.5),
                                 sharey=True, squeeze=False)
        for ax, l in zip(axes[0], listeners):
            rows = [next((c for c in cross if c["speaker"] == s and c["listener"] == l), None)
                    for s in speakers]
            xs = [i for i, r in enumerate(rows) if r]
            vals = [rows[i][metric] for i in xs]
            err = [[rows[i][metric] - rows[i][metric + "_lo"] for i in xs],
                   [rows[i][metric + "_hi"] - rows[i][metric] for i in xs]]
            ax.bar(xs, vals, yerr=err, capsize=3, color="#4C72B0")
            ax.set_xticks(range(len(speakers)), speakers)
            ax.set_title(f"guesser: {l}")
            ax.set_ylim(0, 1)
        axes[0][0].set_ylabel(title + " (95% CI)")
        fig.suptitle(f"{title} by spymaster condition")
        fig.tight_layout()
        written.append(fig_dir / f"{metric}_by_speaker.png")
        fig.savefig(written[-1], dpi=200)
        plt.close(fig)

    # 3. Partner mismatch: matched vs mismatched win rate.
    mism = [c for c in cells if c["experiment"] == "mismatch"]
    if mism:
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
            fig, ax = plt.subplots(figsize=(1.8 * len(labels) + 2, 3.5))
            ax.bar(x - 0.2, matched, 0.4, label="same meaning model", color="#4C72B0")
            ax.bar(x + 0.2, mismatched, 0.4, label="listener uses another model",
                   color="#DD8452")
            ax.set_xticks(x, labels)
            ax.set_ylabel("Win rate")
            ax.set_ylim(0, 1)
            ax.legend(fontsize=8)
            ax.set_title("Partner mismatch")
            fig.tight_layout()
            written.append(fig_dir / "mismatch_win_rate.png")
            fig.savefig(written[-1], dpi=200)
            plt.close(fig)
    return written


def write_report(out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    cells = load_cells(out_dir)
    exact_path = out_dir / "exact_vs_approx.json"
    exact = json.loads(exact_path.read_text()) if exact_path.exists() else None
    write_csv(cells, out_dir / "metrics.csv")
    md = markdown_tables(cells, exact)
    try:
        figs = make_figures(cells, out_dir / "figures")
        md += "\n## Figures\n\n" + "\n".join(f"![]({p.relative_to(out_dir).as_posix()})"
                                             for p in figs) + "\n"
    except ImportError:
        md += "\n(Install the `analysis` extra for figures.)\n"
    (out_dir / "summary.md").write_text(md, encoding="utf8")
    return out_dir / "summary.md"
