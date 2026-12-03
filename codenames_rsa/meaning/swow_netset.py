"""Load the SWOW-EN association graph as distributed by NetSet (Telecom Paris).

    https://netset.telecom-paris.fr/pages/swow.html  (data: https://smallworldofwords.org)

The NetSet release is a directed graph over the ~11.6k SWOW cue words: `names.tsv` has one
word per line and `adjacency.tsv` has "cue_index<TAB>response_index<TAB>count" rows (0-based).
Only responses given by at least 2 people are kept, only cue words appear as responses, and
singular/plural forms are merged. We turn counts into association strengths the same way
SWOW does: count / total counted responses for that cue.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path


def has_netset_swow(directory: str | Path) -> bool:
    d = Path(directory)
    return (d / "adjacency.tsv").exists() and (d / "names.tsv").exists()


def load_netset_swow(directory: str | Path) -> dict[str, dict[str, float]]:
    """{cue: {response: strength}} from a NetSet SWOW folder (lower-cased, alphabetic only)."""
    d = Path(directory)
    names = [w.strip().lower() for w in (d / "names.tsv").read_text(encoding="utf8").splitlines()]
    counts: dict[str, dict[str, float]] = defaultdict(dict)
    with open(d / "adjacency.tsv", encoding="utf8") as f:
        for line in f:
            i, j, c = line.split("\t")
            cue, resp = names[int(i)], names[int(j)]
            if cue.isalpha() and resp.isalpha() and cue != resp:
                counts[cue][resp] = counts[cue].get(resp, 0.0) + float(c)
    return {cue: {r: c / sum(rs.values()) for r, c in rs.items()} for cue, rs in counts.items()}
