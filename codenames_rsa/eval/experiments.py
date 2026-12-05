"""The full automated evaluation (proposal 3.1-3.2), resumable and with per-model tuning.

Each "cell" is one (speaker condition, listener condition, meanings) pairing played on the
same seeded boards. Every cell writes its games to games/<cell>.jsonl and its metrics to
cells/<cell>.json; a cell whose metrics file exists is skipped, so an interrupted run can
simply be restarted with the same command.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np

from ..agents import Guesser, Spymaster
from ..conditions import (DEFAULT_LM, LISTENER_CONDITIONS, SPEAKER_CONDITIONS,
                          MeaningRegistry, make_guesser, make_spymaster)
from ..game import Board, CardType, Clue, GameResult, GameState, TurnRecord
from ..game.state import GuessRecord
from ..meaning import EmbeddingModel, MeaningModel
from ..rsa import (FixedVocabCandidates, NeighborCandidates, PragmaticListener,
                   PragmaticSpeaker, RSAConfig)
from ..rsa.candidates import common_clue_words
from .approximation import listener_divergence, speaker_divergence
from .metrics import summarize
from .qualitative import clue_style_summary
from .simulate import run_matchup


# ---------------------------------------------------------------- configuration

def load_tuning(path: str | Path | None) -> dict[str, dict]:
    """{meaning key: {"alpha": .., "beta": ..}} from scripts/tune_rsa.py, or {}."""
    if path is None or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text())


def config_for(meaning_key: str | None, tuning: dict[str, dict],
               base: RSAConfig | None = None) -> RSAConfig:
    base = base or RSAConfig()
    t = tuning.get(meaning_key or "", {})
    return replace(base, alpha=t.get("alpha", base.alpha), beta=t.get("beta", base.beta))


def cell_name(speaker: str, listener: str, speaker_meaning: str | None = None,
              listener_meaning: str | None = None) -> str:
    s = speaker + (f"@{speaker_meaning}" if speaker_meaning else "")
    l = listener + (f"@{listener_meaning}" if listener_meaning else "")
    return f"{s}__{l}".replace("+", "plus")


def restrict_clues_to(spymaster: Spymaster, listener_model: MeaningModel) -> bool:
    """Limit a neighbor-candidate spymaster to clue words the guesser's model knows.

    Without this, a partner-mismatch run mostly measures vocabulary coverage (a GloVe
    speaker's clue missing from SWOW's ~11k words forces a random guess), not differences
    in meaning. People likewise only give clues their partner knows. Returns True if applied.
    """
    owner = getattr(spymaster, "speaker", spymaster)  # RSASpymaster wraps a PragmaticSpeaker
    cands = getattr(owner, "candidates", None)
    if not isinstance(cands, NeighborCandidates):
        return False
    base = cands.vocabulary if cands.vocabulary is not None else common_clue_words()
    cands.vocabulary = frozenset(w for w in base if w in listener_model)
    return True


def uses_lm(speaker: str, listener: str) -> bool:
    s, l = SPEAKER_CONDITIONS[speaker], LISTENER_CONDITIONS[listener]
    return s.kind == "lm" or s.candidates == "lm" or l.kind == "lm"


def _lm_counters(spymaster: Spymaster, guesser: Guesser) -> dict[str, int]:
    """How often LM components broke the rules or needed a fallback (0 = not an LM agent)."""
    out = {}
    cands = getattr(getattr(spymaster, "speaker", None), "candidates", None)
    if hasattr(cands, "n_fallbacks"):
        out["speaker_candidate_fallbacks"] = cands.n_fallbacks
    if getattr(cands, "n_unrestricted", 0):  # common-word filter left no clue (should be 0)
        out["speaker_unrestricted_fallbacks"] = cands.n_unrestricted
    for role, agent in (("speaker", spymaster), ("listener", guesser)):
        for attr in ("n_invalid", "n_fallbacks"):
            if hasattr(agent, attr):
                out[f"{role}_{attr}"] = getattr(agent, attr)
    return out


# ---------------------------------------------------------------- one cell

def run_cell(
    speaker: str,
    listener: str,
    boards: Sequence[Board],
    registry: MeaningRegistry,
    out_dir: str | Path,
    tuning: dict[str, dict] | None = None,
    speaker_meaning: str | None = None,
    listener_meaning: str | None = None,
    lm: str = DEFAULT_LM,
    experiment: str = "crossplay",
) -> dict:
    """Play one cell (or load it if already done) and return its metrics record."""
    out_dir = Path(out_dir)
    name = cell_name(speaker, listener, speaker_meaning, listener_meaning)
    metrics_path = out_dir / "cells" / f"{name}.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text())

    tuning = tuning or {}
    s_key = speaker_meaning or SPEAKER_CONDITIONS[speaker].meaning
    l_key = listener_meaning or LISTENER_CONDITIONS[listener].meaning
    spymaster = make_spymaster(speaker, registry, config_for(s_key, tuning),
                               speaker_meaning, lm=lm)
    guesser = make_guesser(listener, registry, config_for(l_key, tuning),
                           listener_meaning, lm=lm)
    restricted = (s_key is not None and l_key is not None and s_key != l_key
                  and restrict_clues_to(spymaster, registry.get(l_key)))

    games_path = out_dir / "games" / f"{name}.jsonl"
    done = load_games(games_path, {b.seed for b in boards})  # resume an interrupted cell
    todo = [b for b in boards if b.seed not in done]
    if done:
        print(f"  resuming: {len(done)} games already played, {len(todo)} to go", flush=True)
    start = time.perf_counter()
    new = run_matchup(spymaster, guesser, todo, games_path,
                      tags={"experiment": experiment, "speaker_condition": speaker,
                            "listener_condition": listener, "speaker_meaning": s_key,
                            "listener_meaning": l_key, "lm": lm})
    seconds = time.perf_counter() - start + sum(s for _, s in done.values())
    played = {b.seed: r for b, r in zip(todo, new)}
    results = [done[b.seed][0] if b.seed in done else played[b.seed] for b in boards]

    record = {
        "cell": name, "experiment": experiment, "speaker": speaker, "listener": listener,
        "speaker_meaning": s_key, "listener_meaning": l_key,
        "lm": lm if uses_lm(speaker, listener) else None,
        "seconds": round(seconds, 1),
        "clues_limited_to_listener_vocab": restricted,
        **summarize(results),
        **intervals(results),
        **clue_style_summary(results, registry.get(s_key) if s_key else None),
        **_lm_counters(spymaster, guesser),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(record, indent=2))
    return record


def game_from_dict(d: dict) -> GameResult:
    """Rebuild a GameResult from one line of a games/*.jsonl log."""
    turns = [TurnRecord(Clue(t["clue"]["word"], t["clue"]["number"]),
                        [GuessRecord(g["index"], g["word"], CardType(g["type"]))
                         for g in t["guesses"]])
             for t in d["turns"]]
    return GameResult(board=Board.from_dict(d["board"]), won=d["won"],
                      hit_assassin=d["hit_assassin"], n_clues=d["n_clues"], turns=turns)


def load_games(path: Path, seeds: set[int]) -> dict[int, tuple[GameResult, float]]:
    """Games already logged for these board seeds: {seed: (result, seconds)}.

    Lets an interrupted cell continue where it stopped (LM games take minutes each). The
    log is rewritten without lines for other seeds and without a line cut off mid-write,
    so new games can be appended safely.
    """
    if not path.exists():
        return {}
    kept, done = [], {}
    for line in path.read_text(encoding="utf8").splitlines():
        try:
            d = json.loads(line)
            seed = d["board"]["seed"]
        except (json.JSONDecodeError, KeyError):
            continue  # a line cut off when the run was interrupted
        if seed in seeds and seed not in done:
            done[seed] = (game_from_dict(d), float(d.get("seconds", 0.0)))
            kept.append(line)
    path.write_text("".join(l + "\n" for l in kept), encoding="utf8")
    return done


def intervals(results: Sequence[GameResult], z: float = 1.96) -> dict[str, float]:
    """95% Wilson intervals for win/assassin rates and a normal interval for clues."""
    n = len(results)

    def wilson(k: int) -> tuple[float, float]:
        if n == 0:
            return (float("nan"), float("nan"))
        p = k / n
        center = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return (center - half, center + half)

    won = [r.n_clues for r in results if r.won]
    se = float(np.std(won, ddof=1) / math.sqrt(len(won))) if len(won) > 1 else float("nan")
    w_lo, w_hi = wilson(sum(r.won for r in results))
    a_lo, a_hi = wilson(sum(r.hit_assassin for r in results))
    return {"win_rate_lo": w_lo, "win_rate_hi": w_hi,
            "assassin_rate_lo": a_lo, "assassin_rate_hi": a_hi, "clues_se": se}


# ---------------------------------------------------------------- exact vs approximate

def exact_vs_approximate(
    meaning: EmbeddingModel,
    boards: Sequence[Board],
    vocab_size: int = 1000,
    config: RSAConfig | None = None,
) -> dict:
    """How far the pruned RSA used in the experiments is from exact RSA, on small boards.

    "Approximate" is the experimental configuration: neighbor candidates, top-k branching,
    and L1 hypothesis/alternative pruning. "Exact" has no pruning and normalizes over a
    fixed clue vocabulary: the `vocab_size` most frequent common clue words the meaning
    model knows, plus every candidate the approximation could propose on these boards, so
    the exact support always contains the approximate one.

    Reported per role (speaker S1, listener L1, mean over boards):
      tv / kl / pruned_mass  distance between the two distributions (see `divergences`);
      speaker_regret         exact expected turn value of the exact best clue minus that of
                             the clue the approximate speaker picks (0 = just as good; ties
                             between equally good clues are common, so this is more
                             meaningful than whether the two pick the same word);
      speaker_optimal        1 if that regret is ~0;
      listener_same_best     1 if both listeners pick the same target set.
    L1 is evaluated on the clue the exact speaker gives.
    """
    approx_cfg = config or RSAConfig()
    exact_cfg = replace(approx_cfg, top_k=None, l1_hypothesis_words=None,
                        l1_max_alternatives=None)
    from wordfreq import top_n_list

    common = common_clue_words()
    vocab = [w for w in top_n_list("en", 30_000) if w in common and w in meaning][:vocab_size]
    approx_cands = NeighborCandidates(meaning)
    for board in boards:  # make the exact support a superset of the approximate one
        vocab += approx_cands.generate(list(board.words), board.words)
    exact_cands = FixedVocabCandidates(vocab)
    exact_s = PragmaticSpeaker(meaning, exact_cands, exact_cfg)
    approx_s = PragmaticSpeaker(meaning, approx_cands, approx_cfg)
    exact_l = PragmaticListener(meaning, exact_cands, exact_cfg)
    approx_l = PragmaticListener(meaning, approx_cands, approx_cfg)

    rows = []
    for board in boards:
        state = GameState(board)
        s_view, l_view = state.spymaster_view(), state.guesser_view()
        sd = speaker_divergence(exact_s, approx_s, s_view)
        exact_dist = exact_s.distribution(s_view)
        clue = exact_dist.best()
        utility = dict(zip(exact_dist.clues, exact_dist.utilities))
        regret = float(exact_dist.utilities.max() - utility[approx_s.distribution(s_view).best()])
        sd["regret"], sd["optimal"] = regret, float(regret < 1e-9)
        ld = listener_divergence(exact_l, approx_l, l_view, clue)
        ep, ap = exact_l.posterior(l_view, clue), approx_l.posterior(l_view, clue)
        ld["same_best"] = float(ep.hypotheses[int(np.argmax(ep.probs))]
                                == ap.hypotheses[int(np.argmax(ap.probs))])
        rows.append({"seed": board.seed, **{f"speaker_{k}": v for k, v in sd.items()},
                     **{f"listener_{k}": v for k, v in ld.items()}})
    means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "seed"}
    return {"n_boards": len(rows), "vocab_size": len(set(vocab)), **means, "per_board": rows}
