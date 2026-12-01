"""Candidate clue generation: prunes the clue space the speaker (and L1) normalize over."""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Collection, Iterable, Sequence

from ..game import is_legal_clue
from ..lm import TextGenerator, get_generator, parse_word_list
from ..meaning import MeaningModel


@lru_cache(maxsize=4)
def common_clue_words(n: int = 30_000) -> frozenset[str]:
    """English words a person could plausibly give as a clue: the `n` most frequent words
    in wordfreq, keeping alphabetic ASCII words of 3+ letters (~28.6k words for n=30k).

    Embedding vocabularies contain hundreds of thousands of rare words, misspellings and
    derived forms ("acephalocheiria", "parachutic"). Without this filter the speaker picks
    them because they sit closest to one board word, which a model guesser with the same
    embedding decodes but a person never would. All conditions share this vocabulary, so
    meaning models are compared on the same clue lexicon.
    """
    from wordfreq import top_n_list

    return frozenset(w for w in top_n_list("en", n)
                     if w.isascii() and w.isalpha() and len(w) >= 3)


def resolve_vocabulary(vocabulary: str | Collection[str] | None) -> Collection[str] | None:
    """"common" -> `common_clue_words()`; None -> unrestricted; otherwise the given words."""
    if isinstance(vocabulary, str):
        if vocabulary != "common":
            raise ValueError(f"unknown vocabulary {vocabulary!r}")
        return common_clue_words()
    return None if vocabulary is None else frozenset(vocabulary)


class CandidateGenerator(ABC):
    @abstractmethod
    def generate(self, seed_words: Sequence[str], board_words: Sequence[str]) -> list[str]:
        """Legal candidate clues related to `seed_words`.

        The spymaster seeds with its remaining team words; L1 (which cannot see the key)
        seeds with every unrevealed word.
        """


class NeighborCandidates(CandidateGenerator):
    """Union of each seed word's k nearest neighbors in a meaning model, restricted to a clue
    vocabulary (default: `common_clue_words`). Neighbors outside the vocabulary are skipped,
    searching up to `search_factor * k` neighbors deep to find k that are in it. If no legal
    in-vocabulary clue exists at all (only on toy or synthetic vocabularies), the
    unrestricted neighbors are used instead and `n_unrestricted` is incremented.
    """

    def __init__(self, meaning: MeaningModel, k_per_word: int = 50,
                 vocabulary: str | Collection[str] | None = "common", search_factor: int = 10):
        self.meaning = meaning
        self.k_per_word = k_per_word
        self.vocabulary = resolve_vocabulary(vocabulary)
        self.search_factor = search_factor
        self.n_unrestricted = 0

    def _neighbors(self, word: str, vocabulary: Collection[str] | None) -> list[str]:
        if vocabulary is None:
            return self.meaning.nearest(word, self.k_per_word)
        near = self.meaning.nearest(word, self.k_per_word * self.search_factor)
        return [c for c in near if c in vocabulary][: self.k_per_word]

    def _generate(self, seed_words, board_words, vocabulary) -> list[str]:
        seen: dict[str, None] = {}
        for w in seed_words:
            if w in self.meaning:
                for c in self._neighbors(w, vocabulary):
                    seen.setdefault(c, None)
        return [c for c in seen if is_legal_clue(c, board_words)]

    def generate(self, seed_words: Sequence[str], board_words: Sequence[str]) -> list[str]:
        clues = self._generate(seed_words, board_words, self.vocabulary)
        if not clues and self.vocabulary is not None:
            self.n_unrestricted += 1
            clues = self._generate(seed_words, board_words, None)
        return clues


class FixedVocabCandidates(CandidateGenerator):
    """Every legal word from a fixed vocabulary. Used for exact inference on small boards."""

    def __init__(self, vocab: Iterable[str]):
        self.vocab = list(dict.fromkeys(vocab))

    def generate(self, seed_words: Sequence[str], board_words: Sequence[str]) -> list[str]:
        return [c for c in self.vocab if is_legal_clue(c, board_words)]


LM_CANDIDATE_PROMPT = """You are the spymaster in the word game Codenames.
Words on the board: {board}
Your target words: {seeds}

Suggest {n} different clues. Each clue is a SINGLE word (not a phrase or a definition) that \
relates to one or more of the target words, ideally several at once. A clue must not be, \
contain, or be part of any board word.

Example. Target words: apple, banana, cherry
Clues: fruit, orchard, pie, smoothie, tree, sweet, ripe, peel, juice, dessert

Reply with only the clues, separated by commas, on one line."""


class LMCandidates(CandidateGenerator):
    """Ablation (b): a language model proposes clues; RSA still scores them.

    The LM is prompted with the seed words and the board, its reply is parsed into single
    words, and those are filtered to legal clues the meaning model knows (RSA can only
    score those). Replies are cached per (seeds, board), since the speaker and L1 ask for
    candidates many times on the same board and generation is the slow part.

    If no proposal survives filtering, falls back to `NeighborCandidates` so the game can
    continue; `n_fallbacks` counts how often that happens so it can be reported.
    """

    def __init__(self, meaning: MeaningModel, model: str | TextGenerator,
                 n_candidates: int = 50,
                 vocabulary: str | Collection[str] | None = "common"):
        self.meaning = meaning
        self.model = model
        self.n_candidates = n_candidates
        self.vocabulary = resolve_vocabulary(vocabulary)
        self.n_fallbacks = 0
        self._cache: dict[tuple, list[str]] = {}
        self._fallback = NeighborCandidates(meaning, vocabulary=self.vocabulary)

    def prompt(self, seed_words: Sequence[str], board_words: Sequence[str]) -> str:
        return LM_CANDIDATE_PROMPT.format(
            board=", ".join(board_words), seeds=", ".join(seed_words), n=self.n_candidates)

    def generate(self, seed_words: Sequence[str], board_words: Sequence[str]) -> list[str]:
        key = (tuple(seed_words), tuple(board_words))
        if key not in self._cache:
            reply = get_generator(self.model)(self.prompt(seed_words, board_words))
            clues = [c for c in parse_word_list(reply)
                     if c in self.meaning and is_legal_clue(c, board_words)
                     and (self.vocabulary is None or c in self.vocabulary)]
            if not clues:
                self.n_fallbacks += 1
                clues = self._fallback.generate(seed_words, board_words)
            self._cache[key] = clues[: self.n_candidates]
        return list(self._cache[key])
