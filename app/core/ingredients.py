"""Fuzzy-match user free-text against the canonical ingredient vocabulary.

The vocab comes from `artifacts/ingredient_vocab.csv` (~15k entries with
recipe-frequency counts). The recommender's `must_have_ingredients` /
`exclude_ingredients` keys are exact matches against canonical names, so we
need to resolve user typos and shorthand ("evoo" -> "olive oil") before
storing pantry entries or passing them to the recommender.

`rapidfuzz.process.extractOne` with WRatio scoring strikes a good balance
between substring match and token overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process


@dataclass
class ResolvedIngredient:
    """A single fuzzy-match result."""

    query: str             # exactly what the user typed
    canonical: str         # the matched ingredient name from the vocab
    score: float           # 0..100 (rapidfuzz scale)
    accepted: bool         # score >= threshold

    @property
    def is_strong_match(self) -> bool:
        return self.score >= 85


class IngredientResolver:
    """Loads the ingredient vocab once and resolves free-text queries against it.

    The vocab is ranked by recipe frequency, so when there are multiple equally
    fuzzy candidates rapidfuzz will pick whichever appears first — we feed it
    in frequency order so common ingredients win ties naturally.
    """

    def __init__(self, vocab_csv: Path | str, top_n: int | None = None,
                 score_threshold: float = 75.0):
        self.score_threshold = float(score_threshold)
        df = pd.read_csv(vocab_csv)
        df = df.sort_values("recipe_freq", ascending=False)
        if top_n is not None:
            df = df.head(top_n)
        df["ingredient"] = df["ingredient"].astype(str).str.lower().str.strip()
        df = df[df["ingredient"].str.len() > 0].drop_duplicates(subset=["ingredient"])
        df = df.reset_index(drop=True)

        self.full_df = df
        self.choices: list[str] = df["ingredient"].tolist()
        # Top-N for the quick-pick UI (most common ingredients).
        self.popular: list[str] = df.head(200)["ingredient"].tolist()

    def __len__(self) -> int:
        return len(self.choices)

    def resolve(self, query: str) -> ResolvedIngredient:
        """Return the single best match for `query`.

        `accepted` is True iff the score meets `score_threshold`. The UI
        should still show the matched name so the user can confirm/reject.
        """
        q = (query or "").strip().lower()
        if not q:
            return ResolvedIngredient(query=query or "", canonical="", score=0.0, accepted=False)

        # Fast path: exact match in vocab.
        if q in self.choices:
            return ResolvedIngredient(query=query, canonical=q, score=100.0, accepted=True)

        match = process.extractOne(q, self.choices, scorer=fuzz.WRatio)
        if match is None:
            return ResolvedIngredient(query=query, canonical="", score=0.0, accepted=False)

        canonical, score, _idx = match
        return ResolvedIngredient(
            query=query,
            canonical=canonical,
            score=float(score),
            accepted=float(score) >= self.score_threshold,
        )

    def resolve_many(self, queries: list[str]) -> list[ResolvedIngredient]:
        return [self.resolve(q) for q in queries]

    def suggestions(self, query: str, limit: int = 5) -> list[tuple[str, float]]:
        """Top-N suggestions for autocomplete-style UIs."""
        q = (query or "").strip().lower()
        if not q:
            return []
        results = process.extract(q, self.choices, scorer=fuzz.WRatio, limit=limit)
        return [(canon, float(s)) for canon, s, _ in results]
