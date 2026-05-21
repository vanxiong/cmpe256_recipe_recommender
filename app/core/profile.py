"""User profile dataclass and (de)serialization helpers.

A profile bundles everything we know about one user of the app:
- onboarding preferences (difficulty, favorite tags, allergens)
- interaction history (saves, ratings)
- pantry / available ingredients
- session-scope state (recently_shown recipes)

Persistence is handled in `storage.py`. This module is intentionally pure data
+ helpers so it can be used by both the Streamlit UI and the CLI smoke test.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


VALID_DIFFICULTIES = ("easy", "medium", "hard")


@dataclass
class UserProfile:
    """Everything we know about a single user.

    `saved` maps recipe_id -> ISO datetime string of when it was saved.
    `ratings` maps recipe_id -> 1..5 integer rating.
    `pantry` is a set of canonical ingredient names (already resolved against
    the ingredient vocab by `ingredients.resolve()`).
    `recently_shown` is the set of recipe_ids the recommender has surfaced in
    the current session — used to prevent the refresh button from returning
    identical results.
    """

    id: int | None = None
    name: str = ""
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds"))

    difficulty_prefs: list[str] = field(default_factory=list)
    favorite_tags: list[str] = field(default_factory=list)
    allergens: list[str] = field(default_factory=list)

    saved: dict[int, str] = field(default_factory=dict)
    ratings: dict[int, int] = field(default_factory=dict)
    pantry: set[str] = field(default_factory=set)
    recently_shown: set[int] = field(default_factory=set)

    def history_size(self) -> int:
        """Number of distinct positive signals (saves + 4/5 star ratings)."""
        positives = set(self.saved.keys()) | {
            r for r, v in self.ratings.items() if v >= 4
        }
        return len(positives)

    def positive_recipe_ids(self) -> list[int]:
        """Recipes that count as positive signal for the model.

        Saves are implicit positives. Ratings need >= 4 stars; 1-2 star ratings
        are not used to pull the user embedding (they're only used as 'seen'
        masks elsewhere).
        """
        positives = set(self.saved.keys()) | {
            r for r, v in self.ratings.items() if v >= 4
        }
        return sorted(positives)

    def seen_recipe_ids(self) -> set[int]:
        """Every recipe the user has interacted with in any way."""
        return set(self.saved.keys()) | set(self.ratings.keys()) | set(self.recently_shown)

    def to_dict(self) -> dict[str, Any]:
        """Plain-Python form suitable for json.dumps."""
        return {
            "id": self.id,
            "name": self.name,
            "created_at": self.created_at,
            "difficulty_prefs": list(self.difficulty_prefs),
            "favorite_tags": list(self.favorite_tags),
            "allergens": list(self.allergens),
            "saved": {str(k): v for k, v in self.saved.items()},
            "ratings": {str(k): v for k, v in self.ratings.items()},
            "pantry": sorted(self.pantry),
            "recently_shown": sorted(self.recently_shown),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "UserProfile":
        return cls(
            id=d.get("id"),
            name=d.get("name", ""),
            created_at=d.get("created_at", datetime.utcnow().isoformat(timespec="seconds")),
            difficulty_prefs=list(d.get("difficulty_prefs") or []),
            favorite_tags=list(d.get("favorite_tags") or []),
            allergens=list(d.get("allergens") or []),
            saved={int(k): v for k, v in (d.get("saved") or {}).items()},
            ratings={int(k): int(v) for k, v in (d.get("ratings") or {}).items()},
            pantry=set(d.get("pantry") or []),
            recently_shown=set(int(x) for x in (d.get("recently_shown") or [])),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, s: str) -> "UserProfile":
        return cls.from_dict(json.loads(s))


def encode_list(xs: list[str] | None) -> str:
    """JSON-encode a list for storing in a SQLite TEXT column."""
    return json.dumps(list(xs or []))


def decode_list(s: str | None) -> list[str]:
    """Reverse of encode_list. Returns [] for None/empty/invalid."""
    if not s:
        return []
    try:
        v = json.loads(s)
    except json.JSONDecodeError:
        return []
    return list(v) if isinstance(v, list) else []
