"""SQLite persistence layer for user profiles.

One database file, five tables: profiles, saves, ratings, pantry, recently_shown.

`Storage` is the only thing that touches `sqlite3` directly. The Streamlit
pages and the recommender talk to it via the typed methods exposed here, all
of which return / accept `UserProfile` instances or primitive values.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable

from .profile import UserProfile, decode_list, encode_list


SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    name             TEXT UNIQUE NOT NULL,
    created_at       TEXT NOT NULL,
    difficulty_prefs TEXT NOT NULL DEFAULT '[]',
    favorite_tags    TEXT NOT NULL DEFAULT '[]',
    allergens        TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS saves (
    profile_id INTEGER NOT NULL,
    recipe_id  INTEGER NOT NULL,
    saved_at   TEXT NOT NULL,
    PRIMARY KEY (profile_id, recipe_id),
    FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ratings (
    profile_id INTEGER NOT NULL,
    recipe_id  INTEGER NOT NULL,
    rating     INTEGER NOT NULL,
    rated_at   TEXT NOT NULL,
    PRIMARY KEY (profile_id, recipe_id),
    FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS pantry (
    profile_id INTEGER NOT NULL,
    ingredient TEXT NOT NULL,
    PRIMARY KEY (profile_id, ingredient),
    FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS recently_shown (
    profile_id INTEGER NOT NULL,
    recipe_id  INTEGER NOT NULL,
    shown_at   TEXT NOT NULL,
    PRIMARY KEY (profile_id, recipe_id),
    FOREIGN KEY (profile_id) REFERENCES profiles(id) ON DELETE CASCADE
);
"""


def _now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")


class Storage:
    """Thin wrapper around a sqlite3 connection.

    Usage:
        store = Storage(Path("app/data/profiles.db"))
        pid = store.create_profile("Alice", difficulty_prefs=["easy"], ...)
        prof = store.load_profile(pid)
    """

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: Streamlit reruns can hop threads; we
        # serialize writes via short connections so this is safe.
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Storage":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ---------- profile lifecycle ----------

    def list_profiles(self) -> list[tuple[int, str]]:
        cur = self.conn.execute(
            "SELECT id, name FROM profiles ORDER BY created_at ASC"
        )
        return [(row[0], row[1]) for row in cur.fetchall()]

    def profile_exists(self, name: str) -> bool:
        cur = self.conn.execute("SELECT 1 FROM profiles WHERE name = ?", (name,))
        return cur.fetchone() is not None

    def create_profile(
        self,
        name: str,
        difficulty_prefs: list[str] | None = None,
        favorite_tags: list[str] | None = None,
        allergens: list[str] | None = None,
    ) -> int:
        """Insert a new profile row and return its id."""
        if not name or not name.strip():
            raise ValueError("Profile name cannot be empty")
        cur = self.conn.execute(
            """
            INSERT INTO profiles (name, created_at, difficulty_prefs, favorite_tags, allergens)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                name.strip(),
                _now(),
                encode_list(difficulty_prefs),
                encode_list(favorite_tags),
                encode_list(allergens),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def update_preferences(
        self,
        profile_id: int,
        difficulty_prefs: list[str] | None = None,
        favorite_tags: list[str] | None = None,
        allergens: list[str] | None = None,
    ) -> None:
        """Replace stored preferences. Pass None to leave a field unchanged."""
        sets, vals = [], []
        if difficulty_prefs is not None:
            sets.append("difficulty_prefs = ?")
            vals.append(encode_list(difficulty_prefs))
        if favorite_tags is not None:
            sets.append("favorite_tags = ?")
            vals.append(encode_list(favorite_tags))
        if allergens is not None:
            sets.append("allergens = ?")
            vals.append(encode_list(allergens))
        if not sets:
            return
        vals.append(profile_id)
        self.conn.execute(
            f"UPDATE profiles SET {', '.join(sets)} WHERE id = ?", vals
        )
        self.conn.commit()

    def delete_profile(self, profile_id: int) -> None:
        self.conn.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
        self.conn.commit()

    def load_profile(self, profile_id: int) -> UserProfile | None:
        """Hydrate a full UserProfile (incl. saves/ratings/pantry/recently_shown)."""
        cur = self.conn.execute(
            """
            SELECT id, name, created_at, difficulty_prefs, favorite_tags, allergens
            FROM profiles WHERE id = ?
            """,
            (profile_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None

        prof = UserProfile(
            id=row[0],
            name=row[1],
            created_at=row[2],
            difficulty_prefs=decode_list(row[3]),
            favorite_tags=decode_list(row[4]),
            allergens=decode_list(row[5]),
        )
        prof.saved = {
            int(rid): saved_at
            for rid, saved_at in self.conn.execute(
                "SELECT recipe_id, saved_at FROM saves WHERE profile_id = ?",
                (profile_id,),
            )
        }
        prof.ratings = {
            int(rid): int(rating)
            for rid, rating in self.conn.execute(
                "SELECT recipe_id, rating FROM ratings WHERE profile_id = ?",
                (profile_id,),
            )
        }
        prof.pantry = {
            ing
            for (ing,) in self.conn.execute(
                "SELECT ingredient FROM pantry WHERE profile_id = ?",
                (profile_id,),
            )
        }
        prof.recently_shown = {
            int(rid)
            for (rid,) in self.conn.execute(
                "SELECT recipe_id FROM recently_shown WHERE profile_id = ?",
                (profile_id,),
            )
        }
        return prof

    # ---------- saves ----------

    def save_recipe(self, profile_id: int, recipe_id: int) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO saves(profile_id, recipe_id, saved_at) VALUES (?, ?, ?)",
            (profile_id, int(recipe_id), _now()),
        )
        self.conn.commit()

    def unsave_recipe(self, profile_id: int, recipe_id: int) -> None:
        self.conn.execute(
            "DELETE FROM saves WHERE profile_id = ? AND recipe_id = ?",
            (profile_id, int(recipe_id)),
        )
        self.conn.commit()

    # ---------- ratings ----------

    def rate_recipe(self, profile_id: int, recipe_id: int, rating: int) -> None:
        if not (1 <= int(rating) <= 5):
            raise ValueError(f"rating must be in 1..5, got {rating}")
        self.conn.execute(
            """
            INSERT INTO ratings(profile_id, recipe_id, rating, rated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(profile_id, recipe_id) DO UPDATE SET
              rating = excluded.rating,
              rated_at = excluded.rated_at
            """,
            (profile_id, int(recipe_id), int(rating), _now()),
        )
        self.conn.commit()

    def unrate_recipe(self, profile_id: int, recipe_id: int) -> None:
        self.conn.execute(
            "DELETE FROM ratings WHERE profile_id = ? AND recipe_id = ?",
            (profile_id, int(recipe_id)),
        )
        self.conn.commit()

    # ---------- pantry ----------

    def add_pantry_items(self, profile_id: int, ingredients: Iterable[str]) -> None:
        rows = [(profile_id, ing) for ing in ingredients if ing]
        if not rows:
            return
        self.conn.executemany(
            "INSERT OR IGNORE INTO pantry(profile_id, ingredient) VALUES (?, ?)",
            rows,
        )
        self.conn.commit()

    def remove_pantry_item(self, profile_id: int, ingredient: str) -> None:
        self.conn.execute(
            "DELETE FROM pantry WHERE profile_id = ? AND ingredient = ?",
            (profile_id, ingredient),
        )
        self.conn.commit()

    def clear_pantry(self, profile_id: int) -> None:
        self.conn.execute("DELETE FROM pantry WHERE profile_id = ?", (profile_id,))
        self.conn.commit()

    # ---------- recently_shown ----------

    def add_recently_shown(self, profile_id: int, recipe_ids: Iterable[int]) -> None:
        ts = _now()
        rows = [(profile_id, int(rid), ts) for rid in recipe_ids]
        if not rows:
            return
        self.conn.executemany(
            "INSERT OR REPLACE INTO recently_shown(profile_id, recipe_id, shown_at) VALUES (?, ?, ?)",
            rows,
        )
        self.conn.commit()

    def clear_recently_shown(self, profile_id: int) -> None:
        self.conn.execute(
            "DELETE FROM recently_shown WHERE profile_id = ?", (profile_id,)
        )
        self.conn.commit()

    def count_recently_shown(self, profile_id: int) -> int:
        cur = self.conn.execute(
            "SELECT COUNT(*) FROM recently_shown WHERE profile_id = ?",
            (profile_id,),
        )
        return int(cur.fetchone()[0])

    def get_recently_shown_ids(self, profile_id: int) -> set[int]:
        """Return the current `recently_shown` recipe ids for this profile."""
        rows = self.conn.execute(
            "SELECT recipe_id FROM recently_shown WHERE profile_id = ?",
            (profile_id,),
        )
        return {int(rid) for (rid,) in rows}

    def trim_recently_shown(self, profile_id: int, keep_n: int) -> int:
        """Sliding-window eviction: keep the `keep_n` most recently shown rows
        (by `shown_at`, with rowid as a stable tiebreaker), delete the rest.

        Returns the number of rows deleted. When `keep_n <= 0` this degrades
        to a full clear, equivalent to `clear_recently_shown`.
        """
        if keep_n <= 0:
            before = self.count_recently_shown(profile_id)
            self.clear_recently_shown(profile_id)
            return before
        cur = self.conn.execute(
            """
            DELETE FROM recently_shown
            WHERE profile_id = ?
              AND rowid NOT IN (
                  SELECT rowid FROM recently_shown
                  WHERE profile_id = ?
                  ORDER BY shown_at DESC, rowid DESC
                  LIMIT ?
              )
            """,
            (profile_id, profile_id, keep_n),
        )
        self.conn.commit()
        return cur.rowcount or 0
