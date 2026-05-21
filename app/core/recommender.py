"""Recipe recommender wrapper around the trained two-tower model.

This is the single class the Streamlit UI and the CLI smoke test interact
with. It loads everything once at construction time and exposes one main
method: `recommend_for_profile(profile)`.

Lifted from `notebooks/03_recommender.ipynb`:
- TwoTower model architecture
- encode_all_items_chunked       -> _encode_all_items
- mmr_rerank                     -> mmr_rerank (static)
- _build_keep_mask               -> _build_keep_mask (+ new `allergens` param)
- recommend / recommend_cold     -> _warm_scores / _cold_scores

Added for the MVP:
- allergen hard filter
- pantry overlap soft re-rank (blended with model scores)
- recently_shown drop
- popularity-within-tags scoring for true cold starts (history_size == 0)
- missing_ingredients column in the result DataFrame
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .profile import UserProfile


# ---------------- TwoTower model (verbatim copy of the trained architecture) ----------------


class TwoTower(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        user_extra_dim: int,
        item_dense_dim: int,
        out_dim: int,
        user_emb_dim: int = 64,
        item_emb_dim: int = 64,
        hidden: int = 256,
    ):
        super().__init__()
        self.user_id_emb = nn.Embedding(num_users, user_emb_dim)
        self.item_id_emb = nn.Embedding(num_items, item_emb_dim)
        self.user_mlp = nn.Sequential(
            nn.Linear(user_emb_dim + user_extra_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(item_emb_dim + item_dense_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def encode_users(self, u: torch.Tensor, u_extra: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.user_id_emb(u), u_extra], dim=-1)
        return F.normalize(self.user_mlp(x), dim=-1)

    def encode_items(self, i: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.item_id_emb(i), dense], dim=-1)
        return F.normalize(self.item_mlp(x), dim=-1)


# ---------------- helpers ----------------


def _parse_list_col(value):
    """Safely parse a CSV-stored Python list (e.g. "['a', 'b']" -> ['a', 'b'])."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        if pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def _load_recipes_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("ingredient_list", "dietary_tags", "tag_list", "steps",
                "allergen", "technique_vec"):
        if col in df.columns:
            df[col] = df[col].map(_parse_list_col)
    return df


# ---------------- result row ----------------


# Columns surfaced to the UI for each recommended recipe.
DISPLAY_COLS = [
    "recipe_id", "name", "minutes_clean", "nutrition_calories", "n_steps",
    "difficulty_bucket", "dietary_tags", "tag_list", "ingredient_list",
    "steps", "allergen",
    # nutrition_calories above is the absolute kcal value; these PDV
    # (Percent Daily Value) columns are sourced straight from Food.com.
    "nutrition_total_fat_pdv", "nutrition_saturated_fat_pdv",
    "nutrition_sugar_pdv", "nutrition_sodium_pdv",
    "nutrition_protein_pdv", "nutrition_carbohydrates_pdv",
]


@dataclass
class RecommenderConfig:
    """Tunable knobs for `recommend_for_profile()`.

    pantry_alpha = 1.0 -> ignore pantry; pure model ranking.
    pantry_alpha = 0.0 -> ignore model; pure pantry overlap.
    mmr_lambda = None -> no diversity rerank, plain top-K.
    mmr_lambda in (0, 1) -> MMR rerank: 1.0=pure relevance, 0.0=pure diversity.
    epsilon in [0, 1] -> fraction of candidate-pool slots filled by random
        items drawn from the top-`explore_pool_size` by score (rather than
        the top-`mmr_pool` exploit set). Acts as inter-call exploration on
        top of MMR's intra-list diversity. 0 = pure exploit, 0.1 default.
    """

    mmr_lambda: float | None = 0.7
    mmr_pool: int = 50
    pantry_alpha: float = 0.7
    epsilon: float = 0.10
    explore_pool_size: int = 500
    cold_history_threshold: int = 1   # h >= this uses model; below uses popularity
    onboarding_filter_threshold: int = 3  # h < this applies onboarding tags as HARD filter


# ---------------- the recommender ----------------


class RecipeRecommender:
    """Loads the two-tower checkpoint + content lookups, serves recommendations.

    Construct once at app startup (it's ~1 GB of tensors), then call
    `recommend_for_profile(profile)` per request.
    """

    def __init__(
        self,
        artifacts_dir: Path | str,
        device: str | torch.device | None = None,
        config: RecommenderConfig | None = None,
    ):
        self.config = config or RecommenderConfig()

        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        artifacts_dir = Path(artifacts_dir)
        tt_dir = artifacts_dir / "two_tower"
        recipes_csv = artifacts_dir / "recipes_clean.csv"
        ckpt_path = tt_dir / "two_tower_ckpt.pt"
        feats_path = tt_dir / "two_tower_features.npz"
        item_emb_cache = tt_dir / "item_emb_bank.pt"
        train_csv = artifacts_dir / "interactions_train.csv"

        # --- checkpoint metadata + features ---
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.NUM_USERS = int(ckpt["num_users"])
        self.NUM_ITEMS = int(ckpt["num_items"])
        self.DENSE_DIM = int(ckpt["dense_dim"])
        self.USER_EXTRA_DIM = int(ckpt["user_extra_dim"])
        self.USER_EMB_DIM = int(ckpt["user_emb_dim"])
        self.ITEM_EMB_DIM = int(ckpt["item_emb_dim"])
        self.OUT_DIM = int(ckpt["out_dim"])
        self.HIDDEN_DIM = int(ckpt["hidden_dim"])
        self.TAG_VOCAB = list(ckpt["tag_vocab"])
        self.DIET_VOCAB = list(ckpt["diet_vocab"])
        self.NUMERIC_COLS = list(ckpt["numeric_cols"])
        self.DIFF_BUCKETS = list(ckpt["diff_buckets"])
        self.N_TECHNIQUES = int(ckpt["n_techniques"])

        feats = np.load(feats_path)
        self.item_dense = torch.from_numpy(feats["item_dense"]).to(self.device)
        self.u_extra = torch.from_numpy(feats["u_extra"]).to(self.device)

        # --- model ---
        self.model = TwoTower(
            num_users=self.NUM_USERS,
            num_items=self.NUM_ITEMS,
            user_extra_dim=self.USER_EXTRA_DIM,
            item_dense_dim=self.DENSE_DIM,
            out_dim=self.OUT_DIM,
            user_emb_dim=self.USER_EMB_DIM,
            item_emb_dim=self.ITEM_EMB_DIM,
            hidden=self.HIDDEN_DIM,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        # Mean trained user-ID embedding — substitute prior for a brand-new user.
        with torch.no_grad():
            self._mean_user_id_emb = (
                self.model.user_id_emb.weight.mean(dim=0, keepdim=True)
            )

        # --- recipes aligned to item indices [0, NUM_ITEMS) ---
        # interactions_train.csv contains the (u, i, recipe_id) alignment; merging
        # ensures `recipes_aligned.iloc[i]` is the recipe with item index `i`.
        train_df = pd.read_csv(train_csv, usecols=["u", "i", "recipe_id", "rating"])
        val_csv = artifacts_dir / "interactions_validation.csv"
        test_csv = artifacts_dir / "interactions_test.csv"
        val_df = pd.read_csv(val_csv, usecols=["u", "i", "recipe_id"])
        test_df = pd.read_csv(test_csv, usecols=["u", "i", "recipe_id"])
        combo = pd.concat([train_df[["u", "i", "recipe_id"]], val_df, test_df],
                          ignore_index=True)
        rid_by_i = (
            combo.drop_duplicates(subset=["i"]).set_index("i")["recipe_id"].sort_index()
        )
        recipe_id_per_i = rid_by_i.reindex(np.arange(self.NUM_ITEMS))
        rid_lookup = pd.DataFrame({
            "i": np.arange(self.NUM_ITEMS),
            "recipe_id": recipe_id_per_i.to_numpy(),
        })
        recipes_src = _load_recipes_clean(recipes_csv)
        self.recipes_aligned = rid_lookup.merge(recipes_src, on="recipe_id", how="left")
        for c in ("ingredient_list", "dietary_tags", "tag_list", "steps",
                  "allergen", "technique_vec"):
            if c in self.recipes_aligned.columns:
                self.recipes_aligned[c] = self.recipes_aligned[c].apply(
                    lambda v: v if isinstance(v, list) else []
                )
        self.rid_to_i = pd.Series(
            np.arange(self.NUM_ITEMS, dtype=np.int64),
            index=self.recipes_aligned["recipe_id"].to_numpy(),
            dtype=np.int64,
        )

        # --- item embedding bank (precomputed once, cached on disk) ---
        if item_emb_cache.exists():
            self.item_emb_bank = torch.load(
                item_emb_cache, map_location=self.device, weights_only=True
            )
        else:
            self.item_emb_bank = self._encode_all_items()
            torch.save(self.item_emb_bank, item_emb_cache)

        # --- content-filter lookups ---
        self._build_content_lookups()

        # --- popularity for the true-cold path ---
        # Log-transform of train interaction count per item; smooth & dense enough
        # for a soft popularity baseline.
        item_counts = train_df.groupby("i").size().reindex(
            np.arange(self.NUM_ITEMS), fill_value=0
        ).to_numpy(np.float32)
        self.popularity_log = np.log1p(item_counts)
        m = self.popularity_log.max()
        self.popularity_norm = self.popularity_log / m if m > 0 else self.popularity_log

        # --- recipe allergen vocabulary ---
        # Union of every distinct allergen string ever attached to a recipe.
        # This is what the Settings UI will offer as the multi-select options.
        seen_allergens: set[str] = set()
        for lst in self.recipes_aligned["allergen"]:
            for a in lst:
                if isinstance(a, str):
                    s = a.strip().lower()
                    if s:
                        seen_allergens.add(s)
        self.ALLERGEN_VOCAB: list[str] = sorted(seen_allergens)

        # --- per-recipe technique vector (for cold u_extra construction) ---
        self._tech_mat = np.zeros((self.NUM_ITEMS, self.N_TECHNIQUES), dtype=np.float32)
        for i, vec in enumerate(self.recipes_aligned["technique_vec"]):
            if isinstance(vec, list) and len(vec) == self.N_TECHNIQUES:
                self._tech_mat[i] = vec

    # ---------------- item bank encoding ----------------

    @torch.no_grad()
    def _encode_all_items(self, batch: int = 8192) -> torch.Tensor:
        self.model.eval()
        outs = []
        for start in range(0, self.NUM_ITEMS, batch):
            end = min(start + batch, self.NUM_ITEMS)
            idx = torch.arange(start, end, device=self.device, dtype=torch.long)
            outs.append(self.model.encode_items(idx, self.item_dense[idx]))
        return torch.cat(outs, dim=0)

    # ---------------- content-filter lookups ----------------

    def _build_content_lookups(self) -> None:
        ra = self.recipes_aligned
        N = self.NUM_ITEMS

        self.minutes_arr = ra["minutes_clean"].fillna(0).to_numpy(np.int64)
        self.calories_arr = ra["nutrition_calories"].fillna(0).to_numpy(np.float32)

        # difficulty_bucket as a string column with values {"easy","medium","hard"} or NaN.
        diff_series = ra["difficulty_bucket"].astype(str).str.lower().str.strip()
        self.difficulty_arr = diff_series.to_numpy()

        # Browse-page sort helpers: store dedicated arrays where NaN/missing
        # values map to a "sink" sentinel so they always end up at the tail
        # regardless of sort direction.
        self._name_lower_arr = (
            ra["name"].fillna("").astype(str).str.lower().to_numpy()
        )
        self._minutes_sort_arr = ra["minutes_clean"].astype(float).fillna(np.inf).to_numpy()
        self._calories_sort_arr = (
            ra["nutrition_calories"].astype(float).fillna(np.inf).to_numpy()
        )
        if "n_steps" in ra.columns:
            self._n_steps_sort_arr = ra["n_steps"].astype(float).fillna(np.inf).to_numpy()
        else:
            self._n_steps_sort_arr = np.full(N, np.inf, dtype=np.float64)

        # tag_list as a per-row list — build a quick membership matrix lazily
        # via a dict tag -> array(i). Mirrors the ingredient_items structure.
        tag_rows: dict[str, list[int]] = {}
        for i, lst in enumerate(ra["tag_list"]):
            for t in lst:
                if isinstance(t, str):
                    key = t.lower().strip()
                    if key:
                        tag_rows.setdefault(key, []).append(i)
        self.tag_items: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.int64) for k, v in tag_rows.items()
        }

        # dietary multi-hot for DIET_VOCAB (5 entries).
        self.diet_to_ix = {t: j for j, t in enumerate(self.DIET_VOCAB)}
        self.diet_mat = np.zeros((N, len(self.DIET_VOCAB)), dtype=bool)
        for i, tags in enumerate(ra["dietary_tags"]):
            for t in tags:
                if isinstance(t, str):
                    j = self.diet_to_ix.get(t.lower().strip())
                    if j is not None:
                        self.diet_mat[i, j] = True

        # allergen multi-hot — keyed by ALLERGEN_VOCAB (built later, before first use).
        # We rebuild this at the end of __init__ after ALLERGEN_VOCAB is set.

        # ingredient presence: dict ingredient -> array of item indices that contain it.
        # Also: per-item set of ingredients (for pantry overlap).
        ing_rows: list[int] = []
        ing_cols: list[int] = []
        ing_to_ix: dict[str, int] = {}
        per_item_ings: list[set[str]] = [set() for _ in range(N)]
        for i, lst in enumerate(ra["ingredient_list"]):
            seen_local: set[str] = set()
            for ing in lst:
                if not isinstance(ing, str):
                    continue
                key = ing.lower().strip()
                if not key or key in seen_local:
                    continue
                seen_local.add(key)
                per_item_ings[i].add(key)
                j = ing_to_ix.get(key)
                if j is None:
                    j = len(ing_to_ix)
                    ing_to_ix[key] = j
                ing_rows.append(i)
                ing_cols.append(j)

        self.ing_to_ix = ing_to_ix
        self.per_item_ings = per_item_ings

        _rows = np.asarray(ing_rows, dtype=np.int64)
        _cols = np.asarray(ing_cols, dtype=np.int64)
        order = np.argsort(_cols, kind="stable")
        _rows_sorted = _rows[order]
        _cols_sorted = _cols[order]
        boundaries = np.searchsorted(_cols_sorted, np.arange(len(ing_to_ix) + 1))
        ix_to_ing = {j: name for name, j in ing_to_ix.items()}
        self.ing_items: dict[str, np.ndarray] = {
            ix_to_ing[j]: _rows_sorted[boundaries[j]: boundaries[j + 1]]
            for j in range(len(ing_to_ix))
        }

        # ingredient counts per recipe — denominator for pantry overlap.
        self.ing_count_per_item = np.asarray(
            [len(s) for s in per_item_ings], dtype=np.float32
        )

    # ---------------- public utility lookups (for UI) ----------------

    def known_difficulties(self) -> list[str]:
        return ["easy", "medium", "hard"]

    def known_dietary_tags(self) -> list[str]:
        return list(self.DIET_VOCAB)

    def known_allergens(self) -> list[str]:
        return list(self.ALLERGEN_VOCAB)

    def get_recipe_row(self, recipe_id: int) -> pd.Series | None:
        """Fetch a recipe by its source recipe_id (None if unknown)."""
        try:
            i = int(self.rid_to_i.loc[recipe_id])
        except (KeyError, TypeError, ValueError):
            return None
        return self.recipes_aligned.iloc[i]

    # Sort options exposed to the Browse page. The keys are what the page
    # passes in; the values are short labels for use in dropdowns.
    SORT_OPTIONS: dict[str, str] = {
        "popularity": "Popularity",
        "name": "Name (A→Z)",
        "minutes_asc": "Cooking time (shortest first)",
        "calories_asc": "Calories (low → high)",
        "calories_desc": "Calories (high → low)",
        "steps_asc": "Steps (fewest first)",
    }

    def _sort_indices(self, idx: np.ndarray, sort_by: str) -> np.ndarray:
        """Reorder a set of matched item indices by the requested criterion.

        Uses stable sorts so equal keys preserve their original order (which
        for a "name" tiebreak is the item-index order — good enough).
        Recipes with missing values for the sort key are pushed to the tail
        because the sort arrays were precomputed with +inf sentinels.
        """
        if idx.size <= 1:
            return idx
        if sort_by == "popularity":
            keys = self.popularity_log[idx]
            return idx[np.argsort(-keys, kind="stable")]
        if sort_by == "name":
            keys = self._name_lower_arr[idx]
            return idx[np.argsort(keys, kind="stable")]
        if sort_by == "minutes_asc":
            keys = self._minutes_sort_arr[idx]
            return idx[np.argsort(keys, kind="stable")]
        if sort_by == "calories_asc":
            keys = self._calories_sort_arr[idx]
            return idx[np.argsort(keys, kind="stable")]
        if sort_by == "calories_desc":
            # Descending sort, but rows with NaN (-> +inf in the sort array)
            # should still go to the tail, so negate-then-replace.
            keys = self._calories_sort_arr[idx]
            order = np.argsort(np.where(np.isinf(keys), np.inf, -keys), kind="stable")
            return idx[order]
        if sort_by == "steps_asc":
            keys = self._n_steps_sort_arr[idx]
            return idx[np.argsort(keys, kind="stable")]
        return idx

    def search_recipes(
        self,
        query: str = "",
        tag: str | None = None,
        difficulty: str | None = None,
        limit: int | None = 50,
        sort_by: str = "popularity",
    ) -> pd.DataFrame:
        """Cheap browse/search by name + tag + difficulty (no model inference).

        `limit=None` returns every match (caller is expected to paginate).
        `sort_by` is one of the keys in `SORT_OPTIONS`; falls back to the
        natural item-index order for unknown values.
        """
        df = self.recipes_aligned
        # `to_numpy()` on a boolean Series can return a read-only view in
        # recent pandas; force a writable copy so the in-place `&=` works.
        mask = df["recipe_id"].notna().to_numpy(copy=True)
        if query:
            q = query.lower().strip()
            name_mask = df["name"].fillna("").str.lower().str.contains(q, regex=False).to_numpy()
            mask &= name_mask
        if tag:
            tag_idx = self.tag_items.get(tag.lower().strip())
            tag_mask = np.zeros(self.NUM_ITEMS, dtype=bool)
            if tag_idx is not None:
                tag_mask[tag_idx] = True
            mask &= tag_mask
        if difficulty:
            d = difficulty.lower().strip()
            mask &= (self.difficulty_arr == d)

        idx = np.flatnonzero(mask)
        idx = self._sort_indices(idx, sort_by)
        if limit is not None:
            idx = idx[:limit]
        # No copy here: caller is expected to paginate and copy the slice
        # they actually render. For the unfiltered case this avoids a full
        # ~178k-row DataFrame copy on every filter change.
        return df.iloc[idx][DISPLAY_COLS].reset_index(drop=True)

    # ---------------- keep mask ----------------

    def _build_keep_mask(
        self,
        allergens: Iterable[str] | None = None,
        favorite_tags: Iterable[str] | None = None,
        difficulty_prefs: Iterable[str] | None = None,
        dietary: Iterable[str] | None = None,
        must_have_ingredients: Iterable[str] | None = None,
        exclude_ingredients: Iterable[str] | None = None,
        max_minutes: int | None = None,
        max_calories: float | None = None,
    ) -> np.ndarray:
        keep = np.ones(self.NUM_ITEMS, dtype=bool)

        # Phantom slots (recipes that never appeared in any split) have no real data.
        keep &= self.recipes_aligned["recipe_id"].notna().to_numpy()

        # ALLERGEN HARD FILTER: drop any recipe whose `allergen` list intersects
        # the user's allergens. Implemented by OR-aggregating per-allergen masks
        # of items that DO contain the allergen, then masking those out.
        if allergens:
            wanted = {a.lower().strip() for a in allergens if a}
            if wanted:
                bad = np.zeros(self.NUM_ITEMS, dtype=bool)
                for i, lst in enumerate(self.recipes_aligned["allergen"]):
                    for a in lst:
                        if isinstance(a, str) and a.lower().strip() in wanted:
                            bad[i] = True
                            break
                keep &= ~bad

        # FAVORITE TAGS (used as hard filter only during cold start).
        if favorite_tags:
            wanted_tags = [t.lower().strip() for t in favorite_tags if t]
            if wanted_tags:
                tag_mask = np.zeros(self.NUM_ITEMS, dtype=bool)
                for t in wanted_tags:
                    idx = self.tag_items.get(t)
                    if idx is not None:
                        tag_mask[idx] = True
                keep &= tag_mask

        # DIFFICULTY PREFERENCES (hard filter only during cold start).
        if difficulty_prefs:
            wanted_diffs = {d.lower().strip() for d in difficulty_prefs if d}
            if wanted_diffs:
                diff_mask = np.isin(self.difficulty_arr, list(wanted_diffs))
                keep &= diff_mask

        # DIETARY (e.g. vegetarian) — strict tag match.
        if dietary:
            for tag in dietary:
                j = self.diet_to_ix.get(tag.lower().strip())
                if j is None:
                    continue  # unknown dietary -> ignore rather than error in app
                keep &= self.diet_mat[:, j]

        if must_have_ingredients:
            for ing in must_have_ingredients:
                idx = self.ing_items.get(ing.lower().strip())
                if idx is None or len(idx) == 0:
                    return np.zeros(self.NUM_ITEMS, dtype=bool)
                has_it = np.zeros(self.NUM_ITEMS, dtype=bool)
                has_it[idx] = True
                keep &= has_it

        if exclude_ingredients:
            for ing in exclude_ingredients:
                idx = self.ing_items.get(ing.lower().strip())
                if idx is None:
                    continue
                keep[idx] = False

        if max_minutes is not None:
            keep &= (self.minutes_arr <= int(max_minutes)) & (self.minutes_arr > 0)

        if max_calories is not None:
            keep &= self.calories_arr <= float(max_calories)

        return keep

    # ---------------- MMR ----------------

    def mmr_rerank(
        self,
        candidate_idx: np.ndarray,
        scores: np.ndarray,
        k: int,
        lambda_: float,
    ) -> np.ndarray:
        """Maximal Marginal Relevance. lambda_=1 ignores redundancy (plain top-K)."""
        n = len(candidate_idx)
        if k >= n:
            return candidate_idx[:k]

        cand_t = torch.from_numpy(candidate_idx).to(self.item_emb_bank.device)
        cand_emb = self.item_emb_bank[cand_t].cpu().numpy()
        sim = cand_emb @ cand_emb.T
        cand_scores = scores[candidate_idx]

        first = int(np.argmax(cand_scores))
        selected = [first]
        selected_mask = np.zeros(n, dtype=bool)
        selected_mask[first] = True
        max_sim_to_selected = sim[:, first].copy()

        while len(selected) < k:
            mmr_score = lambda_ * cand_scores - (1.0 - lambda_) * max_sim_to_selected
            mmr_score[selected_mask] = -np.inf
            nxt = int(np.argmax(mmr_score))
            selected.append(nxt)
            selected_mask[nxt] = True
            max_sim_to_selected = np.maximum(max_sim_to_selected, sim[:, nxt])

        return candidate_idx[selected]

    # ---------------- score paths ----------------

    @torch.no_grad()
    def _cold_scores(self, history_recipe_ids: Iterable[int]) -> np.ndarray:
        """Score every item using a cold-start user vector derived from `history`.

        Same recipe used in `recommend_cold()`:
          - ID embedding := mean of trained user_id_emb
          - u_extra      := zero except tech_vec from per-recipe technique sums.
        """
        rids = list(history_recipe_ids)
        item_idx = self.rid_to_i.reindex(rids).dropna().to_numpy(np.int64) if rids else np.empty(0, dtype=np.int64)

        u_extra_row = np.zeros(self.USER_EXTRA_DIM, dtype=np.float32)
        if len(item_idx) > 0:
            tech_sum = self._tech_mat[item_idx].sum(axis=0)
            s = tech_sum.sum()
            if s > 0:
                tech_sum = tech_sum / s
            u_extra_row[1: 1 + self.N_TECHNIQUES] = tech_sum

        x = torch.cat([
            self._mean_user_id_emb,
            torch.from_numpy(u_extra_row).to(self.device).unsqueeze(0),
        ], dim=-1)
        u_z = F.normalize(self.model.user_mlp(x), dim=-1)
        scores = (u_z @ self.item_emb_bank.T).squeeze(0).cpu().numpy()
        return scores.astype(np.float32, copy=False)

    def _popularity_scores(
        self,
        favorite_tags: Iterable[str] | None,
        difficulty_prefs: Iterable[str] | None,
    ) -> np.ndarray:
        """True cold (no history): popularity + soft bias toward stated preferences.

        Pre-applies an additive bonus for items that match favorite_tags or
        difficulty_prefs. The hard tag/difficulty filter is still applied
        separately in `_build_keep_mask()` while history_size < onboarding_filter_threshold.
        """
        base = self.popularity_norm.copy().astype(np.float32)  # 0..1

        if favorite_tags:
            tag_bonus = np.zeros(self.NUM_ITEMS, dtype=np.float32)
            for t in favorite_tags:
                idx = self.tag_items.get(t.lower().strip())
                if idx is not None:
                    tag_bonus[idx] += 1.0
            if tag_bonus.max() > 0:
                tag_bonus /= tag_bonus.max()
            base = base + 0.5 * tag_bonus  # bonus is half the popularity weight

        if difficulty_prefs:
            wanted = {d.lower().strip() for d in difficulty_prefs if d}
            diff_bonus = np.isin(self.difficulty_arr, list(wanted)).astype(np.float32)
            base = base + 0.25 * diff_bonus

        return base

    # ---------------- pantry ----------------

    def _pantry_overlap_scores(self, pantry: Iterable[str] | None) -> np.ndarray:
        """Per-item fraction of ingredients the user already has. 0..1."""
        if not pantry:
            return np.zeros(self.NUM_ITEMS, dtype=np.float32)
        pantry_set = {p.lower().strip() for p in pantry if p}
        if not pantry_set:
            return np.zeros(self.NUM_ITEMS, dtype=np.float32)

        out = np.zeros(self.NUM_ITEMS, dtype=np.float32)
        # Walk only items that contain at least one pantry ingredient — much
        # cheaper than iterating every recipe.
        candidate_items: set[int] = set()
        for ing in pantry_set:
            idx = self.ing_items.get(ing)
            if idx is not None:
                candidate_items.update(idx.tolist())

        for i in candidate_items:
            ings = self.per_item_ings[i]
            denom = len(ings)
            if denom == 0:
                continue
            out[i] = sum(1 for x in ings if x in pantry_set) / denom
        return out

    def missing_ingredients(self, item_idx: int, pantry: set[str]) -> list[str]:
        """Ingredients in `item_idx` that the user doesn't have."""
        ings = self.per_item_ings[int(item_idx)]
        if not ings:
            return []
        if not pantry:
            return sorted(ings)
        return sorted(ings - {p.lower().strip() for p in pantry})

    # ---------------- main API ----------------

    @torch.no_grad()
    def recommend_for_profile(
        self,
        profile: UserProfile,
        k: int = 10,
        mmr_lambda: float | None = None,
        mmr_pool: int | None = None,
        pantry_alpha: float | None = None,
        epsilon: float | None = None,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """The single entry point used by the app.

        Branches:
          h == 0                                 -> popularity + tag/difficulty soft bias
          0 < h < onboarding_filter_threshold    -> cold model, onboarding tags as HARD filter
          h >= onboarding_filter_threshold       -> cold model, onboarding tags ignored

        Always applied:
          - allergen hard filter
          - drop seen (saves, ratings, recently_shown)
          - pantry soft re-rank
          - epsilon-greedy split of the final K:
              * (1 - epsilon) * K slots -> MMR over top mmr_pool by score
              * epsilon       * K slots -> random sample from top explore_pool_size
          - record final picks into profile.recently_shown

        Pass `seed` for deterministic exploration (used by the notebook
        sweep and the smoke test); leave as None in the app for real
        stochastic behavior on every reroll.
        """
        cfg = self.config
        mmr_lambda = cfg.mmr_lambda if mmr_lambda is None else mmr_lambda
        mmr_pool = cfg.mmr_pool if mmr_pool is None else mmr_pool
        pantry_alpha = cfg.pantry_alpha if pantry_alpha is None else pantry_alpha
        epsilon = cfg.epsilon if epsilon is None else epsilon
        epsilon = float(np.clip(epsilon, 0.0, 1.0))

        history = profile.positive_recipe_ids()
        h = len(history)

        # --- Step 1: base scores ---
        if h < cfg.cold_history_threshold:
            scores = self._popularity_scores(
                favorite_tags=profile.favorite_tags,
                difficulty_prefs=profile.difficulty_prefs,
            )
            # Both popularity and cold/warm scores will be z-scored before pantry blend,
            # so absolute scale doesn't matter here.
        else:
            scores = self._cold_scores(history)

        # --- Step 2: hard filters ---
        apply_onboarding_filter = h < cfg.onboarding_filter_threshold
        keep = self._build_keep_mask(
            allergens=profile.allergens,
            favorite_tags=profile.favorite_tags if apply_onboarding_filter else None,
            difficulty_prefs=profile.difficulty_prefs if apply_onboarding_filter else None,
        )

        # Drop everything the user has already seen (saved/rated/recently shown).
        seen_ids = profile.seen_recipe_ids()
        if seen_ids:
            seen_i = self.rid_to_i.reindex(list(seen_ids)).dropna().to_numpy(np.int64)
            if len(seen_i) > 0:
                keep[seen_i] = False

        n_keep = int(keep.sum())
        if n_keep == 0:
            # Onboarding filter may have been too restrictive; relax it and retry once.
            if apply_onboarding_filter:
                keep = self._build_keep_mask(allergens=profile.allergens)
                if seen_ids:
                    seen_i = self.rid_to_i.reindex(list(seen_ids)).dropna().to_numpy(np.int64)
                    if len(seen_i) > 0:
                        keep[seen_i] = False
                n_keep = int(keep.sum())
            if n_keep == 0:
                cols = ["rank"] + DISPLAY_COLS + ["missing_ingredients", "score"]
                return pd.DataFrame(columns=cols)

        # --- Step 3: pantry soft re-rank (z-score blend before MMR) ---
        pantry_scores = self._pantry_overlap_scores(profile.pantry)
        blended = self._blend_with_pantry(scores, pantry_scores, keep, pantry_alpha)

        # Mask filtered items.
        blended[~keep] = -np.inf

        # --- Step 4: epsilon-greedy split, MMR on exploit, random on explore ---
        # Reserve floor(epsilon * k) slots of the final K for random exploration
        # items drawn from the top-`explore_pool_size` by score; fill the rest
        # via MMR over the exploit pool. This is the canonical bandit framing:
        # with probability epsilon per slot, pull a random arm; else exploit.
        take = min(int(k), n_keep)
        n_explore = int(np.floor(epsilon * take))
        n_explore = min(n_explore, max(0, n_keep - 1))
        n_exploit = take - n_explore

        # --- 4a: exploit slots (MMR over top mmr_pool by score) ---
        exploit_picks = np.empty(0, dtype=np.int64)
        if n_exploit > 0:
            pool_size = min(mmr_pool, n_keep)
            pool_idx = np.argpartition(-blended, pool_size - 1)[:pool_size]
            pool_idx = pool_idx[np.argsort(-blended[pool_idx])]
            if mmr_lambda is None:
                exploit_picks = pool_idx[:n_exploit]
            else:
                exploit_picks = self.mmr_rerank(
                    pool_idx, blended, n_exploit, float(mmr_lambda)
                )

        # --- 4b: explore slots (random sample from top-explore_pool_size) ---
        explore_picks = np.empty(0, dtype=np.int64)
        if n_explore > 0:
            wider_size = min(cfg.explore_pool_size, n_keep)
            wider_idx = np.argpartition(-blended, wider_size - 1)[:wider_size]
            candidates = np.setdiff1d(wider_idx, exploit_picks, assume_unique=False)
            candidates = candidates[np.isfinite(blended[candidates])]
            if len(candidates) > 0:
                rng = np.random.default_rng(seed)
                take_explore = min(n_explore, len(candidates))
                explore_picks = rng.choice(candidates, size=take_explore, replace=False)

        # Exploit picks first (in MMR diversity order), explore picks last
        # (score-sorted) so the UI shows best matches above the surprise picks.
        if len(explore_picks) > 0:
            explore_picks = explore_picks[np.argsort(-blended[explore_picks])]
        top_idx = np.concatenate([exploit_picks, explore_picks])

        # --- Step 5: format result + update recently_shown ---
        out = self.recipes_aligned.iloc[top_idx][DISPLAY_COLS].copy()
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        out["score"] = blended[top_idx]
        pantry_set = {p.lower().strip() for p in profile.pantry}
        out["missing_ingredients"] = [
            self.missing_ingredients(i, pantry_set) for i in top_idx
        ]
        out = out.reset_index(drop=True)

        # In-memory update; storage layer is responsible for persisting.
        for rid in out["recipe_id"]:
            if pd.notna(rid):
                profile.recently_shown.add(int(rid))

        return out

    # ---------------- internal helpers ----------------

    @staticmethod
    def _zscore_on_kept(values: np.ndarray, keep: np.ndarray) -> np.ndarray:
        """Standardize `values` using mean/std of the kept subset.

        Items outside `keep` will be masked to -inf later, so they don't
        participate in the statistics. Falls back to a centered/scaled copy
        when std is degenerate.
        """
        kept = values[keep]
        if kept.size == 0:
            return values.astype(np.float32, copy=True)
        mu = float(np.nanmean(kept))
        sd = float(np.nanstd(kept))
        if sd < 1e-6:
            return values.astype(np.float32, copy=True) - mu
        return (values.astype(np.float32, copy=True) - mu) / sd

    def _blend_with_pantry(
        self,
        model_scores: np.ndarray,
        pantry_scores: np.ndarray,
        keep: np.ndarray,
        pantry_alpha: float,
    ) -> np.ndarray:
        """Combine model relevance with pantry overlap.

        `pantry_alpha` is the WEIGHT ON MODEL. alpha=1.0 ignores pantry,
        alpha=0.0 ignores model. Both inputs are z-scored over the kept set
        first so their scales are comparable.
        """
        alpha = float(np.clip(pantry_alpha, 0.0, 1.0))
        m = self._zscore_on_kept(model_scores, keep)
        if alpha >= 1.0 or not np.any(pantry_scores > 0):
            return m
        p = self._zscore_on_kept(pantry_scores, keep)
        return alpha * m + (1.0 - alpha) * p
