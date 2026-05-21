"""Reusable Streamlit UI fragments — primarily the recipe card.

Each page assembles its layout but renders individual recipes via these
helpers so save/rate/inventory-warning behavior stays consistent.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from .profile import UserProfile
from .storage import Storage


def _coerce_list(v: Any) -> list[str]:
    """recipes_aligned columns sometimes contain plain lists, sometimes pandas
    scalars. Force into a clean list[str]."""
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v if x is not None]
    try:
        if pd.isna(v):
            return []
    except (TypeError, ValueError):
        pass
    return [str(v)]


def _format_minutes(m: float | int | None) -> str:
    if m is None or pd.isna(m) or float(m) <= 0:
        return "—"
    m = int(m)
    if m < 60:
        return f"{m} min"
    h, rem = divmod(m, 60)
    return f"{h}h {rem}m" if rem else f"{h}h"


def _format_calories(c: float | None) -> str:
    if c is None or pd.isna(c) or float(c) <= 0:
        return "—"
    return f"{int(round(float(c)))} kcal"


def _format_pdv(v: Any) -> str:
    """Format a Percent Daily Value entry. Returns '—' for missing values."""
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except (TypeError, ValueError):
        return "—"
    f = float(v)
    return f"{int(round(f))}% DV"


# Friendly labels for the nutrition expander. Order = display order.
NUTRITION_FIELDS: list[tuple[str, str]] = [
    ("nutrition_total_fat_pdv", "Total fat"),
    ("nutrition_saturated_fat_pdv", "Saturated fat"),
    ("nutrition_carbohydrates_pdv", "Carbohydrates"),
    ("nutrition_sugar_pdv", "Sugar"),
    ("nutrition_protein_pdv", "Protein"),
    ("nutrition_sodium_pdv", "Sodium"),
]


def _difficulty_badge(d: str | None) -> str:
    if not d or pd.isna(d):
        return ""
    mapping = {"easy": "Easy", "medium": "Normal", "hard": "Hard"}
    return mapping.get(str(d).lower().strip(), str(d).capitalize())


def render_recipe_card(
    row: pd.Series,
    profile: UserProfile,
    store: Storage,
    key_prefix: str = "rc",
) -> None:
    """Render one recipe as a Streamlit container with metadata + actions.

    `key_prefix` disambiguates widget keys across pages so multiple cards on
    the same screen don't collide.
    """
    recipe_id = row.get("recipe_id")
    if recipe_id is None or pd.isna(recipe_id):
        return
    rid = int(recipe_id)
    name = str(row.get("name", "")) or "(no name)"

    minutes = row.get("minutes_clean")
    calories = row.get("nutrition_calories")
    difficulty = row.get("difficulty_bucket")
    tags = _coerce_list(row.get("tag_list"))
    diet = _coerce_list(row.get("dietary_tags"))
    ingredients = _coerce_list(row.get("ingredient_list"))
    steps = _coerce_list(row.get("steps"))
    allergens = _coerce_list(row.get("allergen"))

    # Recompute the pantry diff from the ingredient list shown on the card so
    # Browse/My Recipes (which don't carry a `missing_ingredients` column)
    # also get accurate warnings, and the displayed list always agrees with
    # the warning text.
    pantry_norm = {p.lower().strip() for p in profile.pantry}
    missing = [
        ing for ing in ingredients
        if ing and ing.lower().strip() not in pantry_norm
    ]

    is_saved = rid in profile.saved
    current_rating = profile.ratings.get(rid, 0)

    with st.container(border=True):
        # ---------- header ----------
        st.markdown(f"### {name.title()}")
        # n_steps may be missing on search_recipes results; fall back to len(steps).
        n_steps = row.get("n_steps")
        try:
            n_steps_int = int(n_steps) if n_steps is not None and not pd.isna(n_steps) else len(steps)
        except (TypeError, ValueError):
            n_steps_int = len(steps)
        meta_parts: list[str] = []
        diff_badge = _difficulty_badge(difficulty)
        if diff_badge:
            meta_parts.append(f"`{diff_badge}`")
        meta_parts.append(f"`{_format_minutes(minutes)}`")
        meta_parts.append(f"`{_format_calories(calories)}`")
        if n_steps_int > 0:
            meta_parts.append(f"`{n_steps_int} step{'s' if n_steps_int != 1 else ''}`")
        st.markdown(" &nbsp; ".join(meta_parts))

        # ---------- pantry warning ----------
        if missing and profile.pantry:
            preview = ", ".join(missing[:5])
            extra = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            st.warning(
                f"You're missing {len(missing)} ingredient"
                f"{'s' if len(missing) != 1 else ''}: {preview}{extra}",
                icon=":material/shopping_cart:",
            )
        elif profile.pantry and ingredients and not missing:
            st.success("You have everything you need.", icon=":material/check:")

        # ---------- allergen badge (for transparency, model already filtered them) ----------
        if allergens:
            badge = " ".join(f"`{a}`" for a in allergens)
            st.markdown(f"**Contains:** {badge}")

        # ---------- tags + dietary ----------
        chip_line = []
        chip_line.extend(diet)
        chip_line.extend(t for t in tags[:8] if t not in diet)
        if chip_line:
            st.markdown(" ".join(f":gray-badge[{t}]" for t in chip_line))

        # ---------- ingredients (collapsed by default) ----------
        with st.expander(f"Ingredients ({len(ingredients)})"):
            if ingredients:
                cols = st.columns(2)
                for i, ing in enumerate(ingredients):
                    col = cols[i % 2]
                    in_pantry = ing.lower().strip() in pantry_norm
                    if in_pantry:
                        col.markdown(f"- :green[**{ing}**] (in pantry)")
                    else:
                        col.markdown(f"- {ing}")
            else:
                st.caption("(no ingredient list available)")

        # ---------- steps (collapsed by default) ----------
        with st.expander(f"Steps ({len(steps)})"):
            if steps:
                for i, step in enumerate(steps, start=1):
                    text = step.strip()
                    if text:
                        # Steps in the dataset are stored lowercase; capitalize
                        # the first letter for nicer display.
                        text = text[0].upper() + text[1:]
                    st.markdown(f"**{i}.** {text}")
            else:
                st.caption("(no steps available)")

        # ---------- nutrition (collapsed by default) ----------
        with st.expander("Nutrition"):
            # Calories first as a standalone line — it's the only absolute
            # value; the rest are Percent Daily Value (% DV).
            cal_str = _format_calories(calories)
            st.markdown(f"**Calories:** {cal_str}")
            nutri_rows: list[tuple[str, str]] = []
            for col, label in NUTRITION_FIELDS:
                val = row.get(col)
                formatted = _format_pdv(val)
                nutri_rows.append((label, formatted))
            # Show only if we have at least one non-em-dash value alongside
            # calories; otherwise this recipe has no nutrition data at all.
            has_pdv = any(s != "—" for _, s in nutri_rows)
            if has_pdv or cal_str != "—":
                ncols = st.columns(2)
                for i, (label, formatted) in enumerate(nutri_rows):
                    ncols[i % 2].markdown(f"**{label}:** {formatted}")
                st.caption("Percent Daily Value (% DV) based on a 2,000 kcal diet.")
            else:
                st.caption("(no nutrition data available)")

        # ---------- actions ----------
        st.divider()
        save_label = "Saved" if is_saved else "Save"
        save_icon = ":material/bookmark:" if is_saved else ":material/bookmark_border:"
        if st.button(
            save_label,
            icon=save_icon,
            key=f"{key_prefix}_save_{rid}",
            type="secondary" if is_saved else "primary",
            use_container_width=True,
        ):
            if is_saved:
                store.unsave_recipe(profile.id, rid)
                profile.saved.pop(rid, None)
            else:
                store.save_recipe(profile.id, rid)
                profile.saved[rid] = "now"
            st.rerun()

        rate_cols = st.columns([3, 2])
        with rate_cols[0]:
            picked = st.feedback("stars", key=f"{key_prefix}_rate_{rid}")
            if picked is not None:
                new_rating = int(picked) + 1
                if new_rating != current_rating:
                    store.rate_recipe(profile.id, rid, new_rating)
                    profile.ratings[rid] = new_rating
                    st.rerun()
        with rate_cols[1]:
            if current_rating:
                st.markdown(f"Your rating: **{current_rating}★**")


def render_card_grid(
    df: pd.DataFrame,
    profile: UserProfile,
    store: Storage,
    columns: int = 2,
    key_prefix: str = "g",
) -> None:
    """Lay out a DataFrame of recipes as a grid of cards."""
    if df is None or df.empty:
        st.info("No recipes to show.")
        return
    rows = df.to_dict(orient="records")
    for start in range(0, len(rows), columns):
        chunk = rows[start: start + columns]
        cols = st.columns(columns)
        for i, row in enumerate(chunk):
            with cols[i]:
                render_recipe_card(
                    pd.Series(row),
                    profile,
                    store,
                    key_prefix=f"{key_prefix}_{start + i}",
                )
