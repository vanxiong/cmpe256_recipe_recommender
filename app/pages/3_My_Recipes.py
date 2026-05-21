"""Page 3 — My Recipes.

Two tabs: Saved and Rated. Reuses the card renderer so all actions
(save/unsave, re-rate) work uniformly with the rest of the app.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.Home import get_recommender, get_storage  # noqa: E402
from app.core.ui_components import render_card_grid  # noqa: E402


def _rows_for_recipe_ids(rec, recipe_ids: list[int]) -> pd.DataFrame:
    """Build a DataFrame of recipe rows in the given order (skipping missing)."""
    if not recipe_ids:
        return pd.DataFrame()
    rows = []
    for rid in recipe_ids:
        row = rec.get_recipe_row(int(rid))
        if row is not None:
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).reset_index(drop=True)
    df["missing_ingredients"] = [[] for _ in range(len(df))]
    return df


def main() -> None:
    st.set_page_config(page_title="My Recipes", page_icon=":material/bookmark:", layout="wide")

    if "profile_id" not in st.session_state:
        st.warning("Please pick or create a profile first.")
        return

    store = get_storage()
    profile = store.load_profile(st.session_state["profile_id"])
    rec = get_recommender()

    with st.sidebar:
        st.markdown(f"**Profile:** {profile.name}")

    st.title("My recipes")
    st.caption("Everything you've saved or rated. Actions here update your recommendations.")

    tab_saved, tab_rated = st.tabs([
        f"Saved ({len(profile.saved)})",
        f"Rated ({len(profile.ratings)})",
    ])

    with tab_saved:
        if not profile.saved:
            st.info(
                "You haven't saved any recipes yet. Use **Recommend** or **Browse** to "
                "find some you like."
            )
        else:
            # Newest-saved first.
            saved_sorted = sorted(profile.saved.items(), key=lambda kv: kv[1], reverse=True)
            df = _rows_for_recipe_ids(rec, [rid for rid, _ in saved_sorted])
            render_card_grid(df, profile, store, columns=2, key_prefix="mine_s")

    with tab_rated:
        if not profile.ratings:
            st.info(
                "You haven't rated any recipes yet. Tap the stars on any recipe card "
                "to rate it."
            )
        else:
            # Highest rating first; show all 1–5 ratings.
            rated_sorted = sorted(profile.ratings.items(), key=lambda kv: -kv[1])
            df = _rows_for_recipe_ids(rec, [rid for rid, _ in rated_sorted])
            render_card_grid(df, profile, store, columns=2, key_prefix="mine_r")


if __name__ == "__main__":
    main()
