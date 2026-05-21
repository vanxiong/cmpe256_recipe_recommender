"""Page 2 — Browse the catalog.

Cheap, no model inference: just `RecipeRecommender.search_recipes()` over the
already-aligned recipes DataFrame. Pagination is via Streamlit's native button
group rather than offsets in the URL.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.Home import CURATED_TAGS, get_recommender, get_storage  # noqa: E402
from app.core.ui_components import render_card_grid  # noqa: E402


PAGE_SIZE = 10


def main() -> None:
    st.set_page_config(page_title="Browse", page_icon=":material/search:", layout="wide")

    if "profile_id" not in st.session_state:
        st.warning("Please pick or create a profile first.")
        return

    store = get_storage()
    profile = store.load_profile(st.session_state["profile_id"])
    rec = get_recommender()

    with st.sidebar:
        st.markdown(f"**Profile:** {profile.name}")
        st.divider()
        st.subheader("Filter")
        query = st.text_input("Search by name", placeholder="e.g. pizza, soup, tacos")
        # Pull a small set of useful tags; CURATED_TAGS overlaps the model vocab.
        all_tags = ["(any)"] + sorted(set(CURATED_TAGS))
        tag = st.selectbox("Tag", options=all_tags, index=0)
        difficulty = st.selectbox(
            "Difficulty",
            options=["(any)", "easy", "medium", "hard"],
            index=0,
        )
        sort_keys = list(rec.SORT_OPTIONS.keys())
        sort_by = st.selectbox(
            "Sort by",
            options=sort_keys,
            index=0,
            format_func=lambda k: rec.SORT_OPTIONS[k],
        )

    st.title("Browse recipes")
    st.caption("Search the full catalog. Use **Recommend** for personalized picks.")

    # Pagination state lives in session and resets on a new query/sort.
    state_key = ("browse_state", query, tag, difficulty, sort_by)
    if st.session_state.get("browse_state_key") != state_key:
        st.session_state["browse_state_key"] = state_key
        st.session_state["browse_page"] = 0

    # No limit: pagination slices into the filtered result below, so even an
    # unfiltered browse covering the full catalog stays cheap.
    df_all = rec.search_recipes(
        query=query,
        tag=None if tag == "(any)" else tag,
        difficulty=None if difficulty == "(any)" else difficulty,
        limit=None,
        sort_by=sort_by,
    )

    total = len(df_all)
    if total == 0:
        st.info("No recipes matched. Try a broader query or fewer filters.")
        return

    page = st.session_state["browse_page"]
    max_page = max(0, (total - 1) // PAGE_SIZE)
    start = page * PAGE_SIZE
    end = min(start + PAGE_SIZE, total)
    st.caption(f"Showing {start + 1}–{end} of {total} matches")

    df_page = df_all.iloc[start:end].copy()
    # missing_ingredients isn't computed by search_recipes; add an empty column
    # so the card renderer stays consistent.
    if "missing_ingredients" not in df_page.columns:
        df_page["missing_ingredients"] = [[] for _ in range(len(df_page))]
    render_card_grid(df_page, profile, store, columns=2, key_prefix=f"br_{page}")

    cols = st.columns([1, 2, 1])
    with cols[0]:
        if st.button("◀ Previous", disabled=page == 0, use_container_width=True):
            st.session_state["browse_page"] = max(0, page - 1)
            st.rerun()
    with cols[1]:
        # Jump-to-page input. Streamlit reruns on commit (enter/blur or
        # +/- click); we update the page only when the typed value actually
        # differs from the current page so we don't infinite-loop on rerun.
        jump_cols = st.columns([2, 3])
        with jump_cols[0]:
            jump_to = st.number_input(
                "Jump to page",
                min_value=1,
                max_value=max_page + 1,
                value=page + 1,
                step=1,
                label_visibility="collapsed",
            )
        with jump_cols[1]:
            st.markdown(
                f"<div style='padding-top:8px;'>&nbsp;of&nbsp;<b>{max_page + 1}</b></div>",
                unsafe_allow_html=True,
            )
        if int(jump_to) - 1 != page:
            st.session_state["browse_page"] = int(jump_to) - 1
            st.rerun()
    with cols[2]:
        if st.button("Next ▶", disabled=page >= max_page, use_container_width=True):
            st.session_state["browse_page"] = min(max_page, page + 1)
            st.rerun()


if __name__ == "__main__":
    main()
