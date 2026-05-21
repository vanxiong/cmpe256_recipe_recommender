"""Page 1 — Personalized recommendations.

User clicks 'Recommend me recipes', the backend returns top-K via
`RecipeRecommender.recommend_for_profile()`. Saves and ratings persist to
SQLite immediately so the next recommend call already accounts for them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.Home import get_recommender, get_storage  # noqa: E402
from app.core.ui_components import render_card_grid  # noqa: E402


# Hard-cap how big `recently_shown` can get before we trim. Once we cross
# CAP we evict the oldest items down to TRIM_TARGET so the most-recently
# shown picks still stick (sliding window) instead of wiping the whole
# memory at once.
RECENTLY_SHOWN_CAP = 10000
RECENTLY_SHOWN_TRIM_TARGET = 9500


def main() -> None:
    st.set_page_config(page_title="Recommend", page_icon=":material/restaurant:", layout="wide")

    if "profile_id" not in st.session_state:
        st.warning("Please pick or create a profile first.")
        st.page_link("Home.py", label="Go to landing", icon=":material/home:")
        return

    store = get_storage()
    profile = store.load_profile(st.session_state["profile_id"])
    if profile is None:
        st.error("Profile not found. Returning to landing.")
        st.session_state.pop("profile_id", None)
        st.rerun()
        return

    rec = get_recommender()

    # ----- sidebar controls (advanced knobs, sensible defaults) -----
    with st.sidebar:
        st.markdown(f"**Profile:** {profile.name}")
        st.divider()
        st.subheader("Recommend settings")
        k = st.slider("How many", min_value=4, max_value=20, value=10, step=2)
        mmr_lambda = st.slider(
            "Diversity vs. relevance (\u03bb)",
            min_value=0.0, max_value=1.0, value=0.7, step=0.05,
            help="1.0 = pure top-K by relevance. Lower = more variety in the results.",
        )
        epsilon = st.slider(
            "Exploration (\u03b5)",
            min_value=0.0, max_value=0.4, value=0.10, step=0.05,
            help=(
                "Fraction of result slots filled with random items drawn from a "
                "wider pool (top-500 by score). 0 = pure exploit. 0.1 = "
                "about 1 in 10 picks is a surprise. Hard filters still apply."
            ),
        )
        pantry_alpha = st.slider(
            "Model vs. pantry",
            min_value=0.0, max_value=1.0, value=0.7, step=0.05,
            help="1.0 ignores pantry. 0.0 ignores the model. 0.7 = model leads with pantry tilt.",
        )
        st.caption(
            f"History: {profile.history_size()} positive signals  \n"
            f"Recently shown: {len(profile.recently_shown)} / {RECENTLY_SHOWN_CAP}"
        )

    # ----- header -----
    st.title("Recipes picked for you")
    if profile.history_size() == 0:
        st.caption(
            "You haven't saved or rated anything yet — these picks are based on the "
            "preferences you set during onboarding. Save or rate a few and watch the "
            "recommendations adapt."
        )
    else:
        st.caption(
            f"Personalized using your {profile.history_size()} saved / highly-rated recipes."
        )

    # ----- main action -----
    col_btn, col_reset = st.columns([3, 1])
    with col_btn:
        recommend_clicked = st.button(
            "Recommend me recipes",
            icon=":material/auto_awesome:",
            type="primary",
            use_container_width=True,
        )
    with col_reset:
        if st.button(
            "Clear shown history",
            help="Forget what we just showed so we can recycle suggestions.",
            use_container_width=True,
        ):
            store.clear_recently_shown(profile.id)
            profile.recently_shown.clear()
            st.session_state.pop("last_recs", None)
            st.rerun()

    # Trigger a recompute when the button is clicked or there's nothing cached yet.
    if recommend_clicked or "last_recs" not in st.session_state:
        # Sliding-window eviction: when we hit the cap, drop only the oldest
        # rows so the most-recently shown picks still stay masked out.
        if store.count_recently_shown(profile.id) >= RECENTLY_SHOWN_CAP:
            store.trim_recently_shown(profile.id, RECENTLY_SHOWN_TRIM_TARGET)
            profile.recently_shown = store.get_recently_shown_ids(profile.id)

        with st.spinner("Searching the catalog..."):
            df = rec.recommend_for_profile(
                profile,
                k=k,
                mmr_lambda=mmr_lambda,
                pantry_alpha=pantry_alpha,
                epsilon=epsilon,
            )
        # Persist the newly-shown items so subsequent calls give different results.
        store.add_recently_shown(profile.id, df["recipe_id"].dropna().astype(int).tolist())
        st.session_state["last_recs"] = df

    df = st.session_state.get("last_recs")
    if df is None or df.empty:
        st.info("No recipes matched all filters. Try widening allergens or favorite tags in Settings.")
        return

    render_card_grid(df, profile, store, columns=2, key_prefix="rec")


if __name__ == "__main__":
    main()
