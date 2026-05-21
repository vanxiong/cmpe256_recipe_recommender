"""Streamlit entry point — landing page + onboarding wizard.

Once a profile is selected/created, the user navigates to the pages in the
`pages/` folder (Recommend, Browse, My Recipes, Settings) via Streamlit's
built-in left sidebar.

Profile context lives in `st.session_state["profile_id"]`; the recommender
and storage layer live in resource-cached singletons so we only load the
~1 GB of model artifacts once per Streamlit worker.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.ingredients import IngredientResolver  # noqa: E402
from app.core.recommender import RecipeRecommender  # noqa: E402
from app.core.storage import Storage  # noqa: E402


ARTIFACTS_DIR = ROOT / "artifacts"
DB_PATH = Path(__file__).resolve().parent / "data" / "profiles.db"


# Curated subset of the tag vocabulary — surfaces user-friendly cuisine /
# course / dietary-leaning tags only, excluding the mechanical ones like
# "time-to-make", "preparation", "course", "dietary", "equipment".
CURATED_TAGS: list[str] = [
    # cuisines
    "american", "asian", "chinese", "french", "greek", "indian", "italian",
    "japanese", "korean", "mediterranean", "mexican", "middle-eastern",
    "southern-united-states", "southwestern-united-states", "thai", "vietnamese",
    "tex-mex", "cajun", "caribbean", "spanish", "german", "irish",
    # courses
    "main-dish", "side-dishes", "appetizers", "desserts", "snacks",
    "breakfast", "lunch", "dinner-party", "soups-stews", "salads", "beverages",
    # main ingredients
    "chicken", "beef", "pork", "seafood", "fish", "pasta", "rice",
    "vegetables", "fruit", "cheese", "eggs",
    # baked goods / techniques people search for
    "breads", "cookies", "cakes", "pies-and-tarts", "muffins", "pizza",
    "grilling", "slow-cooker", "oven", "no-cook", "stove-top", "one-dish-meal",
    # diets / dietary
    "vegetarian", "vegan", "low-carb", "low-fat", "gluten-free", "dairy-free",
    "healthy",
    # mood
    "kid-friendly", "comfort-food", "spicy", "sweet", "savory",
]


# --------------- cached singletons (one per Streamlit worker) ---------------


@st.cache_resource(show_spinner="Loading recipe model (one-time, ~10s)...")
def get_recommender() -> RecipeRecommender:
    return RecipeRecommender(ARTIFACTS_DIR)


@st.cache_resource(show_spinner="Loading ingredient vocabulary...")
def get_resolver() -> IngredientResolver:
    return IngredientResolver(ARTIFACTS_DIR / "ingredient_vocab.csv")


def get_storage() -> Storage:
    # NOT cached: sqlite3 connections aren't safe across reruns.
    # The connection is cheap (<1ms) so re-opening per page rerun is fine.
    if "_storage" not in st.session_state:
        st.session_state["_storage"] = Storage(DB_PATH)
    return st.session_state["_storage"]


def reset_session() -> None:
    """Forget the active profile (used by 'Switch profile' button)."""
    for k in ("profile_id", "_active_profile_name", "onboarding_step"):
        st.session_state.pop(k, None)
    st.rerun()


# --------------- landing page ---------------


def render_landing() -> None:
    """Shown when no profile is selected. Pick existing or create new."""
    st.title("Recipe Recommender")
    st.caption("Personalized recipe suggestions powered by a two-tower retrieval model.")

    store = get_storage()
    profiles = store.list_profiles()

    if profiles:
        st.subheader("Choose a profile")
        cols = st.columns(min(3, len(profiles)))
        for idx, (pid, name) in enumerate(profiles):
            col = cols[idx % len(cols)]
            with col:
                if st.button(name, key=f"pick_{pid}", use_container_width=True):
                    st.session_state["profile_id"] = pid
                    st.session_state["_active_profile_name"] = name
                    st.rerun()
        st.divider()
        st.markdown("**Or create a new one:**")
    else:
        st.info(
            "No profiles yet. Create your first one to get started — you'll be asked a "
            "few quick questions about your cooking preferences."
        )

    if st.button("Create new profile", type="primary", use_container_width=True):
        st.session_state["onboarding_step"] = 0
        st.session_state["onboarding_draft"] = {
            "name": "",
            "difficulty_prefs": [],
            "favorite_tags": [],
            "allergens": [],
        }
        st.rerun()


# --------------- onboarding wizard ---------------


def render_onboarding() -> None:
    rec = get_recommender()
    store = get_storage()
    draft = st.session_state["onboarding_draft"]
    step = st.session_state["onboarding_step"]

    st.title("Welcome — let's set up your profile")
    st.progress((step + 1) / 4)

    if step == 0:
        st.subheader("Step 1 of 4 — Your name")
        st.caption("This is just for telling profiles apart on the picker screen.")
        name = st.text_input("Profile name", value=draft["name"], placeholder="e.g. Alex")
        col_back, col_next = st.columns(2)
        with col_back:
            if st.button("Cancel"):
                st.session_state.pop("onboarding_step", None)
                st.rerun()
        with col_next:
            if st.button("Next", type="primary", disabled=not name.strip()):
                if store.profile_exists(name.strip()):
                    st.error(f"A profile named {name.strip()!r} already exists.")
                else:
                    draft["name"] = name.strip()
                    st.session_state["onboarding_step"] = 1
                    st.rerun()

    elif step == 1:
        st.subheader("Step 2 of 4 — Difficulty")
        st.caption("What kind of recipes do you want to see? You can pick more than one.")
        choices = rec.known_difficulties()
        # UI shows "normal" but stores "medium" to match difficulty_bucket values.
        labels = {"easy": "Easy", "medium": "Normal", "hard": "Hard"}
        selected = []
        cols = st.columns(len(choices))
        for c, diff in enumerate(choices):
            with cols[c]:
                if st.checkbox(
                    labels.get(diff, diff.capitalize()),
                    value=(diff in draft["difficulty_prefs"]),
                    key=f"diff_{diff}",
                ):
                    selected.append(diff)
        col_back, col_next = st.columns(2)
        with col_back:
            if st.button("Back"):
                st.session_state["onboarding_step"] = 0
                st.rerun()
        with col_next:
            if st.button("Next", type="primary", disabled=len(selected) == 0):
                draft["difficulty_prefs"] = selected
                st.session_state["onboarding_step"] = 2
                st.rerun()

    elif step == 2:
        st.subheader("Step 3 of 4 — Favorite food types")
        st.caption(
            "Pick a few categories you'd like to see right away — cuisines, courses, "
            "ingredients you love. You can edit these later in Settings."
        )
        selected = st.multiselect(
            "Favorite tags",
            options=CURATED_TAGS,
            default=draft["favorite_tags"],
            placeholder="Search for tags (e.g. mexican, breakfast, slow-cooker)",
        )
        col_back, col_next = st.columns(2)
        with col_back:
            if st.button("Back"):
                st.session_state["onboarding_step"] = 1
                st.rerun()
        with col_next:
            if st.button("Next", type="primary"):
                draft["favorite_tags"] = selected
                st.session_state["onboarding_step"] = 3
                st.rerun()

    elif step == 3:
        st.subheader("Step 4 of 4 — Allergens")
        st.caption(
            "We'll **never** recommend a recipe containing any of these. "
            "Leave empty if you have none."
        )
        selected = st.multiselect(
            "Allergens to avoid",
            options=rec.known_allergens(),
            default=draft["allergens"],
            placeholder="Pick any that apply",
        )
        col_back, col_next = st.columns(2)
        with col_back:
            if st.button("Back"):
                st.session_state["onboarding_step"] = 2
                st.rerun()
        with col_next:
            if st.button("Finish", type="primary"):
                draft["allergens"] = selected
                pid = store.create_profile(
                    name=draft["name"],
                    difficulty_prefs=draft["difficulty_prefs"],
                    favorite_tags=draft["favorite_tags"],
                    allergens=draft["allergens"],
                )
                st.session_state["profile_id"] = pid
                st.session_state["_active_profile_name"] = draft["name"]
                st.session_state.pop("onboarding_step", None)
                st.session_state.pop("onboarding_draft", None)
                st.success(f"Profile {draft['name']!r} created — you're ready to cook!")
                st.balloons()
                st.rerun()


# --------------- main-screen home (after profile selected) ---------------


def render_home(profile) -> None:
    st.title(f"Hi {profile.name} — what's for dinner?")
    st.caption(
        "Use the **Recommend** page in the sidebar to get personalized picks, "
        "**Browse** to explore the catalog, **My Recipes** to revisit what you've "
        "saved or rated, and **Settings** to tune your preferences and pantry."
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("Saved recipes", len(profile.saved))
    with col_b:
        st.metric("Rated recipes", len(profile.ratings))
    with col_c:
        st.metric("Pantry items", len(profile.pantry))

    st.divider()

    cols = st.columns([1, 1, 1, 1])
    with cols[0]:
        st.page_link("pages/1_Recommend.py", label="Get recommendations", icon=":material/restaurant:")
    with cols[1]:
        st.page_link("pages/2_Browse.py", label="Browse catalog", icon=":material/search:")
    with cols[2]:
        st.page_link("pages/3_My_Recipes.py", label="My recipes", icon=":material/bookmark:")
    with cols[3]:
        st.page_link("pages/4_Settings.py", label="Settings", icon=":material/settings:")

    st.divider()
    if st.button("Switch profile"):
        reset_session()


# --------------- main router ---------------


def main() -> None:
    st.set_page_config(
        page_title="Recipe Recommender",
        page_icon=":material/restaurant:",
        layout="wide",
        initial_sidebar_state="auto",
    )

    if "onboarding_step" in st.session_state:
        render_onboarding()
        return

    if "profile_id" not in st.session_state:
        render_landing()
        return

    store = get_storage()
    profile = store.load_profile(st.session_state["profile_id"])
    if profile is None:
        # Stale id from a deleted profile -> reset.
        reset_session()
        return

    # Keep the profile name in the sidebar so users always know who's active.
    with st.sidebar:
        st.markdown(f"**Profile:** {profile.name}")
        if st.button("Switch profile", key="sb_switch", use_container_width=True):
            reset_session()

    render_home(profile)


if __name__ == "__main__":
    main()
