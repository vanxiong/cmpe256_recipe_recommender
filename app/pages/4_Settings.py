"""Page 4 — Settings.

Lets the user edit:
  * difficulty preferences
  * favorite tags
  * allergens (HARD filter — be careful with this one)
  * pantry inventory (free-text + fuzzy resolver -> canonical names)

All changes write through to SQLite immediately on submit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.Home import CURATED_TAGS, get_recommender, get_resolver, get_storage, reset_session  # noqa: E402


def main() -> None:
    st.set_page_config(page_title="Settings", page_icon=":material/settings:", layout="wide")

    if "profile_id" not in st.session_state:
        st.warning("Please pick or create a profile first.")
        return

    store = get_storage()
    profile = store.load_profile(st.session_state["profile_id"])
    if profile is None:
        st.error("Profile not found.")
        return

    rec = get_recommender()
    resolver = get_resolver()

    # Honor a queued clear of the pantry text input from the previous run.
    # Streamlit forbids mutating a widget's session_state value AFTER the
    # widget has been instantiated in the same run, so we use a flag set by
    # the "Add to pantry" handler and apply it here, BEFORE the text_input.
    if st.session_state.pop("_clear_pantry_query", False):
        st.session_state["pantry_query"] = ""

    with st.sidebar:
        st.markdown(f"**Profile:** {profile.name}")

    st.title("Settings")
    st.caption("Edit your preferences and pantry. Changes take effect on the next 'Recommend'.")

    # =============== Preferences ===============
    st.subheader("Preferences")
    with st.form("prefs_form"):
        diff_labels = {"easy": "Easy", "medium": "Normal", "hard": "Hard"}
        col_d, col_t, col_a = st.columns(3)

        with col_d:
            st.markdown("**Difficulty**")
            diff_selected = []
            for d in rec.known_difficulties():
                if st.checkbox(
                    diff_labels.get(d, d.capitalize()),
                    value=(d in profile.difficulty_prefs),
                    key=f"set_diff_{d}",
                ):
                    diff_selected.append(d)

        with col_t:
            st.markdown("**Favorite tags**")
            tag_selected = st.multiselect(
                "Favorite tags",
                options=CURATED_TAGS,
                default=[t for t in profile.favorite_tags if t in CURATED_TAGS],
                label_visibility="collapsed",
            )

        with col_a:
            st.markdown("**Allergens (hard filter)**")
            known_allergens = rec.known_allergens()
            allergen_default = [a for a in profile.allergens if a in known_allergens]
            allergen_selected = st.multiselect(
                "Allergens",
                options=known_allergens,
                default=allergen_default,
                label_visibility="collapsed",
                help="Recipes containing any of these will NEVER be shown.",
            )

        if st.form_submit_button("Save preferences", type="primary"):
            store.update_preferences(
                profile.id,
                difficulty_prefs=diff_selected,
                favorite_tags=tag_selected,
                allergens=allergen_selected,
            )
            st.session_state.pop("last_recs", None)
            st.success("Preferences updated.")
            st.rerun()

    st.divider()

    # =============== Pantry ===============
    st.subheader("Pantry")
    st.caption(
        "Ingredients you have on hand. Recipes that use what you already own get a "
        "small ranking boost, and we warn you about anything you're missing."
    )

    # --- current items ---
    if profile.pantry:
        st.markdown(f"**{len(profile.pantry)} items:**")
        items = sorted(profile.pantry)
        # Render as a chip strip with a delete button on each.
        chips_per_row = 4
        for start in range(0, len(items), chips_per_row):
            chunk = items[start: start + chips_per_row]
            cols = st.columns(chips_per_row)
            for i, item in enumerate(chunk):
                with cols[i]:
                    if st.button(
                        f"× {item}",
                        key=f"rm_pantry_{item}",
                        use_container_width=True,
                        help="Click to remove",
                    ):
                        store.remove_pantry_item(profile.id, item)
                        st.session_state.pop("last_recs", None)
                        st.rerun()
    else:
        st.info("Your pantry is empty. Add ingredients below.")

    # --- add new item(s) ---
    st.markdown("**Add ingredients**")
    st.caption("Tip: enter several at once, separated by commas — e.g. `salt, pepper, olive oil`.")
    # Wrap input + button in a form so the typed value is committed atomically
    # on submit. Without a form, st.text_input's value only commits on blur,
    # which means clicking the button in the same DOM event misses the commit.
    with st.form(key="pantry_lookup_form", clear_on_submit=False, border=False):
        add_col, btn_col = st.columns([3, 1])
        with add_col:
            query = st.text_input(
                "Type ingredient(s)",
                placeholder="e.g. olive oil, chicken breast, paprika",
                key="pantry_query",
                label_visibility="collapsed",
            )
        with btn_col:
            add_clicked = st.form_submit_button(
                "Look up", icon=":material/search:", use_container_width=True
            )

    # Build a preview of suggestions for every comma-separated token. We keep
    # the whole preview in session_state so the multiselect below can survive
    # a rerun (e.g. when the user toggles a chip).
    if add_clicked and query.strip():
        tokens = [t.strip() for t in query.split(",") if t.strip()]
        per_token: list[dict] = []
        already_in_pantry = {p.lower() for p in profile.pantry}
        for tok in tokens:
            sugg = resolver.suggestions(tok, limit=5)
            per_token.append({
                "token": tok,
                "suggestions": sugg,  # list[(canonical, score)]
                "skipped_existing": [
                    s for s, _ in sugg if s.lower() in already_in_pantry
                ],
            })
        st.session_state["_pantry_preview"] = per_token

    preview: list[dict] | None = st.session_state.get("_pantry_preview")
    if preview:
        # Per-token status header — quick scan to confirm fuzzy matches looked sensible.
        existing_pantry = {p.lower() for p in profile.pantry}
        default_selected: list[str] = []
        all_candidates: list[str] = []
        for item in preview:
            tok = item["token"]
            sugg = item["suggestions"]
            if not sugg:
                st.warning(f"`{tok}` — no match found", icon=":material/help:")
                continue
            top_name, top_score = sugg[0]
            if top_name.lower() in existing_pantry:
                st.info(
                    f"`{tok}` → **{top_name}** ({top_score:.0f}%) — already in pantry",
                    icon=":material/check_circle:",
                )
            elif top_score >= 85:
                st.success(
                    f"`{tok}` → **{top_name}** ({top_score:.0f}%)",
                    icon=":material/check:",
                )
            elif top_score >= 70:
                st.info(
                    f"`{tok}` → **{top_name}** ({top_score:.0f}%) — please confirm",
                    icon=":material/help:",
                )
            else:
                st.warning(
                    f"`{tok}` → closest: **{top_name}** ({top_score:.0f}%) — likely wrong",
                    icon=":material/warning:",
                )
            # Pre-select the top match per token (unless it's already in pantry).
            if top_name.lower() not in existing_pantry and top_name not in default_selected:
                default_selected.append(top_name)
            for name, _ in sugg:
                if name not in all_candidates:
                    all_candidates.append(name)

        if all_candidates:
            st.markdown("**Pick what to add** (top match for each preselected; toggle as needed):")
            selected = st.multiselect(
                "Ingredients to add",
                options=all_candidates,
                default=default_selected,
                label_visibility="collapsed",
                format_func=lambda x: (
                    f"{x} (already in pantry)" if x.lower() in existing_pantry else x
                ),
            )
            # Filter out anything already in pantry — safe-no-op but cleaner UX.
            to_add = [s for s in selected if s.lower() not in existing_pantry]

            add_col2, cancel_col = st.columns([3, 1])
            with add_col2:
                label = (
                    f"Add {len(to_add)} ingredient{'s' if len(to_add) != 1 else ''} to pantry"
                    if to_add else "Nothing new to add"
                )
                if st.button(
                    label,
                    type="primary",
                    use_container_width=True,
                    disabled=not to_add,
                ):
                    store.add_pantry_items(profile.id, to_add)
                    st.session_state.pop("_pantry_preview", None)
                    st.session_state.pop("last_recs", None)
                    st.session_state["_clear_pantry_query"] = True
                    st.rerun()
            with cancel_col:
                if st.button("Cancel", use_container_width=True):
                    st.session_state.pop("_pantry_preview", None)
                    st.rerun()
        else:
            if st.button("Clear", use_container_width=True):
                st.session_state.pop("_pantry_preview", None)
                st.rerun()

    # --- clear all pantry items ---
    if profile.pantry:
        st.divider()
        if st.button("Clear entire pantry", icon=":material/delete:"):
            store.clear_pantry(profile.id)
            st.session_state.pop("last_recs", None)
            st.rerun()

    # =============== Danger zone ===============
    st.divider()
    st.subheader("Profile management")
    danger_cols = st.columns([1, 1])
    with danger_cols[0]:
        if st.button("Switch profile", use_container_width=True):
            reset_session()
    with danger_cols[1]:
        with st.popover("Delete this profile", use_container_width=True):
            st.warning(
                f"This will permanently delete '{profile.name}' and all its saves, "
                "ratings, and pantry data. This cannot be undone."
            )
            if st.button("Yes, delete it", type="primary"):
                store.delete_profile(profile.id)
                reset_session()


if __name__ == "__main__":
    main()
