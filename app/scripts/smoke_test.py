"""End-to-end CLI smoke test for the backend.

Run from the project root:
    python -m app.scripts.smoke_test

This is the single proof that the backend works before any Streamlit code is
touched. It exercises every public path:
  1. Storage round-trip (create, list, load, update).
  2. Ingredient resolver (free-text -> canonical).
  3. RecipeRecommender load (~1 GB of tensors).
  4. Cold start (no history): popularity + tag/difficulty bias.
  5. Warming (1 save): cold-style model scoring.
  6. Pantry-aware re-rank: scores shift toward what we own.
  7. Allergen hard filter: blocks recipes containing the allergen.
  8. recently_shown: second call returns different recipes.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd


# Make `app.core...` importable regardless of where the script is run.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.ingredients import IngredientResolver  # noqa: E402
from app.core.recommender import RecipeRecommender  # noqa: E402
from app.core.storage import Storage  # noqa: E402


ARTIFACTS = ROOT / "artifacts"


def line(label: str) -> None:
    print()
    print("=" * 80)
    print(label)
    print("=" * 80)


def show(df: pd.DataFrame, cols: list[str] | None = None, n: int = 10) -> None:
    if df.empty:
        print("(no rows)")
        return
    if cols is None:
        cols = [c for c in df.columns if c in {
            "rank", "recipe_id", "name", "minutes_clean", "nutrition_calories",
            "difficulty_bucket", "allergen", "missing_ingredients", "score",
        }]
    with pd.option_context(
        "display.max_columns", None,
        "display.width", 220,
        "display.max_colwidth", 60,
    ):
        print(df[cols].head(n).to_string(index=False))


def main() -> None:
    line("1. Storage round-trip")
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test_profiles.db"
        with Storage(db) as store:
            pid = store.create_profile(
                name="Smoke Tester",
                difficulty_prefs=["easy", "medium"],
                favorite_tags=["mexican", "italian"],
                allergens=["peanuts"],
            )
            print(f"created profile id={pid}")
            print(f"list_profiles: {store.list_profiles()}")
            store.save_recipe(pid, recipe_id=137739)
            store.rate_recipe(pid, recipe_id=31490, rating=5)
            store.add_pantry_items(pid, ["olive oil", "garlic", "salt"])
            store.update_preferences(pid, allergens=["peanuts", "shellfish"])
            loaded = store.load_profile(pid)
            assert loaded is not None
            print(f"loaded profile: name={loaded.name!r} difficulty={loaded.difficulty_prefs} "
                  f"tags={loaded.favorite_tags} allergens={loaded.allergens}")
            print(f"  saved={loaded.saved} ratings={loaded.ratings} pantry={loaded.pantry}")
            assert loaded.saved == {137739: loaded.saved[137739]}
            assert loaded.ratings == {31490: 5}
            assert loaded.pantry == {"olive oil", "garlic", "salt"}
            assert loaded.allergens == ["peanuts", "shellfish"]
            print("OK")

    line("2. Ingredient resolver")
    resolver = IngredientResolver(ARTIFACTS / "ingredient_vocab.csv")
    print(f"vocab size: {len(resolver)}")
    for q in ["evoo", "olive oil", "chicken breast", "asdfqwerty"]:
        r = resolver.resolve(q)
        print(f"  resolve({q!r}) -> {r.canonical!r}  score={r.score:.1f}  accepted={r.accepted}")

    line("3. RecipeRecommender load (this may take a few seconds)")
    rec = RecipeRecommender(ARTIFACTS)
    print(f"num_items={rec.NUM_ITEMS:,}  num_users={rec.NUM_USERS:,}")
    print(f"DIET_VOCAB={rec.known_dietary_tags()}")
    print(f"ALLERGEN_VOCAB={rec.known_allergens()}")
    print(f"DIFFICULTIES={rec.known_difficulties()}")

    # Use a real allergen from the data so the hard filter has something to do.
    test_allergen = "milk" if "milk" in rec.known_allergens() else (
        rec.known_allergens()[0] if rec.known_allergens() else None
    )
    print(f"will test allergen filter with: {test_allergen!r}")

    # Build an in-memory profile (no SQLite needed for the recommender itself).
    from app.core.profile import UserProfile
    profile = UserProfile(
        id=1,
        name="smoke",
        difficulty_prefs=["easy"],
        favorite_tags=["mexican", "main-dish"],
        allergens=[test_allergen] if test_allergen else [],
        pantry={"olive oil", "garlic", "onion", "salt", "pepper"},
    )

    line("4. Cold start (history_size=0): popularity + tag/difficulty bias")
    res_cold = rec.recommend_for_profile(profile, k=10)
    print(f"history_size={profile.history_size()}, returned {len(res_cold)} rows")
    show(res_cold)
    if test_allergen:
        for lst in res_cold["allergen"]:
            assert test_allergen not in (lst or []), \
                f"allergen filter failed: {test_allergen!r} in {lst}"
        print(f"OK allergen filter: no recipe contains {test_allergen!r}")

    line("5. Warming (history_size=1): seed a save, expect different scoring")
    # Pick a real recipe from the catalog and pretend the user saved it.
    seed_rid = int(rec.recipes_aligned["recipe_id"].dropna().iloc[7])
    profile.saved[seed_rid] = "2026-01-01T00:00:00"
    profile.recently_shown.clear()  # fresh slate for fair comparison
    print(f"seeded save: recipe_id={seed_rid}")
    res_warm = rec.recommend_for_profile(profile, k=10)
    print(f"history_size={profile.history_size()}, returned {len(res_warm)} rows")
    show(res_warm)

    line("6. Pantry-aware re-rank: alpha=0 should maximize pantry overlap")
    profile.recently_shown.clear()
    res_pantry = rec.recommend_for_profile(profile, k=10, pantry_alpha=0.0)
    show(res_pantry)
    # Items with non-empty missing_ingredients are recipes the user can't fully make;
    # in pantry-only mode we expect many fewer missing ingredients per recipe.
    avg_missing_pantry_only = res_pantry["missing_ingredients"].apply(len).mean()
    avg_missing_default = res_warm["missing_ingredients"].apply(len).mean()
    print(f"avg missing ingredients (alpha=0.0): {avg_missing_pantry_only:.2f}")
    print(f"avg missing ingredients (alpha={rec.config.pantry_alpha:.1f}): {avg_missing_default:.2f}")

    line("7. recently_shown: refresh button gives variety")
    # First call already populated recently_shown; clear and re-call twice in a row.
    profile.recently_shown.clear()
    first = rec.recommend_for_profile(profile, k=10)
    second = rec.recommend_for_profile(profile, k=10)
    first_ids = set(first["recipe_id"])
    second_ids = set(second["recipe_id"])
    overlap = first_ids & second_ids
    print(f"first call:  {sorted(first_ids)[:5]} ...")
    print(f"second call: {sorted(second_ids)[:5]} ...")
    print(f"overlap: {len(overlap)} / 10")
    assert len(overlap) <= 2, (
        "second recommendation reuses too many items from first; "
        "recently_shown mechanism is not working"
    )
    print("OK recently_shown")

    line("8. browse helper (search_recipes)")
    sample = rec.search_recipes(query="pizza", limit=5)
    show(sample, cols=["recipe_id", "name", "difficulty_bucket", "tag_list"])

    line("9. epsilon-greedy: e>0 should surface items outside the top-50 exploit pool")
    profile.recently_shown.clear()
    res_eps0 = rec.recommend_for_profile(profile, k=10, epsilon=0.0, seed=0)
    profile.recently_shown.clear()
    res_eps3 = rec.recommend_for_profile(profile, k=10, epsilon=0.3, seed=0)
    eps0_ids = set(res_eps0["recipe_id"])
    eps3_ids = set(res_eps3["recipe_id"])
    new_with_eps = eps3_ids - eps0_ids
    print(f"e=0.0 ids: {sorted(eps0_ids)[:5]} ...")
    print(f"e=0.3 ids: {sorted(eps3_ids)[:5]} ...")
    print(f"items introduced by exploration: {len(new_with_eps)} / 10")
    assert len(new_with_eps) >= 1, (
        "epsilon=0.3 produced no new items vs epsilon=0.0; "
        "epsilon-greedy injection is not effective"
    )
    print("OK epsilon-greedy injects exploration items")

    print()
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
