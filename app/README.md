# Recipe Recommender App

A Streamlit MVP that wraps the trained two-tower retrieval model into a
multi-profile recipe app. Users create profiles, set preferences, save and
rate recipes, manage a pantry, and get personalized recommendations that
adapt to their interaction history.

## What it does

- **Profile picker / onboarding wizard** — multi-step setup for difficulty,
  favorite cuisines, and allergens. Allergens are a hard filter; the
  recommender will never surface a recipe containing any of them.
- **Personalized recommendations** — top-K recipes from the two-tower model
  with three adaptive paths:
  - *Cold* (no history): popularity ranking biased toward the user's stated
    favorite tags and difficulty, with stated preferences applied as a hard
    filter to keep the first picks on-topic.
  - *Warming* (1–9 positive signals): cold-style user embedding built from
    the user's saves and 4-5 star ratings, fed through the user MLP.
  - *Warm* (10+ positive signals): identical math to warming, with the
    onboarding-tag hard filter dropped — the model now drives the picks.
- **Pantry-aware re-rank** — recipes the user can already make get a soft
  ranking boost. Each card surfaces a "you're missing X, Y, Z" warning or a
  green "you have everything you need" badge.
- **Browse** — search the full catalog by name + tag + difficulty.
- **My Recipes** — separate tabs for saved and rated, with quick actions.
- **Refresh-aware** — every recommend call records its output to
  `recently_shown` so the next click returns different recipes. Wraps
  automatically when it reaches 100 items.

## Quick start

From the project root:

```bash
pip install -r requirements.txt
python -m streamlit run app/Home.py
```

The app opens in your browser at `http://localhost:8501`. First launch
takes ~10s to load the model (~1 GB of tensors); subsequent navigations
within the same Streamlit process are instant thanks to `st.cache_resource`.

### Prerequisites

The app loads these existing artifacts from `artifacts/`:

| File | Purpose |
|---|---|
| `artifacts/two_tower/two_tower_ckpt.pt` | Trained model weights + metadata |
| `artifacts/two_tower/two_tower_features.npz` | item_dense + u_extra matrices |
| `artifacts/two_tower/item_emb_bank.pt` | Precomputed item embeddings |
| `artifacts/recipes_clean.csv` | Recipe metadata (with `allergen` column) |
| `artifacts/ingredient_vocab.csv` | ~15k canonical ingredient names |
| `artifacts/interactions_train.csv` | For item index alignment + popularity |

If any of these are missing, re-run notebooks `01_data_prep.ipynb` and
`02_two_tower.ipynb` first.

## Backend smoke test

The backend is testable in isolation — no Streamlit required:

```bash
python -m app.scripts.smoke_test
```

This exercises every public path: storage CRUD, fuzzy ingredient resolution,
model load, cold / warming scoring branches, allergen filter, pantry
re-rank, and `recently_shown` mechanics. Use this when iterating on the
recommender logic — runs in under a minute and prints all top-10 results.

## Project structure

```
app/
  Home.py                       Landing + onboarding wizard
  pages/
    1_Recommend.py              "Recommend me recipes" page
    2_Browse.py                 Search + tag/difficulty filter
    3_My_Recipes.py             Saved / rated tabs
    4_Settings.py               Preferences + pantry editor
  core/
    profile.py                  UserProfile dataclass
    storage.py                  SQLite persistence (profiles.db)
    recommender.py              RecipeRecommender (model + filters + reranks)
    ingredients.py              Fuzzy resolver (rapidfuzz)
    ui_components.py            render_recipe_card() and grid layout
  data/
    profiles.db                 Auto-created on first run
  scripts/
    smoke_test.py               CLI end-to-end test
```

## How recommendations work

```
Profile (saves/ratings/pantry/allergens/onboarding-prefs)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Step 1: base scores                                       │
│   h == 0  → popularity + tag/difficulty soft bonus        │
│   h >= 1  → cold user-tower forward pass on history       │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Step 2: hard filters                                      │
│   - allergen exclusion (always on)                        │
│   - favorite_tags filter (only while h < 3)               │
│   - difficulty filter   (only while h < 3)                │
│   - drop saved/rated/recently_shown                       │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Step 3: pantry soft re-rank                               │
│   blended = α * z(model_score) + (1-α) * z(pantry_overlap)│
│   α=0.7 default (model dominates, pantry tilts)           │
└──────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Step 4: ε-greedy split of the final K                      │
│   (1−ε)·K  exploit slots → MMR over top-50 by score        │
│       ε·K  explore slots → random from top-500 by score    │
│   Defaults: ε=0.10, λ=0.7                                  │
└──────────────────────────────────────────────────────────┘
        │
        ▼
   Top-K with missing_ingredients column → cards in UI
```

The four sliders on the Recommend page (`How many`, `Diversity vs.
relevance (λ)`, `Exploration (ε)`, `Model vs. pantry`) expose `k`,
`mmr_lambda`, `epsilon`, and `pantry_alpha` so you can sanity-check the
blend visually.

**MMR vs ε-greedy in one line:** MMR diversifies the embedding space
*within* the top-scoring region (intra-list); ε-greedy injects random
items from *outside* the top-scoring region (inter-session). They're
complementary — MMR makes one list look varied, ε-greedy makes
*successive* lists feel fresh.

## Known limitations

- **First model load is ~10–60s** depending on whether the
  `item_emb_bank.pt` cache exists. Cached after the first time.
- **Streamlit reruns can lose `last_recs`** — by design, navigating away and
  back will show the previously fetched recommendations; hit "Recommend me
  recipes" again to refresh.
- **Pantry input is fuzzy-matched** — "evoo" won't match "olive oil"
  because the underlying ingredient vocabulary has no abbreviation
  knowledge. Try the full name if a lookup fails.
- **No image data** — the catalog has no recipe images, so cards are
  text-only.
- **Single-user app** — there's no auth or remote storage; profiles live
  in `app/data/profiles.db` on the local machine.
- **Cold-start tag filter can be too restrictive** — if a user picks very
  niche favorite tags + strict allergens, the initial result set may be
  empty. The recommender retries once with onboarding filters relaxed
  before returning an empty grid.

## Resetting state

To start fresh (delete all profiles, saves, ratings, pantry):

```bash
rm app/data/profiles.db        # bash
del app\data\profiles.db       # Windows
```

The DB is recreated on next launch.
