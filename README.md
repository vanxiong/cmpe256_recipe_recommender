# Recipe Recommender

> A two-tower neural retrieval system for recipes, trained on the Food.com
> dataset (~178k recipes, ~1.1M ratings) and wrapped in a Streamlit app
> that handles cold-start onboarding, dietary/allergen filters, a pantry
> inventory, and MMR diversity reranking.

Built for **CMPE 256 — Large-Scale Analytics** at San José State University.

---

## What's in this repo

```
notebooks/
  01_data_prep.ipynb     Cleans Food.com CSVs into model-ready feature tables
  02_two_tower.ipynb     Trains the two-tower retrieval model in PyTorch
  03_recommender.ipynb   Inference + MMR + cold-start exploration (notebook form)
app/
  Streamlit application — see app/README.md for the full app guide
artifacts/
  Outputs from notebooks 01 + 02 (CSVs + trained PyTorch checkpoint).
  Gitignored; regenerated locally.
data/
  Where the raw Food.com dataset goes. Gitignored; download from Kaggle.
```

The dataset, derived feature tables, and trained model are **not
committed** to the repo (combined size > 2 GB and individual files
exceed GitHub's 100 MB hard limit). A fresh clone is small; you
regenerate everything locally with the notebooks.

---

## Quick start

End-to-end setup: clone → install → download Kaggle data → run notebook
01 → run notebook 02 → launch app. Expect ~15 minutes of wall time on a
recent GPU, mostly in step 4 (training).

### 1. Clone + install

```bash
git clone <this-repo-url>
cd CMPE256_Project
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.x, pandas 2.x. A CUDA GPU is strongly
recommended for training (step 4); inference and the app itself run fine
on CPU.

### 2. Download the Food.com dataset from Kaggle

The project uses the **Food.com Recipes and Interactions** dataset:

- https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions

You'll need a (free) Kaggle account. Two ways to grab it:

**A. Web UI** — Click "Download" on the Kaggle page, then unzip the
archive into the `data/` folder of this repo.

**B. Kaggle CLI** — One-liner once you have `~/.kaggle/kaggle.json`
configured (see [Kaggle API docs](https://github.com/Kaggle/kaggle-api)):

```bash
pip install kaggle
kaggle datasets download -d shuyangli94/food-com-recipes-and-user-interactions -p data/ --unzip
```

After unzipping you should see (~900 MB total):

```
data/
  RAW_recipes.csv         # ~280 MB
  RAW_interactions.csv    # ~330 MB
  PP_recipes.csv          # ~200 MB  (preprocessed by the dataset authors)
  PP_users.csv            # ~13 MB
  interactions_train.csv  # ~27 MB
  interactions_test.csv
  interactions_validation.csv
  ingr_map.pkl
```

### 3. Build the feature tables (notebook 01)

```bash
jupyter notebook notebooks/01_data_prep.ipynb
```

Run all cells top to bottom. Takes ~3 minutes on a laptop and writes the
following into `artifacts/`:

| Output | Size | Purpose |
| --- | --- | --- |
| `artifacts/recipes_clean.csv` | ~290 MB | Cleaned recipes with parsed nutrition, ingredients, tags, allergens, techniques |
| `artifacts/users_clean.csv` | ~35 MB | Per-user aggregates computed from the training split only (no leakage) |
| `artifacts/ingredient_vocab.csv` | ~340 KB | ~15k canonical ingredient names |
| `artifacts/tag_vocab.csv` | ~7 KB | Top-400 multi-hot tags |
| `artifacts/interactions_{train,validation,test}.csv` | ~28 MB total | Reindexed splits |

### 4. Train the two-tower model (notebook 02)

```bash
jupyter notebook notebooks/02_two_tower.ipynb
```

This trains the retrieval model end-to-end. Approximate runtimes:

| Hardware | Time |
| --- | --- |
| RTX 5090 / 4090 | ~10 min |
| RTX 3060 / 4060 laptop GPU | ~25 min |
| Apple M-series (MPS backend) | ~40 min |
| CPU only | several hours — not recommended |

Output lands in `artifacts/two_tower/` (~1.1 GB total):

| Output | Size | Purpose |
| --- | --- | --- |
| `two_tower_ckpt.pt` | ~400 MB | Model weights + hyperparameters + index metadata |
| `two_tower_features.npz` | ~330 MB | Precomputed dense feature matrices (per-item, per-user) |
| `item_emb_bank.pt` | ~350 MB | All item embeddings (auto-built on first app launch if missing) |

> Note: `item_emb_bank.pt` is technically derived from `two_tower_ckpt.pt`
> and `two_tower_features.npz`. The app rebuilds it on first run if it
> doesn't exist, so deleting just that file is harmless.

### 5. Launch the app

```bash
python -m streamlit run app/Home.py
```

The app opens at `http://localhost:8501`. First load takes ~10s while the
~1 GB of model artifacts hydrates; after that, navigations are instant.

See **[`app/README.md`](app/README.md)** for the full app feature guide,
recommendation pipeline diagram, smoke-test instructions, and project
structure inside `app/`.

### Resetting state

The app stores per-profile data in `app/data/profiles.db` (gitignored).
To start fresh:

```bash
rm app/data/profiles.db          # macOS / Linux
del app\data\profiles.db         # Windows
```

The DB is recreated on next launch.

---

## What the model does

The retrieval engine is a **two-tower neural network**:

- **Item tower** consumes a recipe id embedding plus dense features
  (log-minutes, log-step-count, log-ingredient-count, nutrition,
  difficulty bucket, multi-hot dietary tags, top-400 multi-hot tags,
  multi-hot cooking techniques).
- **User tower** consumes a user id embedding plus per-user dense
  aggregates computed from the training split (log interaction count,
  mean rating, cooking-technique exposure vector).
- Both towers are MLPs projecting to a 256-dim shared embedding space.
- Training uses **in-batch InfoNCE** with negative sampling. The
  embedding bank is precomputed once and recommendations become a single
  user-tower forward pass + scoring against all items.

The trained model reaches **Recall@10 ≈ 0.22 (sampled, 1+99 negatives)**
on the held-out test split. The notebooks document the full training
loop, ablations, and decisions (e.g. why user-side tag exposure hurt
recall, why rating-weighted loss was a wash, why we ended up *not* using
hard negative mining).

At inference time (in `app/core/recommender.py`) the model output is
augmented with:

- **Allergen hard filter** — recipes containing the user's listed
  allergens are dropped before MMR. Safety-critical, never a soft signal.
- **Onboarding tag/difficulty hard filter** — applied only while the
  user has fewer than ~3 positive interactions, so cold-start picks stay
  on-topic.
- **Pantry soft re-rank** — model scores are blended (z-scored) with a
  per-item ingredient-overlap score. Recipes the user can make get a
  ranking bump, but the model can still surface a recipe the user is one
  ingredient short of.
- **MMR diversity rerank (λ)** — greedy reranking from a top-50 pool to
  trade off relevance vs. embedding redundancy. The slider lets the user
  pick anything from pure exploit (λ=1) to high diversity (λ≈0.3).
- **ε-greedy random injection (ε)** — reserves `ε·K` of the final K
  slots for items drawn at random from the top-500 by score, so the
  recommender occasionally surfaces recipes outside the top-50 exploit
  pool. Complementary to MMR: MMR handles intra-list embedding
  diversity, ε-greedy handles inter-session exploration of the score
  distribution. Hard filters still apply, so exploration never violates
  allergen/dietary constraints. (A full contextual bandit with online
  per-arm updates is the natural future-work extension.)
- **Recently-shown mask** — every recommend call remembers what it
  showed (sliding window of 10k items), so repeated clicks return fresh
  picks.

The cold-start branch (h=0, no saves or ratings) bypasses the model and
uses **popularity ranked within the user's selected favorite tags and
difficulty**, biased by the onboarding answers. Once the user has even
1–2 saves / high ratings, the cold-style user tower kicks in.

---

## App features (in brief)

- Multi-profile (create / switch / delete), all local SQLite.
- 4-step onboarding: name → difficulty → favorite cuisines → allergens.
- Personalized recommend page with four sliders (count, MMR λ, exploration ε, pantry α).
- Browse the full catalog by name + tag + difficulty.
- Save, rate (1–5 stars), and revisit history.
- Pantry editor with fuzzy ingredient matching (rapidfuzz). Recipes
  surface a green "you have everything" or a "you're missing X, Y, Z"
  warning per card.
- Full recipe view: ingredients (with in-pantry highlighting) and
  numbered cooking steps.

See **[`app/README.md`](app/README.md)** for screenshots and the full
detail.

---

## Repository layout

Items marked **[gitignored]** are NOT in the repo and must be generated
locally (per the Quick start above). Everything else is committed.

```
CMPE256_Project/
├── README.md                ← you are here
├── requirements.txt
├── .gitignore
├── data/                    ← [gitignored] Food.com dataset from Kaggle
│   └── .gitkeep             ← placeholder so the folder exists after clone
├── notebooks/
│   ├── 01_data_prep.ipynb
│   ├── 02_two_tower.ipynb
│   └── 03_recommender.ipynb
├── artifacts/               ← [gitignored contents] regenerated by notebook 01
│   ├── recipes_clean.csv         [gitignored]  (~290 MB)
│   ├── users_clean.csv           [gitignored]  (~35 MB)
│   ├── ingredient_vocab.csv      [gitignored]
│   ├── tag_vocab.csv             [gitignored]
│   ├── interactions_*.csv        [gitignored]
│   └── two_tower/                ← [gitignored contents] regenerated by notebook 02
│       ├── two_tower_ckpt.pt        [gitignored]  (~400 MB)
│       ├── two_tower_features.npz   [gitignored]  (~330 MB)
│       └── item_emb_bank.pt         [gitignored]  (~350 MB, auto-rebuilt)
├── app/
│   ├── README.md            ← app-focused doc
│   ├── Home.py              ← Streamlit landing + onboarding
│   ├── pages/               ← Recommend / Browse / My Recipes / Settings
│   ├── core/                ← Model loader, storage, ingredients, UI components
│   ├── scripts/             ← Backend smoke test
│   └── data/
│       └── profiles.db      ← [gitignored] auto-created on first app launch
└── src/                     ← legacy / experimental scripts (ignore for now)
```

The dataset, the derived CSVs, and the trained PyTorch artifacts together
exceed 2 GB and contain individual files >100 MB, which is over GitHub's
hard limit for non-LFS files. Hosting them in the repo is impractical, so
they're regenerated locally via the notebooks.

---

## Tech stack

- **Python 3.11**, **PyTorch 2.x** — model training + inference
- **pandas / numpy** — data prep, scoring
- **Streamlit ≥ 1.30** — UI
- **rapidfuzz** — fuzzy ingredient matching
- **SQLite** (via the stdlib `sqlite3`) — per-profile persistence

No external services, no cloud calls, no API keys required.

---

## Acknowledgments

- **Dataset:** Shuyang Li et al., *Generating Personalized Recipes from
  Historical User Preferences* (EMNLP 2019). The Food.com CSVs used in
  this project are downloaded from the
  [Kaggle mirror of that dataset](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions).
- **Two-tower retrieval architecture:** Yi et al., *Sampling-Bias-Corrected
  Neural Modeling for Large Corpus Item Recommendations* (RecSys 2019).
- **MMR reranking:** Carbonell & Goldstein, *The Use of MMR…* (SIGIR 1998).

This project was developed as coursework for CMPE 256 at SJSU.
