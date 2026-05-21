"""
Biased matrix factorization for explicit ratings (PyTorch).

Train offline, export NumPy arrays + id maps for lightweight serving
(global mean + user/item biases + dot product of latent vectors).
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class BiasedMF(nn.Module):
    """r_hat(u,i) = g + b_u + b_i + <p_u, q_i>."""

    def __init__(self, n_users: int, n_items: int, n_factors: int):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, n_factors)
        self.item_emb = nn.Embedding(n_items, n_factors)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        pu = self.user_emb(user_idx)
        qi = self.item_emb(item_idx)
        bu = self.user_bias(user_idx).squeeze(-1)
        bi = self.item_bias(item_idx).squeeze(-1)
        return self.global_bias.squeeze(0) + bu + bi + (pu * qi).sum(dim=-1)


def _stable_id_maps(train_df: pd.DataFrame) -> tuple[dict[int, int], dict[int, int], np.ndarray, np.ndarray]:
    user_ids = np.sort(train_df["user_id"].astype(np.int64).unique())
    recipe_ids = np.sort(train_df["recipe_id"].astype(np.int64).unique())
    u2i = {int(u): i for i, u in enumerate(user_ids)}
    r2i = {int(r): i for i, r in enumerate(recipe_ids)}
    return u2i, r2i, user_ids.astype(np.int64), recipe_ids.astype(np.int64)


def _df_to_tensors(
    df: pd.DataFrame, u2i: dict[int, int], r2i: dict[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u_raw = df["user_id"].map(u2i)
    r_raw = df["recipe_id"].map(r2i)
    mask = u_raw.notna() & r_raw.notna()
    u = torch.tensor(u_raw[mask].astype(np.int64).values, dtype=torch.long)
    r = torch.tensor(r_raw[mask].astype(np.int64).values, dtype=torch.long)
    y = torch.tensor(df.loc[mask, "rating"].astype(np.float32).values, dtype=torch.float32)
    return u, r, y


@torch.no_grad()
def _rmse_batches(model: nn.Module, u: torch.Tensor, r: torch.Tensor, y: torch.Tensor, device: torch.device, batch_size: int) -> float:
    model.eval()
    if len(u) == 0:
        return float("nan")
    se = 0.0
    n = 0
    for i in range(0, len(u), batch_size):
        ub = u[i : i + batch_size].to(device)
        rb = r[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        pred = model(ub, rb)
        se += float(((pred - yb) ** 2).sum().cpu())
        n += len(ub)
    return float(np.sqrt(se / max(n, 1)))


def _edge_holdout_mask(n_rows: int, holdout_frac: float, seed: int) -> np.ndarray:
    """True = row goes to validation monitor (random edge holdout from train)."""
    rng = np.random.default_rng(seed)
    return rng.random(n_rows) < holdout_frac


def train_biased_mf(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None = None,
    n_factors: int = 32,
    n_epochs: int = 5,
    batch_size: int = 8192,
    lr: float = 0.01,
    weight_decay: float = 1e-5,
    device: str | None = None,
    seed: int = 42,
    eval_batch_size: int = 16384,
    holdout_frac: float = 0.02,
    refit_full_train: bool = True,
) -> tuple[BiasedMF, dict[str, Any], dict[str, Any]]:
    """
    Train biased MF on train_df.

    Public val/test splits in this project use disjoint recipe ids from train, so
    they cannot be scored with a train-only item index. We therefore monitor RMSE
    on a random **edge holdout** from train (same user/item vocabulary).

    If ``refit_full_train`` is True, after the monitored run we re-initialize and
    train the same number of epochs on **all** train edges for the exported model.
    """
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_df = train_df.reset_index(drop=True)
    u2i, r2i, user_ids, recipe_ids = _stable_id_maps(train_df)
    n_users, n_items = len(user_ids), len(recipe_ids)
    g_mean = float(train_df["rating"].mean())

    hold = _edge_holdout_mask(len(train_df), holdout_frac, seed)
    tr_fit = train_df.loc[~hold].reset_index(drop=True)
    va_monitor = train_df.loc[hold].reset_index(drop=True)

    meta: dict[str, Any] = {
        "n_factors": n_factors,
        "n_users": n_users,
        "n_items": n_items,
        "holdout_frac": holdout_frac,
        "note": "val_rmse is random edge holdout from train (public val uses cold recipes).",
        "monitor_epochs": [],
        "full_train_epochs": [],
    }

    def run_epochs(
        df_fit: pd.DataFrame,
        va_rows: pd.DataFrame | None,
        log_list: list[dict[str, Any]],
    ) -> BiasedMF:
        model = BiasedMF(n_users, n_items, n_factors).to(dev)
        model.global_bias.data.fill_(g_mean)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.MSELoss()
        u_t, r_t, y_t = _df_to_tensors(df_fit, u2i, r2i)
        loader = DataLoader(
            TensorDataset(u_t, r_t, y_t),
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
        )
        u_val = r_val = y_val = None
        if va_rows is not None and len(va_rows) > 0:
            u_val, r_val, y_val = _df_to_tensors(va_rows, u2i, r2i)
            if len(u_val) == 0:
                u_val = r_val = y_val = None

        for epoch in range(1, n_epochs + 1):
            model.train()
            for u_b, r_b, y_b in loader:
                u_b, r_b, y_b = u_b.to(dev), r_b.to(dev), y_b.to(dev)
                opt.zero_grad(set_to_none=True)
                pred = model(u_b, r_b)
                loss = loss_fn(pred, y_b)
                loss.backward()
                opt.step()

            train_rmse = _rmse_batches(model, u_t, r_t, y_t, dev, eval_batch_size)
            val_rmse = _rmse_batches(model, u_val, r_val, y_val, dev, eval_batch_size) if u_val is not None else None
            log_list.append({"epoch": epoch, "train_rmse": train_rmse, "val_rmse": val_rmse})
        return model

    model = run_epochs(tr_fit, va_monitor, meta["monitor_epochs"])
    if refit_full_train:
        model = run_epochs(train_df, None, meta["full_train_epochs"])

    pack = {
        "u2i": u2i,
        "r2i": r2i,
        "user_ids": user_ids,
        "recipe_ids": recipe_ids,
        "g_mean": g_mean,
    }
    return model, meta, pack


@torch.no_grad()
def export_numpy(model: BiasedMF, out_dir: Path, meta: dict[str, Any], user_ids: np.ndarray, recipe_ids: np.ndarray) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.cpu()
    P = model_cpu.user_emb.weight.numpy().astype(np.float32)
    Q = model_cpu.item_emb.weight.numpy().astype(np.float32)
    bu = model_cpu.user_bias.weight.numpy().reshape(-1).astype(np.float32)
    bi = model_cpu.item_bias.weight.numpy().reshape(-1).astype(np.float32)
    gm = float(model_cpu.global_bias.detach().numpy().reshape(-1)[0])
    np.save(out_dir / "mf_user_factors.npy", P)
    np.save(out_dir / "mf_item_factors.npy", Q)
    np.save(out_dir / "mf_user_bias.npy", bu)
    np.save(out_dir / "mf_item_bias.npy", bi)
    np.save(out_dir / "mf_global_mean.npy", np.array(gm, dtype=np.float32))
    np.save(out_dir / "mf_user_index_to_id.npy", user_ids)
    np.save(out_dir / "mf_recipe_index_to_id.npy", recipe_ids)
    with open(out_dir / "mf_train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_mf_artifacts(art_dir: Path) -> dict[str, Any]:
    art_dir = Path(art_dir)
    return {
        "P": np.load(art_dir / "mf_user_factors.npy"),
        "Q": np.load(art_dir / "mf_item_factors.npy"),
        "bu": np.load(art_dir / "mf_user_bias.npy"),
        "bi": np.load(art_dir / "mf_item_bias.npy"),
        "gm": float(np.load(art_dir / "mf_global_mean.npy")),
        "user_ids": np.load(art_dir / "mf_user_index_to_id.npy"),
        "recipe_ids": np.load(art_dir / "mf_recipe_index_to_id.npy"),
    }


def load_mappings_pickle(path: Path) -> tuple[dict[int, int], dict[int, int]]:
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj["u2i"], obj["r2i"]


def save_mappings_pickle(u2i: dict[int, int], r2i: dict[int, int], path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump({"u2i": u2i, "r2i": r2i}, f, protocol=pickle.HIGHEST_PROTOCOL)


def predict_scores_for_user_numpy(
    user_id: int,
    candidate_recipe_ids: np.ndarray,
    art: dict[str, Any],
    u2i: dict[int, int],
    r2i: dict[int, int],
) -> np.ndarray:
    """
    Predict ratings for one user and many recipe ids. Unknown recipes get NaN.
    Unknown users: item-only partial prediction gm + bi[i] (no user latent).
    """
    rids = np.asarray(candidate_recipe_ids, dtype=np.int64).reshape(-1)
    n = len(rids)
    out = np.full(n, np.nan, dtype=np.float32)
    gm = np.float32(art["gm"])
    P, Q, bu, bi = art["P"], art["Q"], art["bu"], art["bi"]

    ii = pd.Series(rids).map(r2i).fillna(-1).astype(np.int32).to_numpy()
    mask = ii >= 0
    if not np.any(mask):
        return out

    bi_m = bi[ii[mask]].astype(np.float32)
    if user_id not in u2i:
        out[mask] = gm + bi_m
        return out

    ui = u2i[user_id]
    pu = P[ui].astype(np.float32)
    bu_u = np.float32(bu[ui])
    Qi = Q[ii[mask]].astype(np.float32)
    dots = np.einsum("ij,j->i", Qi, pu, optimize=True).astype(np.float32)
    out[mask] = gm + bu_u + bi_m + dots
    return out


def rebuild_mappings_from_npy(user_ids: np.ndarray, recipe_ids: np.ndarray) -> tuple[dict[int, int], dict[int, int]]:
    u2i = {int(uid): i for i, uid in enumerate(user_ids)}
    r2i = {int(rid): i for i, rid in enumerate(recipe_ids)}
    return u2i, r2i
