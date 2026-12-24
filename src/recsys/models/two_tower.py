"""PyTorch Two-Tower Neural Retrieval model with in-batch InfoNCE loss."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from recsys.metrics import recall_at_k


class TowerMLP(nn.Module):
    """Residual-free normalized MLP projection tower with LayerNorm and Dropout."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwoTowerModel(nn.Module):
    """Dual-encoder (User Tower + Item Tower) retrieval architecture.

    Includes an `<UNK>` embedding slot at index `n_users` / `n_items` and ID
    dropout during training so the towers stay robust for cold-start items/users.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        user_feat_dim: int,
        item_feat_dim: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.15,
        temperature: float = 0.07,
        id_emb_dim: int = 32,
        item_id_dropout: float = 0.15,
        user_id_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.temperature = temperature
        self.item_id_dropout = item_id_dropout
        self.user_id_dropout = user_id_dropout

        # Extra slot at index n_users / n_items acts as <UNK> for cold-start dropout
        self.user_id_emb = nn.Embedding(n_users + 1, id_emb_dim)
        self.item_id_emb = nn.Embedding(n_items + 1, id_emb_dim)
        nn.init.normal_(self.user_id_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.item_id_emb.weight, mean=0.0, std=0.02)

        self.user_tower = TowerMLP(
            in_dim=id_emb_dim + user_feat_dim,
            hidden_dim=hidden_dim,
            out_dim=embedding_dim,
            dropout=dropout,
        )
        self.item_tower = TowerMLP(
            in_dim=id_emb_dim + item_feat_dim,
            hidden_dim=hidden_dim,
            out_dim=embedding_dim,
            dropout=dropout,
        )

    def encode_user(self, user_ids: torch.Tensor, user_feats: torch.Tensor) -> torch.Tensor:
        if self.training and self.user_id_dropout > 0.0:
            drop_mask = torch.rand(user_ids.shape, device=user_ids.device) < self.user_id_dropout
            user_ids = torch.where(drop_mask, torch.full_like(user_ids, self.n_users), user_ids)
        u_emb = self.user_id_emb(user_ids)
        z = self.user_tower(torch.cat([u_emb, user_feats], dim=-1))
        return F.normalize(z, p=2, dim=-1)

    def encode_item(self, item_ids: torch.Tensor, item_feats: torch.Tensor) -> torch.Tensor:
        if self.training and self.item_id_dropout > 0.0:
            drop_mask = torch.rand(item_ids.shape, device=item_ids.device) < self.item_id_dropout
            item_ids = torch.where(drop_mask, torch.full_like(item_ids, self.n_items), item_ids)
        i_emb = self.item_id_emb(item_ids)
        z = self.item_tower(torch.cat([i_emb, item_feats], dim=-1))
        return F.normalize(z, p=2, dim=-1)

    def forward(
        self,
        user_ids: torch.Tensor,
        user_feats: torch.Tensor,
        item_ids: torch.Tensor,
        item_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u_vec = self.encode_user(user_ids, user_feats)
        i_vec = self.encode_item(item_ids, item_feats)
        return u_vec, i_vec

    def compute_in_batch_infonce_loss(
        self,
        user_vecs: torch.Tensor,
        item_vecs: torch.Tensor,
        item_ids: torch.Tensor | None = None,
        symmetric: bool = True,
    ) -> torch.Tensor:
        """Temperature-scaled in-batch InfoNCE loss with false-negative masking."""
        logits = (user_vecs @ item_vecs.T) / self.temperature  # (B, B)
        batch_size = logits.shape[0]
        labels = torch.arange(batch_size, device=logits.device)

        if item_ids is not None and batch_size > 1:
            # Mask off-diagonal collisions where batch shares the same positive item
            same_item = item_ids[:, None] == item_ids[None, :]
            diag = torch.eye(batch_size, dtype=torch.bool, device=logits.device)
            false_neg_mask = same_item & (~diag)
            logits_u2i = logits.masked_fill(false_neg_mask, -1e9)
            logits_i2u = logits.T.masked_fill(false_neg_mask.T, -1e9)
        else:
            logits_u2i = logits
            logits_i2u = logits.T

        loss_u2i = F.cross_entropy(logits_u2i, labels)
        if not symmetric:
            return loss_u2i
        loss_i2u = F.cross_entropy(logits_i2u, labels)
        return 0.5 * (loss_u2i + loss_i2u)

    @torch.no_grad()
    def compute_all_embeddings(
        self,
        user_features: np.ndarray,
        item_features: np.ndarray,
        device: torch.device | str = "cpu",
        batch_size: int = 1024,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute L2-normalized embeddings for all users and items."""
        was_training = self.training
        self.eval()
        dev = torch.device(device)
        self.to(dev)

        user_vecs = []
        n_u = user_features.shape[0]
        for start in range(0, n_u, batch_size):
            end = min(start + batch_size, n_u)
            uids = torch.arange(start, end, dtype=torch.long, device=dev)
            uf = torch.from_numpy(user_features[start:end]).to(dev)
            user_vecs.append(self.encode_user(uids, uf).cpu().numpy())

        item_vecs = []
        n_i = item_features.shape[0]
        for start in range(0, n_i, batch_size):
            end = min(start + batch_size, n_i)
            iids = torch.arange(start, end, dtype=torch.long, device=dev)
            itf = torch.from_numpy(item_features[start:end]).to(dev)
            item_vecs.append(self.encode_item(iids, itf).cpu().numpy())

        if was_training:
            self.train()
        return np.vstack(user_vecs).astype(np.float32), np.vstack(item_vecs).astype(np.float32)


@dataclass
class TrainingHistory:
    epochs: list[int] = field(default_factory=list)
    train_losses: list[float] = field(default_factory=list)
    val_recall_at_k: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_recall: float = 0.0
    total_train_seconds: float = 0.0
    eval_k: int = 20

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": self.epochs,
            "train_losses": [round(x, 6) for x in self.train_losses],
            "val_recall_at_k": [round(x, 6) for x in self.val_recall_at_k],
            "best_epoch": self.best_epoch,
            "best_val_recall": round(self.best_val_recall, 6),
            "total_train_seconds": round(self.total_train_seconds, 2),
            "eval_k": self.eval_k,
        }


def _quick_val_recall(
    user_embs: np.ndarray,
    item_embs: np.ndarray,
    val_user_items: dict[int, set[int]],
    train_user_items: dict[int, set[int]],
    k: int = 20,
) -> float:
    eval_users = [u for u, gt in val_user_items.items() if gt]
    if not eval_users:
        return 0.0
    scores = user_embs[eval_users] @ item_embs.T
    recalls = []
    kk = min(k, item_embs.shape[0])
    for row_idx, u in enumerate(eval_users):
        row = scores[row_idx]
        seen = train_user_items.get(u)
        if seen:
            row[list(seen)] = -np.inf
        top_idx = np.argpartition(-row, kk - 1)[:kk]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        recalls.append(recall_at_k(top_idx.tolist(), val_user_items[u], kk))
    return float(np.mean(recalls))


def train_two_tower(
    model: TwoTowerModel,
    train_user_idx: np.ndarray,
    train_item_idx: np.ndarray,
    user_features: np.ndarray,
    item_features: np.ndarray,
    val_user_items: dict[int, set[int]],
    train_user_items: dict[int, set[int]],
    batch_size: int = 256,
    max_epochs: int = 28,
    learning_rate: float = 2.5e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 6,
    eval_k: int = 20,
    device: str = "cpu",
    verbose: bool = True,
) -> TrainingHistory:
    """Train Two-Tower retrieval model with in-batch InfoNCE & early stopping."""
    dev = torch.device(device)
    model.to(dev)

    user_feat_t = torch.from_numpy(user_features).to(dev)
    item_feat_t = torch.from_numpy(item_features).to(dev)

    ds = TensorDataset(
        torch.from_numpy(train_user_idx.astype(np.int64)),
        torch.from_numpy(train_item_idx.astype(np.int64)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=learning_rate * 0.05)

    history = TrainingHistory(eval_k=eval_k)
    best_state = copy.deepcopy(model.state_dict())
    best_val = -1.0
    no_improve = 0
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        n_steps = 0

        for u_batch, i_batch in loader:
            if u_batch.shape[0] < 2:
                continue
            u_batch = u_batch.to(dev)
            i_batch = i_batch.to(dev)

            optimizer.zero_grad(set_to_none=True)
            u_vecs, i_vecs = model(u_batch, user_feat_t[u_batch], i_batch, item_feat_t[i_batch])
            loss = model.compute_in_batch_infonce_loss(u_vecs, i_vecs, item_ids=i_batch, symmetric=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            total_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        avg_loss = total_loss / max(n_steps, 1)

        user_embs, item_embs = model.compute_all_embeddings(user_features, item_features, device=dev)
        val_rec = _quick_val_recall(user_embs, item_embs, val_user_items, train_user_items, k=eval_k)

        history.epochs.append(epoch)
        history.train_losses.append(avg_loss)
        history.val_recall_at_k.append(val_rec)

        if val_rec > best_val + 1e-6:
            best_val = val_rec
            history.best_epoch = epoch
            history.best_val_recall = val_rec
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if verbose:
            print(
                f"[TwoTower] Epoch {epoch:02d}/{max_epochs} | "
                f"loss={avg_loss:.4f} | val_recall@{eval_k}={val_rec:.4f} "
                f"{'*best*' if epoch == history.best_epoch else ''}",
                flush=True,
            )

        if no_improve >= early_stopping_patience:
            if verbose:
                print(
                    f"[TwoTower] Early stopping at epoch {epoch} "
                    f"(best epoch {history.best_epoch}, val_recall@{eval_k}={best_val:.4f}).",
                    flush=True,
                )
            break

    model.load_state_dict(best_state)
    history.total_train_seconds = time.perf_counter() - t0
    return history
