"""Deterministic PyTorch training engine with train-only scaling and physics loss."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from battery_ml.config import PhysicsLossConfig, TrainingConfig
from battery_ml.models.baselines.classical import TrainScaler
from battery_ml.physics.constraints import PhysicsInformedLoss


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class SequenceScalers:
    x_scaler: TrainScaler
    cond_scaler: TrainScaler
    phys_scaler: TrainScaler

    @classmethod
    def fit(cls, x_seq: np.ndarray, cond: np.ndarray, phys: np.ndarray) -> "SequenceScalers":
        flat_x = x_seq.reshape(-1, x_seq.shape[-1])
        return cls(
            x_scaler=TrainScaler.fit(flat_x),
            cond_scaler=TrainScaler.fit(cond),
            phys_scaler=TrainScaler.fit(phys),
        )

    def transform(
        self, x_seq: np.ndarray, cond: np.ndarray, phys: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b, t, f = x_seq.shape
        x_s = self.x_scaler.transform(x_seq.reshape(-1, f)).reshape(b, t, f)
        return (
            x_s.astype(np.float32),
            self.cond_scaler.transform(cond).astype(np.float32),
            self.phys_scaler.transform(phys).astype(np.float32),
        )


def train_torch_model(
    model: nn.Module,
    seq_data: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    train_cfg: TrainingConfig,
    physics_cfg: PhysicsLossConfig | None = None,
    uses_multimodal_inputs: bool = False,
    seed: int = 42,
) -> tuple[nn.Module, SequenceScalers, dict[str, list[float]]]:
    """Train a PyTorch battery model with strict train-only scaling and early stopping."""
    set_deterministic_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    scalers = SequenceScalers.fit(
        seq_data["X_seq"][train_idx],
        seq_data["conditions"][train_idx],
        seq_data["physics_params"][train_idx],
    )
    x_tr, c_tr, p_tr = scalers.transform(
        seq_data["X_seq"][train_idx],
        seq_data["conditions"][train_idx],
        seq_data["physics_params"][train_idx],
    )
    x_va, c_va, p_va = scalers.transform(
        seq_data["X_seq"][val_idx],
        seq_data["conditions"][val_idx],
        seq_data["physics_params"][val_idx],
    )

    criterion = PhysicsInformedLoss(physics_cfg or PhysicsLossConfig(enabled=False))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(train_cfg.epochs, 1))

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    patience_left = train_cfg.early_stopping_patience

    n_train = len(train_idx)
    bs = min(train_cfg.batch_size, max(n_train, 1))

    for _epoch in range(train_cfg.epochs):
        model.train()
        perm = np.random.permutation(n_train)
        epoch_losses = []
        for start in range(0, n_train, bs):
            b_idx = perm[start : start + bs]
            xb = torch.tensor(x_tr[b_idx], device=device)
            cb = torch.tensor(c_tr[b_idx], device=device)
            pb = torch.tensor(p_tr[b_idx], device=device)
            targets = {
                "soc": torch.tensor(seq_data["y_soc"][train_idx][b_idx], device=device),
                "soh": torch.tensor(seq_data["y_soh"][train_idx][b_idx], device=device),
                "rul": torch.tensor(seq_data["y_rul"][train_idx][b_idx], device=device),
            }
            optimizer.zero_grad()
            preds = model(xb, cb, pb) if uses_multimodal_inputs else model(xb)
            loss, _ = criterion(preds, targets, model=model)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        scheduler.step()
        model.eval()
        with torch.no_grad():
            xv = torch.tensor(x_va, device=device)
            cv = torch.tensor(c_va, device=device)
            pv = torch.tensor(p_va, device=device)
            v_targets = {
                "soc": torch.tensor(seq_data["y_soc"][val_idx], device=device),
                "soh": torch.tensor(seq_data["y_soh"][val_idx], device=device),
                "rul": torch.tensor(seq_data["y_rul"][val_idx], device=device),
            }
            v_preds = model(xv, cv, pv) if uses_multimodal_inputs else model(xv)
            v_loss, _ = criterion(v_preds, v_targets, model=model)
            v_val = float(v_loss.item())

        history["train_loss"].append(float(np.mean(epoch_losses)))
        history["val_loss"].append(v_val)
        if v_val < best_val:
            best_val = v_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = train_cfg.early_stopping_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, scalers, history
