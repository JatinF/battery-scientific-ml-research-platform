"""Typed Pydantic configuration schemas for battery_ml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class PhysicsLossConfig(BaseModel):
    enabled: bool = True
    lambda_voltage: float = Field(default=0.25, ge=0.0)
    lambda_conservation: float = Field(default=0.20, ge=0.0)
    lambda_degradation: float = Field(default=0.15, ge=0.0)
    lambda_bounds: float = Field(default=0.30, ge=0.0)
    lambda_regularization: float = Field(default=1e-4, ge=0.0)
    recovery_tolerance_pct: float = Field(default=1.5, ge=0.0)


class BatteryFusionConfig(BaseModel):
    input_dim: int = Field(default=12, ge=1)
    condition_dim: int = Field(default=4, ge=1)
    physics_dim: int = Field(default=5, ge=1)
    d_model: int = Field(default=64, ge=8)
    n_heads: int = Field(default=4, ge=1)
    n_layers: int = Field(default=2, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, le=0.8)
    use_attention: bool = True
    use_physics_encoder: bool = True
    use_cross_attention: bool = True
    use_physics_residual: bool = True
    use_multitask: bool = True
    use_uncertainty: bool = True


class TrainingConfig(BaseModel):
    epochs: int = Field(default=25, ge=1)
    batch_size: int = Field(default=32, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, gt=0.0)
    early_stopping_patience: int = Field(default=6, ge=1)
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44])
    mixed_precision: bool = False


class ExperimentConfig(BaseModel):
    name: str = "default_experiment"
    model: BatteryFusionConfig = Field(default_factory=BatteryFusionConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    physics_loss: PhysicsLossConfig = Field(default_factory=PhysicsLossConfig)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
