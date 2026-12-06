"""Configuration objects for the AMIMM spectral-classification pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    """Controls spectral-dataset discovery and spectrum preprocessing."""

    root: Path
    band_count: int = 256
    batch_size: int = 32
    validation_fraction: float = 0.2
    num_workers: int = 0
    seed: int = 42

    def validate(self) -> None:
        if self.band_count < 8:
            raise ValueError("band_count must be at least 8.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1.")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")


@dataclass(frozen=True)
class ModelConfig:
    """Architecture settings for the spectral mineral classifier."""

    base_channels: int = 32
    dropout: float = 0.25

    def validate(self) -> None:
        if self.base_channels < 8:
            raise ValueError("base_channels must be at least 8.")
        if not 0 < self.dropout < 1:
            raise ValueError("dropout must be in the interval [0, 1).")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for supervised AMIMM training."""

    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "auto"

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be positive.")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative.")
