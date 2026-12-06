"""Configuration objects for the AGSOM change-detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    """Controls observation-pair discovery and preprocessing.

    AGSOM consumes *pairs* (or sequences) of co-registered observations of the
    same surface region acquired at different times.
    """

    root: Path
    image_size: int = 224
    batch_size: int = 16
    validation_fraction: float = 0.2
    num_workers: int = 0
    seed: int = 42

    def validate(self) -> None:
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32 pixels.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1.")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")


@dataclass(frozen=True)
class ModelConfig:
    """Architecture settings for the AGSOM change-detection model."""

    base_channels: int = 32
    dropout: float = 0.25

    def validate(self) -> None:
        if self.base_channels < 8:
            raise ValueError("base_channels must be at least 8.")
        if not 0 < self.dropout < 1:
            raise ValueError("dropout must be in the interval [0, 1).")


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for supervised AGSOM training."""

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
