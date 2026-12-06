"""Siamese change-detection network for paired asteroid observations.

AGSOM compares two observations of the same surface region acquired at
different times. A shared encoder extracts features from each observation;
a fusion head compares them and emits change-event logits.

TODO(agsom-architecture):
- Add explicit photometric normalization inputs (illumination, phase angle)
  so the model does not flag benign lighting differences as surface change.
- Support spectral pairs once AMIMM records are spatially registered.
- Consider per-pixel change maps in addition to scene-level classification.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig


class ObservationEncoder(nn.Module):
    """Shared CNN encoder producing a compact feature vector per observation."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images).flatten(1)


class ChangeDetector(nn.Module):
    """Compares an observation pair and predicts the change event.

    Input: two RGB tensors ``(batch, 3, H, W)`` — ``before`` and ``after``.
    The head sees ``[before_features, after_features, after - before]``.
    Output: ``(batch, class_count)`` logits over the change-event taxonomy
    (which must include a ``no_change`` class).
    """

    def __init__(self, class_count: int, config: ModelConfig | None = None) -> None:
        super().__init__()
        if class_count < 2:
            raise ValueError("ChangeDetector requires at least two change classes.")
        self.config = config or ModelConfig()
        self.config.validate()
        width = self.config.base_channels
        self.encoder = ObservationEncoder(width)
        feature_size = width * 4
        self.head = nn.Sequential(
            nn.Linear(feature_size * 3, feature_size),
            nn.ReLU(inplace=True),
            nn.Dropout(self.config.dropout),
            nn.Linear(feature_size, class_count),
        )

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        before_features = self.encoder(before)
        after_features = self.encoder(after)
        fused = torch.cat(
            [before_features, after_features, after_features - before_features], dim=1
        )
        return self.head(fused)
