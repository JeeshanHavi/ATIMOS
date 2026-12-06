"""1D convolutional classifier for asteroid reflectance spectra.

AMIMM treats each spectrum as a 1D signal over wavelength bands. Absorption
features (e.g. the ~1 and ~2 µm pyroxene/olivine bands) appear as localized
shapes, which convolutional filters can capture without hand-crafted band
ratios.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig


class SpectralConvBlock(nn.Sequential):
    """Two 1D convolutional layers followed by downsampling."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__(
            nn.Conv1d(input_channels, output_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(output_channels, output_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(output_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )


class MineralClassifier(nn.Module):
    """A compact 1D CNN that classifies a single reflectance spectrum.

    Input shape: ``(batch, 1, band_count)`` — one channel per spectrum.
    Output shape: ``(batch, class_count)`` logits.
    """

    def __init__(self, class_count: int, config: ModelConfig | None = None) -> None:
        super().__init__()
        if class_count < 2:
            raise ValueError("MineralClassifier requires at least two mineral classes.")
        self.config = config or ModelConfig()
        self.config.validate()
        width = self.config.base_channels
        self.features = nn.Sequential(
            SpectralConvBlock(1, width),
            SpectralConvBlock(width, width * 2),
            SpectralConvBlock(width * 2, width * 4),
            SpectralConvBlock(width * 4, width * 8),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(self.config.dropout),
            nn.Linear(width * 8, class_count),
        )

    def forward(self, spectra: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(spectra))
