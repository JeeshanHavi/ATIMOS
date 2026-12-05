"""Compact convolutional classifier for labelled asteroid terrain imagery."""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig


class ConvBlock(nn.Sequential):
    """Two convolutional layers followed by downsampling."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )


class TerrainClassifier(nn.Module):
    """A small CNN baseline that trains offline and accepts arbitrary image sizes."""

    def __init__(self, class_count: int, config: ModelConfig | None = None) -> None:
        super().__init__()
        if class_count < 2:
            raise ValueError("TerrainClassifier requires at least two terrain classes.")
        self.config = config or ModelConfig()
        self.config.validate()
        width = self.config.base_channels
        self.features = nn.Sequential(
            ConvBlock(3, width),
            ConvBlock(width, width * 2),
            ConvBlock(width * 2, width * 4),
            ConvBlock(width * 4, width * 8),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(self.config.dropout),
            nn.Linear(width * 8, class_count),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))
