"""Structured terrain output, following the README example output structure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core import ObservationMetadata, ProcessingMetadata, SpatialReference


@dataclass(frozen=True)
class TerrainFeature:
    feature_id: str
    feature_type: str
    spatial: SpatialReference
    confidence: float
    observation: ObservationMetadata
    processing: ProcessingMetadata
    measurements: dict[str, Any] = field(default_factory=dict)
