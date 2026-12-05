"""Structured spectral output, following the README example output structure."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core import ObservationMetadata, ProcessingMetadata, SpatialReference


@dataclass(frozen=True)
class SpectralRegion:
    region_record_id: str
    spatial: SpatialReference
    material_class: str
    confidence: float
    observation: ObservationMetadata
    processing: ProcessingMetadata
    spectral_features: dict[str, float] = field(default_factory=dict)
    similarity_scores: dict[str, float] = field(default_factory=dict)
    resource_indicators: dict[str, float] = field(default_factory=dict)
