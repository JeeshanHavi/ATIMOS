"""Structured temporal-change output, following the README example output structure."""

from __future__ import annotations

from dataclasses import dataclass

from ..core import ObservationMetadata, ProcessingMetadata, SpatialReference


@dataclass(frozen=True)
class SurfaceChange:
    change_id: str
    spatial: SpatialReference
    change_type: str
    magnitude: float
    confidence: float
    previous: ObservationMetadata
    current: ObservationMetadata
    processing: ProcessingMetadata
    previous_state: str | None = None
    current_state: str | None = None
