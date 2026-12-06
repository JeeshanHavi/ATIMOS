"""ADFS — Asteroid Data Fusion and Synchronization System.

Central integration layer that ingests structured outputs from ATICM,
AMIMM, and AGSOM, associates findings that refer to the same surface
region, and emits the Unified Asteroid Data Package (AUDP).
"""

from .fusion import AsteroidDataFusion
from .records import Finding, SpatialRegion, findings_from_predictions, write_findings

__all__ = [
    "AsteroidDataFusion",
    "Finding",
    "SpatialRegion",
    "findings_from_predictions",
    "write_findings",
]
