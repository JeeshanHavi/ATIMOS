"""AUDP — Unified Asteroid Data Package.

The AUDP is the integrated scientific output of ATIMOS: mission and
asteroid metadata, per-module intelligence sections (terrain, spectral,
temporal), cross-model associations, confidence/quality information, and
processing provenance.
"""

from .package import (
    AUDP_FORMAT_VERSION,
    UnifiedAsteroidDataPackage,
    load_audp,
    summarize_audp,
)

__all__ = [
    "AUDP_FORMAT_VERSION",
    "UnifiedAsteroidDataPackage",
    "load_audp",
    "summarize_audp",
]
