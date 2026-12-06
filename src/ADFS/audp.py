"""Unified Asteroid Data Package (AUDP) — the integrated ATIMOS output.

The AUDP schema now lives in the ``AUDP`` package (``src/AUDP/package.py``).
This module re-exports it so existing ``ADFS.audp`` imports keep working.
"""

from AUDP.package import (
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
