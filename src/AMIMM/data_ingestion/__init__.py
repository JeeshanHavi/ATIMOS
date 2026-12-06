"""Dataset provenance and metadata ingestion for AMIMM."""

from .spectral_manifest import (
    MineralTaxonomy,
    build_spectral_manifest,
    load_mineral_taxonomy,
    write_spectral_manifest,
)

__all__ = [
    "MineralTaxonomy",
    "build_spectral_manifest",
    "load_mineral_taxonomy",
    "write_spectral_manifest",
]
