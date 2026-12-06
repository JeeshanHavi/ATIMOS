"""Unified Asteroid Data Package (AUDP) — the integrated ATIMOS output.

The AUDP is the common scientific data representation produced after ADFS
fusion. It preserves every module's original output alongside fusion
associations, confidence information, and processing provenance.

Canonical home of the AUDP schema. ``ADFS.audp`` re-exports these symbols
for backward compatibility.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AUDP_FORMAT_VERSION = 1


@dataclass(frozen=True)
class UnifiedAsteroidDataPackage:
    """Immutable AUDP payload ready for serialization or downstream use."""

    mission_metadata: dict[str, Any]
    asteroid_metadata: dict[str, Any]
    findings: tuple
    associations: tuple
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            object.__setattr__(
                self,
                "created_at",
                datetime.now(timezone.utc).isoformat(),
            )

    # -- section builders -------------------------------------------------

    def _by_module(self, module: str, kind: str | None = None) -> list:
        return [
            f
            for f in self.findings
            if f.module == module and (kind is None or f.kind == kind)
        ]

    def _intelligence_section(self, module: str, kind: str | None = None) -> dict[str, Any]:
        records = [f.to_dict() for f in self._by_module(module, kind)]
        return {"record_count": len(records), "records": records}

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the AUDP JSON structure documented in the README."""

        return {
            "format_version": AUDP_FORMAT_VERSION,
            "created_at": self.created_at,
            "mission_metadata": self.mission_metadata,
            "asteroid_metadata": self.asteroid_metadata,
            "observation_records": [
                f.to_dict() for f in self.findings if f.observed_at is not None
            ],
            "terrain_intelligence": self._intelligence_section("aticm"),
            "spectral_intelligence": self._intelligence_section("amimm"),
            "temporal_intelligence": self._intelligence_section("agsom"),
            "cross_model_associations": [a.to_dict() for a in self.associations],
            "confidence_and_quality": {
                "mean_finding_confidence": (
                    sum(f.confidence for f in self.findings) / len(self.findings)
                    if self.findings
                    else 0.0
                ),
                "finding_count": len(self.findings),
                "association_count": len(self.associations),
            },
            "processing_provenance": {
                "fusion_system": "ADFS",
                "fusion_version": AUDP_FORMAT_VERSION,
                "modules": sorted({f.module for f in self.findings}),
                "finding_ids": [f.finding_id for f in self.findings],
            },
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def write(self, path: Path) -> None:
        """Write the AUDP as JSON, creating parent directories as needed."""

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")


def load_audp(path: str | Path) -> dict[str, Any]:
    """Read an AUDP JSON file and return its parsed payload.

    Consumers (visualization, analysis, export) should use this rather than
    ``json.load`` so format-version checks stay in one place.
    """

    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"AUDP file does not exist: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"AUDP file is not valid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"AUDP file must contain a JSON object: {path}")
    version = payload.get("format_version")
    if version != AUDP_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported AUDP format_version {version!r}; expected {AUDP_FORMAT_VERSION}."
        )
    return payload


def summarize_audp(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a compact human-readable summary of an AUDP payload."""

    quality = payload.get("confidence_and_quality", {})
    return {
        "format_version": payload.get("format_version"),
        "created_at": payload.get("created_at"),
        "mission": payload.get("mission_metadata", {}),
        "asteroid": payload.get("asteroid_metadata", {}),
        "finding_count": quality.get("finding_count", 0),
        "association_count": quality.get("association_count", 0),
        "mean_finding_confidence": quality.get("mean_finding_confidence", 0.0),
        "modules": payload.get("processing_provenance", {}).get("modules", []),
        "terrain_records": payload.get("terrain_intelligence", {}).get("record_count", 0),
        "spectral_records": payload.get("spectral_intelligence", {}).get("record_count", 0),
        "temporal_records": payload.get("temporal_intelligence", {}).get("record_count", 0),
    }
