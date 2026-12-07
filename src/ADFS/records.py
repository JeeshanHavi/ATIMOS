"""Canonical record schemas shared by all ATIMOS model outputs.

Every model module (ATICM, AMIMM, AGSOM) is expected to emit findings that
can be normalized into :class:`Finding` records. ADFS never rewrites the
original model output; it preserves it inside ``raw_output`` while adding
fusion metadata.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_MODULES = frozenset({"aticm", "amimm", "agsom"})


@dataclass(frozen=True)
class SpatialRegion:
    """A surface region in asteroid body-fixed coordinates.

    ``center`` is a 3-element unit-ish vector or ``[lon_deg, lat_deg]`` pair;
    ``radius_m`` bounds the region when coordinates are metric. ``region_id``
    is an opaque mission-defined identifier used when geometry is unavailable.
    """

    center: tuple[float, ...] | None = None
    radius_m: float | None = None
    region_id: str | None = None
    frame: str = "body_fixed"

    def overlaps(self, other: "SpatialRegion") -> bool:
        """Conservative overlap test used for cross-model association."""

        if self.region_id is not None and self.region_id == other.region_id:
            return True
        if (
            self.center is None
            or other.center is None
            or self.radius_m is None
            or other.radius_m is None
            or len(self.center) != len(other.center)
        ):
            return False
        distance = sum((a - b) ** 2 for a, b in zip(self.center, other.center)) ** 0.5
        return distance <= (self.radius_m or 0.0) + (other.radius_m or 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "center": list(self.center) if self.center is not None else None,
            "radius_m": self.radius_m,
            "region_id": self.region_id,
            "frame": self.frame,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SpatialRegion":
        center = payload.get("center")
        return cls(
            center=tuple(center) if center is not None else None,
            radius_m=payload.get("radius_m"),
            region_id=payload.get("region_id"),
            frame=payload.get("frame", "body_fixed"),
        )


@dataclass(frozen=True)
class Finding:
    """One structured output from a single model module.

    ``kind`` names the analytical product (e.g. ``terrain_classification``,
    ``mineral_classification``, ``change_event``). ``label`` is the predicted
    class/event. ``raw_output`` preserves the module's original payload.
    """

    module: str
    kind: str
    label: str
    confidence: float
    finding_id: str
    spatial: SpatialRegion | None = None
    observed_at: str | None = None
    source_ref: str | None = None
    raw_output: dict[str, Any] = field(default_factory=dict)
    processing: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.module not in VALID_MODULES:
            raise ValueError(
                f"Unknown module '{self.module}'; expected one of {sorted(VALID_MODULES)}."
            )
        if not self.kind or not self.label:
            raise ValueError("Finding requires non-empty 'kind' and 'label'.")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Finding confidence must be within [0, 1].")
        if not self.finding_id:
            raise ValueError("Finding requires a non-empty 'finding_id'.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "module": self.module,
            "kind": self.kind,
            "label": self.label,
            "confidence": self.confidence,
            "spatial": self.spatial.to_dict() if self.spatial is not None else None,
            "observed_at": self.observed_at,
            "source_ref": self.source_ref,
            "raw_output": self.raw_output,
            "processing": self.processing,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Finding":
        spatial = payload.get("spatial")
        return cls(
            module=payload["module"],
            kind=payload["kind"],
            label=payload["label"],
            confidence=float(payload["confidence"]),
            finding_id=payload["finding_id"],
            spatial=SpatialRegion.from_dict(spatial) if spatial else None,
            observed_at=payload.get("observed_at"),
            source_ref=payload.get("source_ref"),
            raw_output=payload.get("raw_output", {}),
            processing=payload.get("processing", {}),
        )


def findings_from_predictions(
    module: str,
    kind: str,
    predictions: list[dict[str, Any]],
    id_seed: str,
    source_ref: str | None = None,
    observed_at: str | None = None,
    spatial: SpatialRegion | None = None,
    raw_output: dict[str, Any] | None = None,
) -> list[Finding]:
    """Convert a model ``predict`` output into canonical ADFS findings.

    ``predictions`` is the ranked ``[{"class": ..., "confidence": ...}]``
    list emitted by the ATICM, AMIMM, and AGSOM ``predict`` commands. One
    finding is created per prediction so that alternate classes remain
    visible to ADFS instead of being discarded.
    """

    findings: list[Finding] = []
    for index, prediction in enumerate(predictions):
        label = prediction["class"]
        confidence = float(prediction["confidence"])
        digest = hashlib.sha256(f"{id_seed}:{label}".encode("utf-8")).hexdigest()[:12]
        findings.append(
            Finding(
                module=module,
                kind=kind,
                label=label,
                confidence=confidence,
                finding_id=f"{module}-{digest}",
                spatial=spatial,
                observed_at=observed_at,
                source_ref=source_ref,
                raw_output=raw_output or {},
                processing={"rank": index + 1},
            )
        )
    return findings


def write_findings(findings: list[Finding], path: Path) -> None:
    """Write findings as a JSON document ADFS ``--finding`` can consume."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"findings": [f.to_dict() for f in findings]}, indent=2),
        encoding="utf-8",
    )
