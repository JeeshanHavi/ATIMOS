"""ADFS — Asteroid Data Fusion and Synchronization System.

Ingests :class:`~ADFS.records.Finding` records produced by ATIMOS model
modules, associates findings that refer to the same surface region, and
emits :class:`~ADFS.audp.UnifiedAsteroidDataPackage` payloads.

Fusion rules (v0.1):

- Findings are grouped into *associations* when their spatial regions
  overlap (or share a ``region_id``). Findings without spatial information
  are grouped under an ``unlocated`` association — they are preserved, not
  discarded.
- Associations record member finding ids, the contributing modules, an
  aggregated confidence (mean of member confidences), and any label
  agreement/conflict summary.
- Original module outputs are never modified; ``raw_output`` is carried
  through untouched for provenance.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

from .records import Finding


class FusionError(ValueError):
    """Raised when findings cannot be fused into an AUDP."""


@dataclass
class Association:
    """A group of findings referring to the same surface region."""

    association_id: str
    members: list[Finding] = field(default_factory=list)

    @property
    def modules(self) -> list[str]:
        return sorted({member.module for member in self.members})

    @property
    def aggregated_confidence(self) -> float:
        if not self.members:
            return 0.0
        return sum(member.confidence for member in self.members) / len(self.members)

    def to_dict(self) -> dict[str, Any]:
        labels = sorted({member.label for member in self.members})
        return {
            "association_id": self.association_id,
            "member_finding_ids": [member.finding_id for member in self.members],
            "modules": self.modules,
            "labels": labels,
            "label_agreement": len(labels) == 1,
            "aggregated_confidence": self.aggregated_confidence,
        }


class AsteroidDataFusion:
    """Stateful fusion engine: ingest findings, then build the AUDP."""

    def __init__(self) -> None:
        self._findings: list[Finding] = []
        self._next_association = 0

    def ingest(self, finding: Finding | dict[str, Any]) -> Finding:
        """Validate and store one finding from any ATIMOS module."""

        record = Finding.from_dict(finding) if isinstance(finding, dict) else finding
        record.validate()
        self._findings.append(record)
        return record

    def ingest_many(self, findings: list[Finding | dict[str, Any]]) -> list[Finding]:
        return [self.ingest(finding) for finding in findings]

    @property
    def findings(self) -> tuple[Finding, ...]:
        return tuple(self._findings)

    def associate(self) -> list[Association]:
        """Group findings into spatially-correlated associations.

        Uses single-linkage clustering over pairwise region overlap. Findings
        with no spatial region are collected into one ``unlocated`` group.
        """

        located = [f for f in self._findings if f.spatial is not None]
        unlocated = [f for f in self._findings if f.spatial is None]

        parent = list(range(len(located)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(a: int, b: int) -> None:
            parent[find(a)] = find(b)

        for i, j in itertools.combinations(range(len(located)), 2):
            if located[i].spatial is not None and located[j].spatial is not None:
                if located[i].spatial.overlaps(located[j].spatial):
                    union(i, j)

        clusters: dict[int, list[Finding]] = {}
        for index, finding in enumerate(located):
            clusters.setdefault(find(index), []).append(finding)

        associations: list[Association] = []
        for members in clusters.values():
            associations.append(self._new_association(members))
        if unlocated:
            associations.append(self._new_association(unlocated, unlocated=True))
        return associations

    def _new_association(
        self, members: list[Finding], unlocated: bool = False
    ) -> Association:
        self._next_association += 1
        suffix = "unlocated" if unlocated else f"assoc_{self._next_association:04d}"
        return Association(association_id=suffix, members=list(members))

    def build_package(
        self,
        mission_metadata: dict[str, Any] | None = None,
        asteroid_metadata: dict[str, Any] | None = None,
    ) -> "UnifiedAsteroidDataPackage":
        """Fuse all ingested findings into a Unified Asteroid Data Package."""

        from .audp import UnifiedAsteroidDataPackage

        if not self._findings:
            raise FusionError("Cannot build an AUDP with no ingested findings.")
        return UnifiedAsteroidDataPackage(
            mission_metadata=mission_metadata or {},
            asteroid_metadata=asteroid_metadata or {},
            findings=tuple(self._findings),
            associations=tuple(self.associate()),
        )
