"""Combine terrain, spectral and temporal outputs into one data package.

Implemented: metadata collection, region-based association, mean-confidence
aggregation, and provenance recording. Original model outputs are kept
unchanged in the package, as the README requires.

Not yet implemented: coordinate alignment between instruments, temporal
synchronization, duplicate and conflict handling. Until coordinate alignment
exists, records are associated only when they share ``SpatialReference.region_id``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

from ..core import ObservationMetadata, ProcessingMetadata
from ..observation import SurfaceChange
from ..package import CrossModelAssociation, UnifiedAsteroidDataPackage
from ..spectral import SpectralRegion
from ..terrain import TerrainFeature


class ADFS:
    def fuse(
        self,
        mission: dict[str, Any],
        asteroid: dict[str, Any],
        terrain: Sequence[TerrainFeature] = (),
        spectral: Sequence[SpectralRegion] = (),
        temporal: Sequence[SurfaceChange] = (),
        observations: Sequence[ObservationMetadata] = (),
    ) -> UnifiedAsteroidDataPackage:
        """``observations`` lists every ingested observation, including ones no model used."""

        return UnifiedAsteroidDataPackage(
            mission=dict(mission),
            asteroid=dict(asteroid),
            observations=self._observations(observations, terrain, spectral, temporal),
            terrain=tuple(terrain),
            spectral=tuple(spectral),
            temporal=tuple(temporal),
            associations=self._associate(terrain, spectral, temporal),
            provenance=self._provenance(terrain, spectral, temporal),
        )

    @staticmethod
    def _observations(ingested, terrain, spectral, temporal) -> tuple[ObservationMetadata, ...]:
        seen: dict[str, ObservationMetadata] = {}
        for metadata in ingested:
            seen.setdefault(metadata.observation_id, metadata)
        for record in (*terrain, *spectral):
            seen.setdefault(record.observation.observation_id, record.observation)
        for change in temporal:
            seen.setdefault(change.previous.observation_id, change.previous)
            seen.setdefault(change.current.observation_id, change.current)
        return tuple(seen.values())

    @staticmethod
    def _associate(terrain, spectral, temporal) -> tuple[CrossModelAssociation, ...]:
        groups: dict[str, dict[str, list]] = defaultdict(
            lambda: {"terrain": [], "spectral": [], "temporal": []}
        )
        for feature in terrain:
            groups[feature.spatial.region_id]["terrain"].append(feature)
        for region in spectral:
            groups[region.spatial.region_id]["spectral"].append(region)
        for change in temporal:
            groups[change.spatial.region_id]["temporal"].append(change)

        associations = []
        for region_id in sorted(groups):
            group = groups[region_id]
            if sum(1 for records in group.values() if records) < 2:
                continue
            confidences = [record.confidence for records in group.values() for record in records]
            associations.append(
                CrossModelAssociation(
                    region_id=region_id,
                    terrain_feature_ids=tuple(item.feature_id for item in group["terrain"]),
                    spectral_region_ids=tuple(item.region_record_id for item in group["spectral"]),
                    change_ids=tuple(item.change_id for item in group["temporal"]),
                    combined_confidence=sum(confidences) / len(confidences),
                )
            )
        return tuple(associations)

    @staticmethod
    def _provenance(terrain, spectral, temporal) -> tuple[dict[str, Any], ...]:
        models: dict[tuple[str, str], ProcessingMetadata] = {}
        for record in (*terrain, *spectral, *temporal):
            key = (record.processing.model_name, record.processing.model_version)
            models.setdefault(key, record.processing)
        return tuple(
            {"model_name": name, "model_version": version} for name, version in sorted(models)
        )
