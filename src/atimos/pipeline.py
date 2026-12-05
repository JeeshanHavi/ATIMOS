"""End-to-end flow: observations -> analytical models -> ADFS -> data package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .adfs import ADFS
from .ingestion import Observation
from .observation import ObservationModel
from .package import UnifiedAsteroidDataPackage
from .spectral import SpectralModel
from .terrain import TerrainModel


@dataclass
class ATIMOSPipeline:
    """Runs whichever models are configured; missing models are skipped."""

    terrain_model: TerrainModel | None = None
    spectral_model: SpectralModel | None = None
    observation_model: ObservationModel | None = None
    adfs: ADFS = field(default_factory=ADFS)

    def run(
        self,
        observations: Iterable[Observation],
        mission: dict[str, Any],
        asteroid: dict[str, Any],
    ) -> UnifiedAsteroidDataPackage:
        observations = list(observations)
        return self.adfs.fuse(
            mission=mission,
            asteroid=asteroid,
            terrain=self.terrain_model.analyse(observations) if self.terrain_model else (),
            spectral=self.spectral_model.analyse(observations) if self.spectral_model else (),
            temporal=self.observation_model.analyse(observations) if self.observation_model else (),
            observations=[observation.metadata for observation in observations],
        )
