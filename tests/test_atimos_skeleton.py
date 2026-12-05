"""Tests for the ATIMOS package skeleton: models -> ADFS -> unified data package."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from atimos import ADFS, ATIMOSPipeline
from atimos.core import ObservationMetadata, ProcessingMetadata, SpatialReference
from atimos.export import write_package_json
from atimos.ingestion import Observation, ObservationKind
from atimos.observation import SurfaceChange
from atimos.spectral import SpectralRegion
from atimos.terrain import TerrainFeature, terrain_feature_from_aticm
from atimos.visualization import summarize

EARLY = ObservationMetadata("obs-1", instrument="PolyCam", acquired_at=datetime(2019, 3, 1, tzinfo=timezone.utc))
LATE = ObservationMetadata("obs-2", instrument="PolyCam", acquired_at=datetime(2020, 3, 1, tzinfo=timezone.utc))
REGION = SpatialReference("nightingale", latitude_deg=56.0, longitude_deg=43.0)


def _processing(name: str) -> ProcessingMetadata:
    return ProcessingMetadata(model_name=name, model_version="0.1.0")


def _readme_example() -> tuple[list, list, list]:
    """Boulder field + mineral anomaly + temporal change in one region (README ADFS example)."""

    terrain = [TerrainFeature("t1", "boulder", REGION, 0.9, LATE, _processing("ATICM"))]
    spectral = [SpectralRegion("s1", REGION, "hydrated_phyllosilicate", 0.6, LATE, _processing("spectral"))]
    temporal = [
        SurfaceChange("c1", REGION, "particle_ejection", 0.3, 0.75, EARLY, LATE, _processing("change"))
    ]
    other_region = SpatialReference("osprey")
    terrain.append(TerrainFeature("t2", "crater", other_region, 0.8, EARLY, _processing("ATICM")))
    return terrain, spectral, temporal


class ADFSTests(unittest.TestCase):
    def test_records_in_same_region_are_associated_and_originals_kept(self) -> None:
        terrain, spectral, temporal = _readme_example()
        package = ADFS().fuse({"id": "OSIRIS-REx"}, {"name": "Bennu"}, terrain, spectral, temporal)

        self.assertEqual(len(package.associations), 1)
        association = package.associations[0]
        self.assertEqual(association.region_id, "nightingale")
        self.assertEqual(association.terrain_feature_ids, ("t1",))
        self.assertEqual(association.spectral_region_ids, ("s1",))
        self.assertEqual(association.change_ids, ("c1",))
        self.assertAlmostEqual(association.combined_confidence, (0.9 + 0.6 + 0.75) / 3)
        self.assertEqual(package.terrain, tuple(terrain))
        self.assertEqual([o.observation_id for o in package.observations], ["obs-2", "obs-1"])
        self.assertEqual(
            [p["model_name"] for p in package.provenance], ["ATICM", "change", "spectral"]
        )

    def test_package_exports_to_json(self) -> None:
        package = ADFS().fuse({"id": "OSIRIS-REx"}, {"name": "Bennu"}, *_readme_example())
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "package.json"
            write_package_json(package, path)
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["asteroid"]["name"], "Bennu")
        self.assertEqual(payload["temporal"][0]["previous"]["acquired_at"], "2019-03-01T00:00:00+00:00")
        self.assertIn("terrain:       2", summarize(package))


class PipelineTests(unittest.TestCase):
    def test_pipeline_runs_configured_models_through_aticm_adapter(self) -> None:
        observation = Observation(ObservationKind.OPTICAL_IMAGE, Path("bennu.jpg"), LATE, REGION)
        prediction = {
            "image": "bennu.jpg",
            "checkpoint": "models/aticm/best.pt",
            "predictions": [{"class": "boulder", "confidence": 0.87}, {"class": "crater", "confidence": 0.13}],
        }

        class FakeTerrainModel:
            def analyse(self, observations):
                return [terrain_feature_from_aticm(prediction, item, "0.1.0") for item in observations]

        package = ATIMOSPipeline(terrain_model=FakeTerrainModel()).run(
            [observation], {"id": "OSIRIS-REx"}, {"name": "Bennu"}
        )
        self.assertEqual(len(package.terrain), 1)
        self.assertEqual(package.terrain[0].feature_type, "boulder")
        self.assertEqual(package.terrain[0].spatial.region_id, "nightingale")
        self.assertEqual(package.spectral, ())
        self.assertEqual(package.associations, ())

    def test_pipeline_keeps_observations_without_model_output(self) -> None:
        observation = Observation(ObservationKind.MULTISPECTRAL, Path("ovirs.fits"), EARLY, REGION)
        package = ATIMOSPipeline().run([observation], {"id": "OSIRIS-REx"}, {"name": "Bennu"})
        self.assertEqual(package.observations, (EARLY,))


if __name__ == "__main__":
    unittest.main()
