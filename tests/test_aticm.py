"""Smoke tests for the ATICM dataset and neural-network baseline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ATICM.ai_models import TerrainClassifier
from ATICM.config import DataConfig, ModelConfig
from ATICM.data_ingestion import build_manifest, load_taxonomy
from ATICM.loaders import build_dataloaders, discover_dataset
from ATICM.training import classification_report


class ATICMSmokeTests(unittest.TestCase):
    def test_dataset_and_model_forward_pass(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for split in ("train", "val"):
                for label, color in (("boulder", (120, 120, 120)), ("crater", (30, 30, 30))):
                    destination = root / split / label
                    destination.mkdir(parents=True)
                    Image.new("RGB", (40, 40), color).save(destination / "sample.png")

            config = DataConfig(root=root, image_size=32, batch_size=2)
            bundle = discover_dataset(config)
            loaders = build_dataloaders(bundle, config)
            images, labels = next(iter(loaders.train))

            self.assertEqual(bundle.class_names, ("boulder", "crater"))
            self.assertEqual(tuple(images.shape), (2, 3, 32, 32))
            self.assertEqual(tuple(labels.shape), (2,))
            output = TerrainClassifier(2, ModelConfig(base_channels=8))(images)
            self.assertEqual(tuple(output.shape), (2, 2))
            self.assertTrue(torch.isfinite(output).all())

            report = classification_report(
                TerrainClassifier(2, ModelConfig(base_channels=8)),
                loaders.validation,
                bundle.class_names,
                torch.device("cpu"),
            )
            self.assertEqual(report["samples"], 2)
            self.assertEqual(len(report["confusion_matrix"]["values"]), 2)

    def test_manifest_records_image_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for label, color in (("boulder", (120, 120, 120)), ("crater", (30, 30, 30))):
                destination = root / "train" / label
                destination.mkdir(parents=True)
                Image.new("RGB", (40, 24), color).save(destination / "sample.png")
            taxonomy_path = Path(__file__).resolve().parents[1] / "configs" / "terrain_taxonomy.json"
            manifest = build_manifest(root, load_taxonomy(taxonomy_path))

            self.assertEqual(manifest["record_count"], 2)
            record = manifest["records"][0]
            self.assertEqual(record["file"]["width_px"], 40)
            self.assertEqual(len(record["file"]["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
