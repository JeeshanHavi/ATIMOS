"""Smoke tests for the ATICM dataset and neural-network baseline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ATICM.ai_models import TerrainClassifier
from ATICM.config import DataConfig, ModelConfig
from ATICM.data_ingestion import build_manifest, load_taxonomy
from ATICM.loaders import DatasetLayoutError, build_dataloaders, discover_dataset
from ATICM.main import _checkpoint_model
from ATICM.preprocessing import to_rgb
from ATICM.training import EpochMetrics, classification_report, save_checkpoint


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


    def test_sixteen_bit_images_are_rescaled_not_clipped(self) -> None:
        gradient = np.linspace(0, 65535, 64 * 64).reshape(64, 64).astype(np.uint16)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "gradient.tif"
            Image.fromarray(gradient).save(path)
            with Image.open(path) as source:
                rgb = np.asarray(to_rgb(source))
        self.assertEqual(rgb.shape, (64, 64, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertEqual(int(rgb.min()), 0)
        self.assertEqual(int(rgb.max()), 255)
        self.assertAlmostEqual(float(rgb.mean()), 127.5, delta=1.0)

    def test_float_reflectance_is_scaled_from_unit_range(self) -> None:
        reflectance = Image.fromarray(np.full((8, 8), 0.5, dtype=np.float32), mode="F")
        self.assertEqual(int(np.asarray(to_rgb(reflectance))[0, 0, 0]), 128)

    def test_missing_float_pixels_do_not_compress_contrast(self) -> None:
        values = np.array([[100.0, 200.0], [np.nan, 150.0]], dtype=np.float32)
        rgb = np.asarray(to_rgb(Image.fromarray(values, mode="F")))[..., 0]
        self.assertEqual(rgb.tolist(), [[0, 255], [0, 128]])

    def test_val_directory_is_not_a_class_without_train_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for label in ("boulder", "val"):
                destination = root / label
                destination.mkdir(parents=True)
                for index in range(2):
                    Image.new("RGB", (40, 40), (index, 0, 0)).save(destination / f"{index}.png")
            bundle = discover_dataset(DataConfig(root=root, image_size=32))
            self.assertEqual(bundle.class_names, ("boulder", "val"))
            self.assertEqual(len(bundle.train) + len(bundle.validation), 4)

            (root / "val" / "0.png").unlink()
            (root / "val" / "1.png").unlink()
            with self.assertRaises(DatasetLayoutError):
                discover_dataset(DataConfig(root=root, image_size=32))

    def test_checkpoint_round_trip_uses_safe_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "best.pt"
            config = ModelConfig(base_channels=8)
            model = TerrainClassifier(2, config)
            save_checkpoint(path, model, ("boulder", "crater"), config, 32, 1, EpochMetrics(0.5, 1.0, 2))
            checkpoint, restored = _checkpoint_model(path, torch.device("cpu"))
        self.assertEqual(tuple(checkpoint["class_names"]), ("boulder", "crater"))
        self.assertFalse(restored.training)
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, restored.state_dict()[name]))


if __name__ == "__main__":
    unittest.main()
