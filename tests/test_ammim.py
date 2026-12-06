"""Smoke tests for the AMIMM spectral-classification skeleton."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from AMIMM.ai_models import MineralClassifier
from AMIMM.config import ModelConfig
from AMIMM.data_ingestion import load_mineral_taxonomy
from AMIMM.preprocessing import build_spectrum_transform


class AMIMMSkeletonTests(unittest.TestCase):
    def test_taxonomy_loads(self) -> None:
        taxonomy_path = (
            Path(__file__).resolve().parents[1] / "configs" / "mineral_taxonomy.json"
        )
        taxonomy = load_mineral_taxonomy(taxonomy_path)
        self.assertGreaterEqual(len(taxonomy.classes), 2)
        self.assertIn("olivine", taxonomy.label_ids)

    def test_spectrum_transform_shape(self) -> None:
        transform = build_spectrum_transform(16)
        tensor = transform([float(i) / 16 for i in range(16)])
        self.assertEqual(tuple(tensor.shape), (1, 16))
        self.assertGreaterEqual(float(tensor.min()), 0.0)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_model_forward_pass(self) -> None:
        import torch

        model = MineralClassifier(6, ModelConfig(base_channels=8))
        spectra = torch.rand(4, 1, 64)
        output = model(spectra)
        self.assertEqual(tuple(output.shape), (4, 6))
        self.assertTrue(torch.isfinite(output).all())

    def test_model_requires_two_classes(self) -> None:
        with self.assertRaises(ValueError):
            MineralClassifier(1)


if __name__ == "__main__":
    unittest.main()
