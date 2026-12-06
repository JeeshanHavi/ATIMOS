"""Smoke tests for the AGSOM change-detection skeleton."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from AGSOM.ai_models import ChangeDetector
from AGSOM.config import ModelConfig
from AGSOM.data_ingestion import load_change_taxonomy
from AGSOM.preprocessing import build_pair_transform


class AGSOMSkeletonTests(unittest.TestCase):
    def test_change_taxonomy_loads(self) -> None:
        taxonomy_path = (
            Path(__file__).resolve().parents[1] / "configs" / "change_events.json"
        )
        taxonomy = load_change_taxonomy(taxonomy_path)
        self.assertGreaterEqual(len(taxonomy.classes), 2)
        self.assertIn("no_change", taxonomy.label_ids)

    def test_pair_transform_shape(self) -> None:
        import torch
        from PIL import Image

        transform = build_pair_transform(32)
        image = Image.new("RGB", (16, 16), (128, 128, 128))
        tensor = transform(image)
        self.assertEqual(tuple(tensor.shape), (3, 32, 32))
        self.assertTrue(torch.isfinite(tensor).all())

    def test_model_forward_pass(self) -> None:
        import torch

        model = ChangeDetector(6, ModelConfig(base_channels=8))
        before = torch.rand(2, 3, 64, 64)
        after = torch.rand(2, 3, 64, 64)
        output = model(before, after)
        self.assertEqual(tuple(output.shape), (2, 6))
        self.assertTrue(torch.isfinite(output).all())

    def test_model_requires_two_classes(self) -> None:
        with self.assertRaises(ValueError):
            ChangeDetector(1)


if __name__ == "__main__":
    unittest.main()
