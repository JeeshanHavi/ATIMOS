"""Tests for AUDP HTML report rendering."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ADFS import AsteroidDataFusion, Finding, SpatialRegion
from visualization.report import render_html_report, write_html_report


def _finding(fid: str, module: str, label: str) -> Finding:
    return Finding(
        module=module,
        kind="test_kind",
        label=label,
        confidence=0.8,
        finding_id=fid,
        spatial=SpatialRegion(center=(0.0, 0.0, 1.0), radius_m=5.0),
        source_ref="ckpt.pt",
    )


class VisualizationTests(unittest.TestCase):
    def _audp_path(self, directory: str) -> Path:
        fusion = AsteroidDataFusion()
        fusion.ingest(_finding("t1", "aticm", "boulder"))
        fusion.ingest(_finding("s1", "amimm", "olivine"))
        package = fusion.build_package(asteroid_metadata={"body": "Bennu"})
        path = Path(directory) / "audp.json"
        package.write(path)
        return path

    def test_render_contains_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audp = self._audp_path(tmp)
            html_text = render_html_report(str(audp))
        self.assertIn("Unified Asteroid Data Package", html_text)
        self.assertIn("Terrain Intelligence", html_text)
        self.assertIn("Spectral Intelligence", html_text)
        self.assertIn("boulder", html_text)
        self.assertIn("olivine", html_text)
        self.assertIn("Cross-Model Associations", html_text)
        self.assertIn("Bennu", html_text)

    def test_write_html_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audp = self._audp_path(tmp)
            out = Path(tmp) / "nested" / "report.html"
            write_html_report(str(audp), str(out))
            self.assertTrue(out.is_file())
            self.assertIn("<html>", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
