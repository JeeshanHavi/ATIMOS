"""Tests for the AUDP package schema and readers."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ADFS import AsteroidDataFusion, Finding, SpatialRegion
from AUDP import load_audp, summarize_audp


def _finding(fid: str, module: str, label: str) -> Finding:
    return Finding(
        module=module,
        kind="test",
        label=label,
        confidence=0.7,
        finding_id=fid,
        spatial=SpatialRegion(center=(0.0, 0.0, 1.0), radius_m=5.0),
    )


class AUDPTests(unittest.TestCase):
    def test_round_trip_load_and_summarize(self) -> None:
        fusion = AsteroidDataFusion()
        fusion.ingest(_finding("t1", "aticm", "boulder"))
        fusion.ingest(_finding("s1", "amimm", "olivine"))
        package = fusion.build_package(
            mission_metadata={"mission_id": "M1"},
            asteroid_metadata={"body": "Bennu"},
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audp.json"
            package.write(path)
            payload = load_audp(path)
            summary = summarize_audp(payload)

        self.assertEqual(payload["format_version"], 1)
        self.assertEqual(summary["finding_count"], 2)
        self.assertEqual(summary["association_count"], 1)
        self.assertEqual(summary["modules"], ["amimm", "aticm"])
        self.assertEqual(summary["asteroid"]["body"], "Bennu")

    def test_load_rejects_bad_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text('{"format_version": 99}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_audp(path)


if __name__ == "__main__":
    unittest.main()
