"""Tests for ADFS finding normalization, association, and AUDP output."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ADFS import (
    AsteroidDataFusion,
    Finding,
    SpatialRegion,
    findings_from_predictions,
    write_findings,
)


def make_finding(
    finding_id: str,
    module: str,
    label: str = "boulder",
    confidence: float = 0.8,
    center=(0.0, 0.0, 1.0),
    radius_m: float = 5.0,
) -> Finding:
    return Finding(
        module=module,
        kind="test_kind",
        label=label,
        confidence=confidence,
        finding_id=finding_id,
        spatial=SpatialRegion(center=center, radius_m=radius_m),
    )


class ADFSTests(unittest.TestCase):
    def test_ingest_and_validate(self) -> None:
        fusion = AsteroidDataFusion()
        fusion.ingest(make_finding("f1", "aticm"))
        self.assertEqual(len(fusion.findings), 1)
        with self.assertRaises(ValueError):
            fusion.ingest(make_finding("f2", "unknown_module"))
        bad = make_finding("f3", "amimm")
        object.__setattr__(bad, "confidence", 1.5)
        with self.assertRaises(ValueError):
            fusion.ingest(bad)

    def test_spatial_association(self) -> None:
        fusion = AsteroidDataFusion()
        fusion.ingest(make_finding("t1", "aticm", center=(0, 0, 1), radius_m=5))
        fusion.ingest(make_finding("s1", "amimm", label="olivine", center=(0, 0, 1.1), radius_m=5))
        fusion.ingest(
            make_finding("c1", "agsom", label="no_change", center=(10, 0, 0), radius_m=1)
        )
        associations = fusion.associate()
        self.assertEqual(len(associations), 2)
        sizes = sorted(len(a.members) for a in associations)
        self.assertEqual(sizes, [1, 2])
        multi = next(a for a in associations if len(a.members) == 2)
        self.assertEqual(multi.modules, ["amimm", "aticm"])
        self.assertFalse(multi.to_dict()["label_agreement"])

    def test_unlocated_findings_grouped(self) -> None:
        fusion = AsteroidDataFusion()
        fusion.ingest(
            Finding(module="aticm", kind="k", label="ridge", confidence=0.5,
                    finding_id="u1", spatial=None)
        )
        associations = fusion.associate()
        self.assertEqual(len(associations), 1)
        self.assertEqual(associations[0].association_id, "unlocated")

    def test_build_package_and_write(self) -> None:
        fusion = AsteroidDataFusion()
        fusion.ingest(make_finding("t1", "aticm"))
        fusion.ingest(make_finding("s1", "amimm", label="olivine"))
        package = fusion.build_package(
            mission_metadata={"mission_id": "M1"},
            asteroid_metadata={"body": "Bennu"},
        )
        payload = package.to_dict()
        self.assertEqual(payload["format_version"], 1)
        self.assertEqual(payload["terrain_intelligence"]["record_count"], 1)
        self.assertEqual(payload["spectral_intelligence"]["record_count"], 1)
        self.assertEqual(len(payload["cross_model_associations"]), 1)
        self.assertEqual(payload["mission_metadata"]["mission_id"], "M1")

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "audp.json"
            package.write(out)
            self.assertTrue(out.is_file())

    def test_empty_fusion_rejected(self) -> None:
        with self.assertRaises(Exception):
            AsteroidDataFusion().build_package()

    def test_findings_from_predictions(self) -> None:
        predictions = [
            {"class": "boulder", "confidence": 0.9},
            {"class": "crater", "confidence": 0.1},
        ]
        findings = findings_from_predictions(
            module="aticm",
            kind="terrain_classification",
            predictions=predictions,
            id_seed="img1:ckpt",
            source_ref="ckpt.pt",
        )
        self.assertEqual(len(findings), 2)
        self.assertEqual(findings[0].module, "aticm")
        self.assertEqual(findings[0].label, "boulder")
        self.assertEqual(findings[0].processing["rank"], 1)
        self.assertNotEqual(findings[0].finding_id, findings[1].finding_id)
        for finding in findings:
            finding.validate()

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "findings.json"
            write_findings(findings, out)
            fusion = AsteroidDataFusion()
            fusion.ingest_many(__import__("json").loads(out.read_text())["findings"])
            self.assertEqual(len(fusion.findings), 2)


if __name__ == "__main__":
    unittest.main()
