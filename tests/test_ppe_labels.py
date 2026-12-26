"""
Regression tests for Day 2: Model manifest integrity, explicit PPE label mapping,
negative label preservation, conflict resolution, and exclusive worker association.
"""
import hashlib
import json
import sys
import unittest
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.detectors.ppe_detector import PPEDetector, map_ppe_label
from src.visualizer import HUDVisualizer


class _DummyBox:
    def __init__(self, cls_id: int, conf: float, xyxy):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [np.array(xyxy, dtype=float)]


class _DummyResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeYOLOModel:
    def __init__(self, names, detections):
        self.names = names
        self._detections = detections

    def __call__(self, frame, conf=0.35, verbose=False):
        boxes = [_DummyBox(cls_id, c, xyxy) for cls_id, c, xyxy in self._detections if c >= conf]
        return [_DummyResult(boxes)]


def _make_detector(primary_names=None, primary_dets=None, vest_names=None, vest_dets=None):
    det = PPEDetector(ppe_model_path="", vest_model_path="", conf_threshold=0.35)
    det.model_ppe = _FakeYOLOModel(primary_names or {}, primary_dets or []) if primary_names is not None else None
    det.model_vest = _FakeYOLOModel(vest_names or {}, vest_dets or []) if vest_names is not None else None
    return det


class TestExplicitLabelMapping(unittest.TestCase):
    def test_positive_and_negative_exact_mappings(self):
        self.assertEqual(map_ppe_label("helmet"), ("helmet", "positive"))
        self.assertEqual(map_ppe_label("Vest"), ("vest", "positive"))
        self.assertEqual(map_ppe_label("Gloves"), ("gloves", "positive"))
        self.assertEqual(map_ppe_label("safety_shoe"), ("safety_shoes", "positive"))
        self.assertEqual(map_ppe_label("no-vest"), ("vest", "negative"))
        self.assertEqual(map_ppe_label("no_vest"), ("vest", "negative"))
        self.assertEqual(map_ppe_label("no-helmet"), ("helmet", "negative"))
        self.assertEqual(map_ppe_label("no_helmet"), ("helmet", "negative"))

    def test_substring_traps_rejected(self):
        for unknown in ["vest_tag", "unvested", "helmet_rack", "not_a_vest", "unknown_no_vest_hint"]:
            self.assertIsNone(map_ppe_label(unknown), f"Unexpected substring match for {unknown}")


class TestPPEDetectorRules(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.worker = [{"bbox": [100.0, 100.0, 220.0, 380.0], "confidence": 0.9}]

    def test_positive_helmet_and_vest_is_compliant(self):
        det = _make_detector(
            primary_names={2: "helmet"},
            primary_dets=[(2, 0.88, [130, 105, 190, 155])],
            vest_names={0: "Gloves", 1: "Vest", 5: "safety_shoe"},
            vest_dets=[
                (1, 0.85, [115, 180, 205, 290]),
                (0, 0.72, [105, 250, 130, 285]),
                (5, 0.81, [130, 340, 190, 375]),
            ],
        )
        res = det.detect(self.frame, person_boxes=self.worker)
        self.assertEqual(res["compliance_rate"], 100.0)
        w = res["worker_reports"][0]
        self.assertTrue(w["is_compliant"])
        self.assertEqual(w["status"], "COMPLIANT")
        self.assertIn("helmet", w["detected_gear"])
        self.assertIn("vest", w["detected_gear"])
        self.assertIn("gloves", w["detected_gear"])
        self.assertIn("safety_shoes", w["detected_gear"])
        self.assertEqual(res["total_violations"], 0)

    def test_helmet_plus_no_vest_never_compliant(self):
        det = _make_detector(
            primary_names={2: "helmet", 10: "no-vest"},
            primary_dets=[
                (2, 0.91, [130, 105, 190, 155]),
                (10, 0.84, [115, 180, 205, 290]),
            ],
        )
        res = det.detect(self.frame, person_boxes=self.worker)
        self.assertEqual(res["compliance_rate"], 0.0)
        w = res["worker_reports"][0]
        self.assertFalse(w["is_compliant"])
        self.assertEqual(w["status"], "NON_COMPLIANT")
        self.assertIn("vest", w["missing_gear"])
        self.assertIn("no_vest", w["negative_labels"])
        self.assertTrue(any(v["type"] == "WORKER_NON_COMPLIANT" and "vest" in v["gear"] for v in res["violations"]))

    def test_conflicting_helmet_and_no_helmet_never_compliant(self):
        det = _make_detector(
            primary_names={2: "helmet", 6: "no_helmet"},
            primary_dets=[
                (2, 0.89, [130, 105, 190, 155]),
                (6, 0.77, [132, 108, 188, 152]),
            ],
            vest_names={1: "Vest"},
            vest_dets=[(1, 0.85, [115, 180, 205, 290])],
        )
        res = det.detect(self.frame, person_boxes=self.worker)
        w = res["worker_reports"][0]
        self.assertFalse(w["is_compliant"])
        self.assertEqual(w["status"], "NON_COMPLIANT")
        self.assertNotIn("helmet", w["detected_gear"])
        self.assertIn("helmet", w["conflicting_gear"])
        self.assertIn("helmet", w["missing_gear"])
        self.assertEqual(res["compliance_rate"], 0.0)

    def test_conflicting_vest_and_no_vest_never_compliant(self):
        det = _make_detector(
            primary_names={2: "helmet", 10: "no-vest"},
            primary_dets=[
                (2, 0.89, [130, 105, 190, 155]),
                (10, 0.76, [118, 182, 202, 288]),
            ],
            vest_names={1: "Vest"},
            vest_dets=[(1, 0.85, [115, 180, 205, 290])],
        )
        res = det.detect(self.frame, person_boxes=self.worker)
        w = res["worker_reports"][0]
        self.assertFalse(w["is_compliant"])
        self.assertNotIn("vest", w["detected_gear"])
        self.assertIn("vest", w["conflicting_gear"])
        self.assertIn("vest", w["missing_gear"])

    def test_negative_recommended_gear_preserved(self):
        det = _make_detector(
            primary_names={4: "no_glove", 2: "helmet"},
            primary_dets=[
                (2, 0.90, [130, 105, 190, 155]),
                (4, 0.75, [105, 240, 140, 280]),
            ],
            vest_names={1: "Vest"},
            vest_dets=[(1, 0.85, [115, 180, 205, 290])],
        )
        res = det.detect(self.frame, person_boxes=self.worker)
        w = res["worker_reports"][0]
        self.assertFalse(w["is_compliant"])
        self.assertIn("gloves", w["missing_gear"])
        self.assertIn("no_gloves", w["negative_labels"])

    def test_short_worker_missing_vest_has_consistent_violation_and_hud(self):
        short_worker = [{"bbox": [100.0, 200.0, 160.0, 300.0], "confidence": 0.88}]  # height = 100px <= 120px
        det = _make_detector(
            primary_names={2: "helmet"},
            primary_dets=[(2, 0.88, [115, 202, 145, 228])],
        )
        res = det.detect(self.frame, person_boxes=short_worker)
        w = res["worker_reports"][0]
        self.assertFalse(w["is_compliant"])
        self.assertEqual(w["missing_gear"], ["vest"])
        self.assertEqual(len(res["violations"]), 1)

        vis = HUDVisualizer()
        out = vis.render(self.frame, {"ppe": res}, show_zones=False, show_hud=False)
        self.assertEqual(out.shape, self.frame.shape)

    def test_exclusive_assignment_for_overlapping_workers(self):
        workers = [
            {"bbox": [100.0, 100.0, 220.0, 380.0], "confidence": 0.9},
            {"bbox": [120.0, 100.0, 240.0, 380.0], "confidence": 0.85},
        ]
        det = _make_detector(
            primary_names={2: "helmet"},
            primary_dets=[(2, 0.90, [130, 105, 190, 155])],
            vest_names={1: "Vest"},
            vest_dets=[(1, 0.85, [115, 180, 205, 290])],
        )
        res = det.detect(self.frame, person_boxes=workers)
        compliant_workers = [w for w in res["worker_reports"] if w["is_compliant"]]
        self.assertEqual(len(compliant_workers), 1)
        self.assertEqual(res["compliance_rate"], 50.0)

    def test_unassociated_negative_label_preserved(self):
        det = _make_detector(
            primary_names={6: "no-vest"},
            primary_dets=[(6, 0.82, [200, 200, 280, 300])],
        )
        res = det.detect(self.frame, person_boxes=[])
        self.assertEqual(res["total_violations"], 1)
        self.assertEqual(res["violations"][0]["type"], "MISSING_PPE")
        self.assertEqual(res["violations"][0]["gear"], "vest")


class TestModelManifestChecksums(unittest.TestCase):
    def test_manifest_matches_disk_files(self):
        manifest_path = REPO_ROOT / "models" / "manifest.json"
        self.assertTrue(manifest_path.exists(), "models/manifest.json missing")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = manifest.get("models", [])
        self.assertEqual(len(entries), 5)

        for entry in entries:
            model_file = REPO_ROOT / entry["path"]
            self.assertTrue(model_file.exists(), f"Missing model file {model_file}")
            actual_bytes = model_file.stat().st_size
            actual_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
            self.assertEqual(actual_bytes, entry["bytes"])
            self.assertEqual(actual_sha, entry["sha256"])


if __name__ == "__main__":
    unittest.main()
