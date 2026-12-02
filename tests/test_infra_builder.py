"""Tests for Model A dataset builder (`training/build_infra_dataset.py`) and portal routes."""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "FINAL PROJECT"))

import build_infra_dataset as bid  # noqa: E402
import server  # noqa: E402


class TestInfraDatasetBuilder(unittest.TestCase):
    def test_canonical_class_remapping(self):
        self.assertEqual(bid.canonical_class_id("Potholes"), 0)
        self.assertEqual(bid.canonical_class_id("broken_traffic_sign"), 1)
        self.assertEqual(bid.canonical_class_id("Damaged Guardrail"), 2)
        self.assertEqual(bid.canonical_class_id("faded crosswalk"), 3)
        self.assertIsNone(bid.canonical_class_id("intact_car"))

    def test_build_dedup_balance_and_negatives(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "src"
            neg = td / "neg"
            out = td / "out"
            (src / "images").mkdir(parents=True)
            (src / "labels").mkdir(parents=True)
            neg.mkdir(parents=True)

            (src / "data.yaml").write_text(yaml.safe_dump({
                "names": {0: "potholes", 1: "damaged_sign", 2: "broken_divider", 3: "faded_zebra"}
            }), encoding="utf-8")

            # 12 pothole images + 2 damaged_sign images (plus 1 exact duplicate)
            for i in range(14):
                img = cv2.GaussianBlur(rng.integers(0, 255, (160, 200, 3), dtype=np.uint8), (11, 11), 0)
                if i == 13:
                    img = cv2.imread(str(src / "images" / "img_00.jpg"))
                cv2.imwrite(str(src / "images" / f"img_{i:02d}.jpg"), img)
                cls_id = 1 if i in (10, 11) else 0
                (src / "labels" / f"img_{i:02d}.txt").write_text(f"{cls_id} 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            for j in range(4):
                cv2.imwrite(str(neg / f"clean_{j}.jpg"), rng.integers(0, 255, (160, 200, 3), dtype=np.uint8))

            rep = bid.build_dataset([src], [neg], out, seed=42, balance=True)
            self.assertEqual(rep["duplicates_dropped"], 1)
            cfg = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
            self.assertEqual(cfg["names"], {0: "pothole", 1: "damaged_sign", 2: "damaged_divider", 3: "faded_zebra_crossing"})
            self.assertTrue((out / "images" / "train").is_dir())
            self.assertTrue((out / "labels" / "train").is_dir())


class TestAllPortalsRespond(unittest.TestCase):
    def test_all_html_routes_return_200(self):
        client = server.app.test_client()
        for route in ("/", "/pwd", "/police", "/hospital", "/mobile/", "/citizen", "/frontend/", "/api/health", "/api/public/hazards"):
            resp = client.get(route)
            self.assertEqual(resp.status_code, 200, f"{route} returned {resp.status_code}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
