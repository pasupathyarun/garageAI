"""
Unit Test Suite for Phase 6A: Car Damage Dataset Preparation Pipeline (CarDD).

Tests:
  1. Bounding box COCO to YOLO normalization
  2. Polygon segmentation COCO to YOLO normalization
  3. Category mapping to CARDD_CLASSES
  4. Train/Val/Test conversion pipeline
  5. Dataset integrity validator (pass & failure detection)
  6. Statistical analyzer and report generation
  7. Dataset YAML configurations

Run with:
    python3 tests/test_damage_dataset_pipeline.py
"""

import os
import sys
import json
import shutil
import tempfile
import unittest
import yaml

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.datasets.cardd_config import (
    CARDD_CLASSES,
    CLASS_TO_ID,
    ID_TO_CLASS,
    DETECTION_DIR,
    SEGMENTATION_DIR,
)
from backend.datasets.coco_converter import (
    CarDDCOCOConverter,
    coco_bbox_to_yolo,
    coco_polygon_to_yolo,
    clamp,
)
from backend.datasets.dataset_validator import CarDDDatasetValidator
from backend.datasets.dataset_analyzer import CarDDDatasetAnalyzer


class TestDamageDatasetPipeline(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp(prefix="test_cardd_pipeline_")
        self.raw_dir = os.path.join(self.test_dir, "raw")
        self.det_dir = os.path.join(self.test_dir, "detection")
        self.seg_dir = os.path.join(self.test_dir, "segmentation")
        self.rep_dir = os.path.join(self.test_dir, "reports")

        for d in [self.raw_dir, self.det_dir, self.seg_dir, self.rep_dir]:
            os.makedirs(d, exist_ok=True)

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    # ── Test 1: Bounding Box Conversion ───────────────────────────────────────
    def test_01_coco_bbox_to_yolo(self):
        # Image size 1000x800, box at x=100, y=200, w=400, h=200
        # Expected: cx = (100 + 200)/1000 = 0.3, cy = (200 + 100)/800 = 0.375, w = 0.4, h = 0.25
        cx, cy, w, h = coco_bbox_to_yolo([100, 200, 400, 200], 1000, 800)
        self.assertEqual(cx, 0.3)
        self.assertEqual(cy, 0.375)
        self.assertEqual(w, 0.4)
        self.assertEqual(h, 0.25)

        # Clamping check: box exceeding frame
        cx, cy, w, h = coco_bbox_to_yolo([900, 700, 300, 300], 1000, 800)
        self.assertLessEqual(cx, 1.0)
        self.assertLessEqual(cy, 1.0)

    # ── Test 2: Polygon Segmentation Normalization ────────────────────────────
    def test_02_coco_polygon_to_yolo(self):
        # Image 1000x500
        raw_poly = [100, 100, 300, 100, 300, 300, 100, 300]
        norm_poly = coco_polygon_to_yolo(raw_poly, 1000, 500)
        expected = [0.1, 0.2, 0.3, 0.2, 0.3, 0.6, 0.1, 0.6]
        self.assertEqual(norm_poly, expected)

    # ── Test 3: Category Mapping ──────────────────────────────────────────────
    def test_03_category_mapping(self):
        converter = CarDDCOCOConverter(output_root=self.test_dir)
        coco_cats = {1: "dent", 2: "Scratch", 3: "GLASS-SHATTER", 99: "unknown_damage"}

        self.assertEqual(converter.map_category_id(1, coco_cats), CLASS_TO_ID["dent"])
        self.assertEqual(converter.map_category_id(2, coco_cats), CLASS_TO_ID["scratch"])
        self.assertEqual(converter.map_category_id(3, coco_cats), CLASS_TO_ID["glass_shatter"])
        self.assertIsNone(converter.map_category_id(99, coco_cats))

    # ── Test 4: Conversion Pipeline ───────────────────────────────────────────
    def test_04_coco_to_yolo_conversion(self):
        # Create a mock COCO dataset
        images_dir = os.path.join(self.raw_dir, "images")
        os.makedirs(images_dir, exist_ok=True)
        img_file = "test_panel.jpg"
        img_path = os.path.join(images_dir, img_file)
        with open(img_path, "wb") as f:
            f.write(b"fake_image_bytes")

        coco_data = {
            "categories": [{"id": 1, "name": "dent"}, {"id": 2, "name": "scratch"}],
            "images": [{"id": 101, "file_name": img_file, "width": 800, "height": 600}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 101,
                    "category_id": 1,
                    "bbox": [100, 100, 200, 150],
                    "segmentation": [[100, 100, 300, 100, 300, 250, 100, 250]],
                }
            ],
        }
        json_path = os.path.join(self.raw_dir, "instances_train.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(coco_data, f)

        converter = CarDDCOCOConverter(output_root=self.det_dir)
        converter.segmentation_dir = self.seg_dir
        stats = converter.convert_split(json_path, images_dir, split_name="train", copy_images=True)

        self.assertEqual(stats["total_images"], 1)
        self.assertEqual(stats["detection_labels_written"], 1)
        self.assertEqual(stats["segmentation_labels_written"], 1)

        # Check label content
        det_lbl = os.path.join(self.det_dir, "labels", "train", "test_panel.txt")
        self.assertTrue(os.path.exists(det_lbl))
        with open(det_lbl, "r") as f:
            line = f.readline().strip()
            parts = line.split()
            self.assertEqual(parts[0], "0")  # class 0 = dent
            self.assertEqual(len(parts), 5)

        seg_lbl = os.path.join(self.seg_dir, "labels", "train", "test_panel.txt")
        self.assertTrue(os.path.exists(seg_lbl))
        with open(seg_lbl, "r") as f:
            line = f.readline().strip()
            parts = line.split()
            self.assertEqual(parts[0], "0")  # class 0 = dent
            self.assertEqual(len(parts), 9)  # class + 8 coords (4 vertices)

    # ── Test 5: Dataset Validator ─────────────────────────────────────────────
    def test_05_dataset_validator(self):
        validator = CarDDDatasetValidator(detection_dir=self.det_dir, segmentation_dir=self.seg_dir)

        # 1. Valid detection line
        ok, err = validator.validate_detection_label_line("0 0.5 0.5 0.2 0.3", 1, "test.txt")
        self.assertTrue(ok)
        self.assertIsNone(err)

        # 2. Out of bounds detection line
        ok, err = validator.validate_detection_label_line("0 1.5 0.5 0.2 0.3", 1, "test.txt")
        self.assertFalse(ok)
        self.assertIn("out of normalized bounds", err)

        # 3. Invalid class ID
        ok, err = validator.validate_detection_label_line("99 0.5 0.5 0.2 0.3", 1, "test.txt")
        self.assertFalse(ok)
        self.assertIn("Invalid class ID", err)

        # 4. Valid segmentation line
        ok, err = validator.validate_segmentation_label_line("1 0.1 0.1 0.3 0.1 0.2 0.4", 1, "test.txt")
        self.assertTrue(ok)
        self.assertIsNone(err)

        # 5. Invalid segmentation line (odd number of coordinates)
        ok, err = validator.validate_segmentation_label_line("1 0.1 0.1 0.3 0.1 0.2", 1, "test.txt")
        self.assertFalse(ok)

    # ── Test 6: Dataset Analyzer & Report Generator ───────────────────────────
    def test_06_dataset_analyzer(self):
        analyzer = CarDDDatasetAnalyzer(
            detection_dir=self.det_dir,
            segmentation_dir=self.seg_dir,
            reports_dir=self.rep_dir,
        )
        report = analyzer.generate_report()
        self.assertIn("detection", report)
        self.assertIn("segmentation", report)
        self.assertTrue(os.path.exists(os.path.join(self.rep_dir, "summary_report.md")))
        self.assertTrue(os.path.exists(os.path.join(self.rep_dir, "summary_report.json")))

    # ── Test 7: YAML Dataset Manifests ────────────────────────────────────────
    def test_07_yaml_manifests(self):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        det_yaml = os.path.join(project_root, "datasets", "detection", "cardd", "cardd_detection.yaml")
        seg_yaml = os.path.join(project_root, "datasets", "segmentation", "cardd", "cardd_segmentation.yaml")

        self.assertTrue(os.path.exists(det_yaml))
        self.assertTrue(os.path.exists(seg_yaml))

        with open(det_yaml, "r") as f:
            d_cfg = yaml.safe_load(f)
            self.assertEqual(d_cfg["nc"], 6)
            self.assertEqual(d_cfg["names"][0], "dent")
            self.assertEqual(d_cfg["names"][1], "scratch")

        with open(seg_yaml, "r") as f:
            s_cfg = yaml.safe_load(f)
            self.assertEqual(s_cfg["nc"], 6)
            self.assertEqual(s_cfg["names"][3], "glass_shatter")


def run_tests():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestDamageDatasetPipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
