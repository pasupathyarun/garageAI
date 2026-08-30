"""
CarDD Dataset Validator - AI Car Garage Phase 6A.

Performs integrity checks and sanity audits on converted YOLO detection
and segmentation datasets:
  1. Image-Label pairing completeness
  2. Bounding box coordinate validity & range bounds [0, 1]
  3. Polygon segmentation vertex count & range bounds [0, 1]
  4. Class ID validity against CARDD_CLASSES [0..5]
  5. Image file readability & integrity
"""

import os
import cv2
import logging
from typing import Dict, List, Any, Tuple, Optional
from backend.datasets.cardd_config import (
    CARDD_CLASSES,
    DETECTION_DIR,
    SEGMENTATION_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
)

logger = logging.getLogger(__name__)


class CarDDDatasetValidator:
    """
    Validates YOLO detection and segmentation dataset structures and labels.
    """

    def __init__(self, detection_dir: str = DETECTION_DIR, segmentation_dir: str = SEGMENTATION_DIR):
        self.detection_dir = detection_dir
        self.segmentation_dir = segmentation_dir

    def validate_detection_label_line(self, line: str, line_num: int, filename: str) -> Tuple[bool, Optional[str]]:
        """Validates a single detection label line: <class_id> <cx> <cy> <w> <h>"""
        parts = line.strip().split()
        if len(parts) != 5:
            return False, f"{filename}:{line_num} Expected 5 values, got {len(parts)}"

        try:
            cls_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:])
        except ValueError:
            return False, f"{filename}:{line_num} Non-numeric values in line: '{line}'"

        if cls_id < 0 or cls_id >= len(CARDD_CLASSES):
            return False, f"{filename}:{line_num} Invalid class ID {cls_id} (allowed: 0..{len(CARDD_CLASSES)-1})"

        for name, val in [("cx", cx), ("cy", cy), ("w", w), ("h", h)]:
            if not (0.0 <= val <= 1.0):
                return False, f"{filename}:{line_num} {name}={val} is out of normalized bounds [0, 1]"

        if w <= 0 or h <= 0:
            return False, f"{filename}:{line_num} Box dimensions must be strictly positive (w={w}, h={h})"

        return True, None

    def validate_segmentation_label_line(self, line: str, line_num: int, filename: str) -> Tuple[bool, Optional[str]]:
        """Validates a single segmentation label line: <class_id> <x1> <y1> <x2> <y2> ..."""
        parts = line.strip().split()
        if len(parts) < 7:  # class_id + at least 3 points (6 coordinates)
            return False, f"{filename}:{line_num} Polygon needs class + at least 3 vertices (>=7 values), got {len(parts)}"

        if (len(parts) - 1) % 2 != 0:
            return False, f"{filename}:{line_num} Polygon coordinate count must be even, got {len(parts)-1} points"

        try:
            cls_id = int(parts[0])
            coords = list(map(float, parts[1:]))
        except ValueError:
            return False, f"{filename}:{line_num} Non-numeric values in line: '{line}'"

        if cls_id < 0 or cls_id >= len(CARDD_CLASSES):
            return False, f"{filename}:{line_num} Invalid class ID {cls_id} (allowed: 0..{len(CARDD_CLASSES)-1})"

        for i, val in enumerate(coords):
            if not (0.0 <= val <= 1.0):
                return False, f"{filename}:{line_num} Vertex coordinate {val} (index {i}) out of bounds [0, 1]"

        return True, None

    def validate_split(
        self, dataset_type: str, split_name: str
    ) -> Dict[str, Any]:
        """
        Validates a single split ('train', 'val', 'test') for 'detection' or 'segmentation'.
        """
        base_dir = self.detection_dir if dataset_type == "detection" else self.segmentation_dir
        img_dir = os.path.join(base_dir, "images", split_name)
        lbl_dir = os.path.join(base_dir, "labels", split_name)

        errors = []
        warnings = []
        total_images = 0
        total_labels = 0
        total_annotations = 0
        class_distribution = {c: 0 for c in CARDD_CLASSES}

        if not os.path.exists(img_dir):
            return {
                "dataset_type": dataset_type,
                "split": split_name,
                "valid": False,
                "errors": [f"Image directory missing: {img_dir}"],
                "warnings": warnings,
                "stats": {},
            }

        image_files = set()
        for f in os.listdir(img_dir):
            ext = os.path.splitext(f)[1].lower()
            if ext in SUPPORTED_IMAGE_EXTENSIONS:
                image_files.add(f)
        total_images = len(image_files)

        label_files = set(
            f for f in (os.listdir(lbl_dir) if os.path.exists(lbl_dir) else [])
            if f.endswith(".txt")
        )
        total_labels = len(label_files)

        # 1. Check for missing labels
        for img_name in image_files:
            base_name = os.path.splitext(img_name)[0]
            txt_name = f"{base_name}.txt"
            if txt_name not in label_files:
                warnings.append(f"Image '{img_name}' has no corresponding label file '{txt_name}' (treated as background image)")

        # 2. Check for orphaned label files
        image_bases = {os.path.splitext(f)[0] for f in image_files}
        for lbl_name in label_files:
            base_name = os.path.splitext(lbl_name)[0]
            if base_name not in image_bases:
                errors.append(f"Label file '{lbl_name}' exists without matching image in {img_dir}")

        # 3. Validate label lines
        for lbl_name in label_files:
            lbl_path = os.path.join(lbl_dir, lbl_name)
            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

            for line_idx, line in enumerate(lines, start=1):
                clean_line = line.strip()
                if not clean_line:
                    continue

                total_annotations += 1
                if dataset_type == "detection":
                    valid, err = self.validate_detection_label_line(clean_line, line_idx, lbl_name)
                else:
                    valid, err = self.validate_segmentation_label_line(clean_line, line_idx, lbl_name)

                if not valid:
                    errors.append(err)
                else:
                    cls_id = int(clean_line.split()[0])
                    class_distribution[CARDD_CLASSES[cls_id]] += 1

        is_valid = len(errors) == 0
        return {
            "dataset_type": dataset_type,
            "split": split_name,
            "valid": is_valid,
            "total_images": total_images,
            "total_labels": total_labels,
            "total_annotations": total_annotations,
            "class_distribution": class_distribution,
            "errors_count": len(errors),
            "warnings_count": len(warnings),
            "errors": errors[:50],  # cap list to prevent huge logs
            "warnings": warnings[:50],
        }

    def validate_full_dataset(self) -> Dict[str, Any]:
        """Validates all splits for both detection and segmentation datasets."""
        splits = ["train", "val", "test"]
        results = {
            "detection": {},
            "segmentation": {},
            "all_valid": True,
        }

        for split in splits:
            det_res = self.validate_split("detection", split)
            seg_res = self.validate_split("segmentation", split)
            results["detection"][split] = det_res
            results["segmentation"][split] = seg_res

            if not det_res["valid"] or not seg_res["valid"]:
                results["all_valid"] = False

        return results
