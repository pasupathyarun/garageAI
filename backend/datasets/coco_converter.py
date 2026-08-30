"""
COCO to YOLO Converter - AI Car Garage Phase 6A.

Converts COCO format damage annotations (bounding boxes & segmentation masks)
into normalized YOLO detection and segmentation dataset formats.
"""

import os
import json
import shutil
import logging
from typing import Dict, List, Optional, Tuple, Any
from backend.datasets.cardd_config import (
    CARDD_CLASSES,
    CLASS_TO_ID,
    ID_TO_CLASS,
    DETECTION_DIR,
    SEGMENTATION_DIR,
    METADATA_DIR,
    DEFAULT_SPLIT_RATIOS,
    ensure_cardd_directories,
)

logger = logging.getLogger(__name__)


def clamp(val: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Clamps a floating point value to [min_val, max_val]."""
    return max(min_val, min(max_val, val))


def coco_bbox_to_yolo(
    coco_bbox: List[float], img_width: int, img_height: int
) -> Tuple[float, float, float, float]:
    """
    Converts COCO bbox [x_min, y_min, width, height] (in absolute pixels)
    to YOLO format (x_center, y_center, width, height) normalized to [0, 1].
    """
    x_min, y_min, w, h = coco_bbox
    x_center = (x_min + w / 2.0) / img_width
    y_center = (y_min + h / 2.0) / img_height
    norm_w = w / img_width
    norm_h = h / img_height

    return (
        round(clamp(x_center), 6),
        round(clamp(y_center), 6),
        round(clamp(norm_w), 6),
        round(clamp(norm_h), 6),
    )


def coco_polygon_to_yolo(
    polygon: List[float], img_width: int, img_height: int
) -> List[float]:
    """
    Normalizes COCO polygon vertices [x1, y1, x2, y2, ...] to [0, 1] relative to image dimensions.
    """
    normalized = []
    for i in range(0, len(polygon), 2):
        if i + 1 < len(polygon):
            nx = round(clamp(polygon[i] / img_width), 6)
            ny = round(clamp(polygon[i + 1] / img_height), 6)
            normalized.extend([nx, ny])
    return normalized


class CarDDCOCOConverter:
    """
    Processes COCO annotations for CarDD dataset into YOLO Detection and Segmentation formats.
    """

    def __init__(self, output_root: Optional[str] = None):
        ensure_cardd_directories()
        self.detection_dir = output_root or DETECTION_DIR
        self.segmentation_dir = output_root or SEGMENTATION_DIR

    def map_category_id(
        self, coco_cat_id: int, coco_categories: Dict[int, str]
    ) -> Optional[int]:
        """
        Maps a COCO category ID/name to standard CarDD class ID (0..5).
        """
        cat_name = coco_categories.get(coco_cat_id, "").strip().lower().replace("-", "_").replace(" ", "_")
        if cat_name in CLASS_TO_ID:
            return CLASS_TO_ID[cat_name]
        
        # Check partial match
        for standard_class, idx in CLASS_TO_ID.items():
            if standard_class in cat_name or cat_name in standard_class:
                return idx
        return None

    def convert_split(
        self,
        coco_json_path: str,
        images_source_dir: str,
        split_name: str = "train",
        copy_images: bool = True,
    ) -> Dict[str, Any]:
        """
        Converts a single split (train/val/test) COCO JSON file and associates images.
        """
        if not os.path.exists(coco_json_path):
            raise FileNotFoundError(f"COCO JSON file not found: {coco_json_path}")

        with open(coco_json_path, "r", encoding="utf-8") as f:
            coco_data = json.load(f)

        # 1. Build category map
        coco_categories: Dict[int, str] = {}
        for cat in coco_data.get("categories", []):
            coco_categories[cat["id"]] = cat["name"]

        # 2. Build image lookup by ID
        images_lookup: Dict[int, Dict[str, Any]] = {}
        for img in coco_data.get("images", []):
            images_lookup[img["id"]] = img

        # 3. Group annotations by image ID
        annotations_by_image: Dict[int, List[Dict[str, Any]]] = {
            img_id: [] for img_id in images_lookup
        }
        for ann in coco_data.get("annotations", []):
            img_id = ann["image_id"]
            if img_id in annotations_by_image:
                annotations_by_image[img_id].append(ann)

        # 4. Process each image
        det_img_dir = os.path.join(self.detection_dir, "images", split_name)
        det_lbl_dir = os.path.join(self.detection_dir, "labels", split_name)
        seg_img_dir = os.path.join(self.segmentation_dir, "images", split_name)
        seg_lbl_dir = os.path.join(self.segmentation_dir, "labels", split_name)

        os.makedirs(det_img_dir, exist_ok=True)
        os.makedirs(det_lbl_dir, exist_ok=True)
        os.makedirs(seg_img_dir, exist_ok=True)
        os.makedirs(seg_lbl_dir, exist_ok=True)

        stats = {
            "split": split_name,
            "total_images": len(images_lookup),
            "total_annotations": len(coco_data.get("annotations", [])),
            "converted_images": 0,
            "detection_labels_written": 0,
            "segmentation_labels_written": 0,
            "class_counts": {cls_name: 0 for cls_name in CARDD_CLASSES},
        }

        for img_id, img_info in images_lookup.items():
            file_name = img_info["file_name"]
            img_w = int(img_info["width"])
            img_h = int(img_info["height"])
            base_name, _ = os.path.splitext(file_name)
            txt_name = f"{base_name}.txt"

            # Copy image file to detection and segmentation folders
            src_img_path = os.path.join(images_source_dir, file_name)
            if copy_images and os.path.exists(src_img_path):
                shutil.copy2(src_img_path, os.path.join(det_img_dir, file_name))
                shutil.copy2(src_img_path, os.path.join(seg_img_dir, file_name))

            det_lines = []
            seg_lines = []

            for ann in annotations_by_image[img_id]:
                raw_cat_id = ann["category_id"]
                target_cls_id = self.map_category_id(raw_cat_id, coco_categories)
                if target_cls_id is None:
                    continue

                class_name = ID_TO_CLASS[target_cls_id]
                stats["class_counts"][class_name] += 1

                # 1. Detection Bounding Box
                if "bbox" in ann and len(ann["bbox"]) == 4:
                    cx, cy, w, h = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
                    # Filter invalid zero-size bboxes
                    if w > 0 and h > 0:
                        det_lines.append(f"{target_cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                        stats["detection_labels_written"] += 1

                # 2. Segmentation Polygons
                if "segmentation" in ann:
                    seg = ann["segmentation"]
                    # COCO polygons are usually a list of polygon lists: [[x1, y1, x2, y2, ...]]
                    if isinstance(seg, list):
                        for poly in seg:
                            if isinstance(poly, list) and len(poly) >= 6:
                                norm_poly = coco_polygon_to_yolo(poly, img_w, img_h)
                                if len(norm_poly) >= 6:
                                    poly_str = " ".join(f"{p:.6f}" for p in norm_poly)
                                    seg_lines.append(f"{target_cls_id} {poly_str}")
                                    stats["segmentation_labels_written"] += 1

            # Write label txt files
            det_label_path = os.path.join(det_lbl_dir, txt_name)
            with open(det_label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(det_lines))

            seg_label_path = os.path.join(seg_lbl_dir, txt_name)
            with open(seg_label_path, "w", encoding="utf-8") as f:
                f.write("\n".join(seg_lines))

            stats["converted_images"] += 1

        logger.info(f"Converted {split_name} split: {stats['converted_images']} images, "
                    f"{stats['detection_labels_written']} bboxes, {stats['segmentation_labels_written']} masks")
        return stats
