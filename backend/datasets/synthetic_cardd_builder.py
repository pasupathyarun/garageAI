"""
Synthetic CarDD Dataset Builder - AI Car Garage Phase 6A.

Generates representative sample CarDD COCO annotations and synthetic vehicle images
covering all 6 damage categories to bootstrap, test, and validate the pipeline end-to-end.
"""

import os
import json
import cv2
import numpy as np
import logging
from typing import Dict, List, Any
from backend.datasets.cardd_config import (
    RAW_DIR,
    CARDD_CLASSES,
    CLASS_TO_ID,
    CATEGORY_METADATA,
    ensure_cardd_directories,
)
from backend.datasets.coco_converter import CarDDCOCOConverter
from backend.datasets.dataset_validator import CarDDDatasetValidator
from backend.datasets.dataset_analyzer import CarDDDatasetAnalyzer

logger = logging.getLogger(__name__)


def generate_sample_cardd_dataset(
    target_raw_dir: str = RAW_DIR,
    num_train: int = 12,
    num_val: int = 4,
    num_test: int = 4,
) -> Dict[str, Any]:
    """
    Generates sample COCO datasets with realistic vehicle damage patterns
    and converts them to YOLO detection and segmentation splits.
    """
    ensure_cardd_directories()
    raw_images_dir = os.path.join(target_raw_dir, "images")
    raw_annotations_dir = os.path.join(target_raw_dir, "annotations")
    os.makedirs(raw_images_dir, exist_ok=True)
    os.makedirs(raw_annotations_dir, exist_ok=True)

    categories = [
        {"id": i + 1, "name": name, "supercategory": "damage"}
        for i, name in enumerate(CARDD_CLASSES)
    ]

    splits_config = {
        "train": num_train,
        "val": num_val,
        "test": num_test,
    }

    img_width, img_height = 800, 600
    ann_id_counter = 1
    total_generated = {}

    for split_name, count in splits_config.items():
        images = []
        annotations = []

        for i in range(count):
            img_id = (
                (1000 if split_name == "train" else (2000 if split_name == "val" else 3000)) + i
            )
            file_name = f"cardd_{split_name}_{i:04d}.jpg"
            img_path = os.path.join(raw_images_dir, file_name)

            # Generate synthetic car panel base image
            img = np.zeros((img_height, img_width, 3), dtype=np.uint8)
            # Metallic gradient background
            for y in range(img_height):
                shade = int(50 + (y / img_height) * 90)
                img[y, :] = (shade, shade + 10, shade + 20)

            # Assign 1 to 3 damage annotations per image
            cls_idx = (i + (0 if split_name == "train" else (2 if split_name == "val" else 4))) % len(CARDD_CLASSES)
            cat_id = cls_idx + 1
            cat_name = CARDD_CLASSES[cls_idx]
            color_bgr = CATEGORY_METADATA[cat_name]["color_bgr"]

            # Coordinates for damage region
            x1 = int(150 + (i * 37) % 350)
            y1 = int(120 + (i * 43) % 250)
            bw = int(120 + (i * 19) % 180)
            bh = int(90 + (i * 23) % 150)
            x2 = min(img_width - 10, x1 + bw)
            y2 = min(img_height - 10, y1 + bh)
            w = x2 - x1
            h = y2 - y1

            # Draw damage visual onto synthetic image
            cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, 2)
            cv2.putText(
                img,
                cat_name.upper(),
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color_bgr,
                1,
                cv2.LINE_AA,
            )

            # Create polygon segmentation coordinates
            cx = x1 + w / 2.0
            cy = y1 + h / 2.0
            poly = [
                x1, y1 + h * 0.3,
                x1 + w * 0.4, y1,
                x2, y1 + h * 0.2,
                x2, y2 - h * 0.1,
                x1 + w * 0.6, y2,
                x1, y2 - h * 0.3,
            ]

            cv2.imwrite(img_path, img)

            images.append({
                "id": img_id,
                "file_name": file_name,
                "width": img_width,
                "height": img_height,
            })

            annotations.append({
                "id": ann_id_counter,
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": [x1, y1, w, h],
                "area": float(w * h),
                "segmentation": [poly],
                "iscrowd": 0,
            })
            ann_id_counter += 1

        coco_payload = {
            "info": {"description": f"Synthetic CarDD {split_name} Split", "version": "1.0"},
            "categories": categories,
            "images": images,
            "annotations": annotations,
        }

        json_out_path = os.path.join(raw_annotations_dir, f"instances_{split_name}.json")
        with open(json_out_path, "w", encoding="utf-8") as jf:
            json.dump(coco_payload, jf, indent=2)

        total_generated[split_name] = len(images)

    logger.info(f"Generated synthetic CarDD raw files in {target_raw_dir}")

    # Run Conversion Pipeline
    converter = CarDDCOCOConverter()
    for split in ["train", "val", "test"]:
        json_p = os.path.join(raw_annotations_dir, f"instances_{split}.json")
        converter.convert_split(json_p, raw_images_dir, split_name=split, copy_images=True)

    # Run Validator
    validator = CarDDDatasetValidator()
    val_report = validator.validate_full_dataset()

    # Run Analyzer
    analyzer = CarDDDatasetAnalyzer()
    analysis_report = analyzer.generate_report()

    return {
        "status": "success",
        "raw_generated": total_generated,
        "validation": val_report,
        "analysis": analysis_report,
    }
