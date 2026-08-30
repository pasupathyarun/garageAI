"""
CarDD Dataset Analyzer & Report Generator - AI Car Garage Phase 6A.

Computes dataset statistics across detection and segmentation sets:
  - Class frequency distributions
  - Train/Val/Test split ratios
  - Average bounding box area & mask complexity
  - Generates Markdown and JSON summary reports.
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Any
from backend.datasets.cardd_config import (
    CARDD_CLASSES,
    CLASS_TO_ID,
    DETECTION_DIR,
    SEGMENTATION_DIR,
    REPORTS_DIR,
    CATEGORY_METADATA,
    ensure_cardd_directories,
)

logger = logging.getLogger(__name__)


class CarDDDatasetAnalyzer:
    """
    Analyzes CarDD dataset annotations and generates comprehensive audit reports.
    """

    def __init__(self, detection_dir: str = DETECTION_DIR, segmentation_dir: str = SEGMENTATION_DIR, reports_dir: str = REPORTS_DIR):
        self.detection_dir = detection_dir
        self.segmentation_dir = segmentation_dir
        self.reports_dir = reports_dir
        ensure_cardd_directories()

    def analyze_detection_dataset(self) -> Dict[str, Any]:
        """Analyzes the YOLO detection dataset."""
        splits = ["train", "val", "test"]
        summary = {
            "total_images": 0,
            "total_labels": 0,
            "total_annotations": 0,
            "splits": {},
            "class_distribution": {c: 0 for c in CARDD_CLASSES},
            "box_metrics": {
                "avg_width": 0.0,
                "avg_height": 0.0,
                "avg_area": 0.0,
            }
        }

        widths, heights, areas = [], [], []

        for split in splits:
            img_dir = os.path.join(self.detection_dir, "images", split)
            lbl_dir = os.path.join(self.detection_dir, "labels", split)

            img_count = len([f for f in os.listdir(img_dir) if not f.startswith(".")]) if os.path.exists(img_dir) else 0
            lbl_files = [f for f in os.listdir(lbl_dir) if f.endswith(".txt")] if os.path.exists(lbl_dir) else []

            split_ann_count = 0
            split_classes = {c: 0 for c in CARDD_CLASSES}

            for lbl_file in lbl_files:
                with open(os.path.join(lbl_dir, lbl_file), "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            cls_id = int(parts[0])
                            if 0 <= cls_id < len(CARDD_CLASSES):
                                cls_name = CARDD_CLASSES[cls_id]
                                split_classes[cls_name] += 1
                                summary["class_distribution"][cls_name] += 1
                                split_ann_count += 1
                                summary["total_annotations"] += 1

                                w = float(parts[3])
                                h = float(parts[4])
                                widths.append(w)
                                heights.append(h)
                                areas.append(w * h)

            summary["splits"][split] = {
                "images": img_count,
                "labels": len(lbl_files),
                "annotations": split_ann_count,
                "class_counts": split_classes,
            }
            summary["total_images"] += img_count
            summary["total_labels"] += len(lbl_files)

        if len(widths) > 0:
            summary["box_metrics"]["avg_width"] = round(sum(widths) / len(widths), 4)
            summary["box_metrics"]["avg_height"] = round(sum(heights) / len(heights), 4)
            summary["box_metrics"]["avg_area"] = round(sum(areas) / len(areas), 4)

        return summary

    def analyze_segmentation_dataset(self) -> Dict[str, Any]:
        """Analyzes the YOLO segmentation dataset."""
        splits = ["train", "val", "test"]
        summary = {
            "total_images": 0,
            "total_labels": 0,
            "total_annotations": 0,
            "splits": {},
            "class_distribution": {c: 0 for c in CARDD_CLASSES},
            "avg_vertices_per_polygon": 0.0,
        }

        vertex_counts = []

        for split in splits:
            img_dir = os.path.join(self.segmentation_dir, "images", split)
            lbl_dir = os.path.join(self.segmentation_dir, "labels", split)

            img_count = len([f for f in os.listdir(img_dir) if not f.startswith(".")]) if os.path.exists(img_dir) else 0
            lbl_files = [f for f in os.listdir(lbl_dir) if f.endswith(".txt")] if os.path.exists(lbl_dir) else []

            split_ann_count = 0
            split_classes = {c: 0 for c in CARDD_CLASSES}

            for lbl_file in lbl_files:
                with open(os.path.join(lbl_dir, lbl_file), "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 7:
                            cls_id = int(parts[0])
                            if 0 <= cls_id < len(CARDD_CLASSES):
                                cls_name = CARDD_CLASSES[cls_id]
                                split_classes[cls_name] += 1
                                summary["class_distribution"][cls_name] += 1
                                split_ann_count += 1
                                summary["total_annotations"] += 1

                                num_vertices = (len(parts) - 1) // 2
                                vertex_counts.append(num_vertices)

            summary["splits"][split] = {
                "images": img_count,
                "labels": len(lbl_files),
                "annotations": split_ann_count,
                "class_counts": split_classes,
            }
            summary["total_images"] += img_count
            summary["total_labels"] += len(lbl_files)

        if len(vertex_counts) > 0:
            summary["avg_vertices_per_polygon"] = round(sum(vertex_counts) / len(vertex_counts), 2)

        return summary

    def generate_report(self) -> Dict[str, Any]:
        """Generates comprehensive JSON and Markdown audit reports."""
        det_summary = self.analyze_detection_dataset()
        seg_summary = self.analyze_segmentation_dataset()

        report_data = {
            "dataset_name": "CarDD (Car Damage Dataset)",
            "generated_at": datetime.now().isoformat(),
            "classes": CARDD_CLASSES,
            "detection": det_summary,
            "segmentation": seg_summary,
        }

        # 1. Save JSON Report
        json_path = os.path.join(self.reports_dir, "summary_report.json")
        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(report_data, jf, indent=2)

        # 2. Save Markdown Report
        md_path = os.path.join(self.reports_dir, "summary_report.md")
        md_content = self._format_markdown_report(report_data)
        with open(md_path, "w", encoding="utf-8") as mf:
            mf.write(md_content)

        logger.info(f"Dataset summary report generated at {md_path}")
        return report_data

    def _format_markdown_report(self, report: Dict[str, Any]) -> str:
        """Formats report data as GitHub flavored markdown."""
        det = report["detection"]
        seg = report["segmentation"]
        total_det_ann = det["total_annotations"] or 1

        md = f"""# CarDD Dataset Audit & Preparation Report (Phase 6A)

**Generated:** {report["generated_at"]}  
**Dataset Format:** YOLO Detection & YOLO Segmentation

---

## 1. Class Distribution

| Class ID | Class Name | Description | BBox Count | % of Total |
| :---: | :--- | :--- | :---: | :---: |
"""
        for cls_name in CARDD_CLASSES:
            meta = CATEGORY_METADATA[cls_name]
            count = det["class_distribution"].get(cls_name, 0)
            pct = (count / total_det_ann) * 100 if total_det_ann > 0 else 0
            md += f"| **{meta['id']}** | `{cls_name}` | {meta['description']} | {count} | {pct:.1f}% |\n"

        md += f"""
---

## 2. Split Partitioning

### Detection Dataset
- **Total Images:** {det["total_images"]}
- **Total Annotations:** {det["total_annotations"]}
- **Average Bounding Box Area:** {det["box_metrics"]["avg_area"]} (fraction of frame)

| Split | Images | Labels | Annotations |
| :--- | :---: | :---: | :---: |
| `train` | {det["splits"].get("train", {}).get("images", 0)} | {det["splits"].get("train", {}).get("labels", 0)} | {det["splits"].get("train", {}).get("annotations", 0)} |
| `val` | {det["splits"].get("val", {}).get("images", 0)} | {det["splits"].get("val", {}).get("labels", 0)} | {det["splits"].get("val", {}).get("annotations", 0)} |
| `test` | {det["splits"].get("test", {}).get("images", 0)} | {det["splits"].get("test", {}).get("labels", 0)} | {det["splits"].get("test", {}).get("annotations", 0)} |

### Segmentation Dataset
- **Total Images:** {seg["total_images"]}
- **Total Masks:** {seg["total_annotations"]}
- **Average Vertices per Polygon:** {seg["avg_vertices_per_polygon"]}

| Split | Images | Labels | Masks |
| :--- | :---: | :---: | :---: |
| `train` | {seg["splits"].get("train", {}).get("images", 0)} | {seg["splits"].get("train", {}).get("labels", 0)} | {seg["splits"].get("train", {}).get("annotations", 0)} |
| `val` | {seg["splits"].get("val", {}).get("images", 0)} | {seg["splits"].get("val", {}).get("labels", 0)} | {seg["splits"].get("val", {}).get("annotations", 0)} |
| `test` | {seg["splits"].get("test", {}).get("images", 0)} | {seg["splits"].get("test", {}).get("labels", 0)} | {seg["splits"].get("test", {}).get("annotations", 0)} |

---

## 3. Training Readiness

- Bounding box annotations are normalized to `[0.0, 1.0]` coordinates for Ultralytics YOLO.
- Polygon segmentation vertices are formatted as space-separated continuous coordinate tuples.
- YAML training manifests (`cardd_detection.yaml` & `cardd_segmentation.yaml`) configured for Phase 6B model training.
"""
        return md
