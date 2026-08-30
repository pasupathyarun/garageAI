# Datasets Directory - AI Car Garage

This directory manages dataset preparation, training splits, and validation reports for training custom AI models.

---

## 1. Car Damage Detection & Segmentation (CarDD) — Phase 6A

Contains prepared and normalized datasets for custom YOLOv8/v11 damage detection and instance segmentation models.

### Classes:
1. `0: dent` — Surface indentations on metal/composite panels
2. `1: scratch` — Paint abrasions and scuff marks
3. `2: crack` — Fractures in plastic or composite components
4. `3: glass_shatter` — Shattered or chipped windows and windshields
5. `4: tire_flat` — Punctured or deflated tires
6. `5: lamp_broken` — Cracked or broken lamp lenses

### Layout:
- `raw/cardd/`: COCO annotation JSONs (`instances_train.json`, `instances_val.json`, `instances_test.json`) and source images.
- `detection/cardd/`: YOLO normalized bounding boxes (`images/` and `labels/` partitioned into `train`, `val`, and `test`).
- `segmentation/cardd/`: YOLO polygon mask coordinates (`images/` and `labels/` partitioned into `train`, `val`, and `test`).
- `reports/cardd/`: Dataset audit reports (`summary_report.md`, `summary_report.json`).

---

## 2. Camera Guidance & Image Quality Datasets

- `image_quality/`: Reference quality calibration samples (blur, dark, overexposed, low resolution).
