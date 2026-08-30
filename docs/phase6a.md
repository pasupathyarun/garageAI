# Phase 6A: Car Damage Dataset Preparation (CarDD) Documentation

## 1. Overview

Phase 6A establishes a clean, reproducible, and robust dataset preparation pipeline for car damage detection and segmentation using the **CarDD (Car Damage Detection Dataset)**.

```mermaid
flowchart TD
    A[Raw CarDD COCO Annotations] --> B[CarDDCOCOConverter]
    B -->|BBox Normalization| C[datasets/detection/cardd/images & labels]
    B -->|Polygon Normalization| D[datasets/segmentation/cardd/images & labels]
    C --> E[CarDDDatasetValidator]
    D --> E
    E --> F[CarDDDatasetAnalyzer]
    F --> G[datasets/reports/cardd/summary_report.md & .json]
    F --> H[YOLO Manifests: cardd_detection.yaml & cardd_segmentation.yaml]
```

---

## 2. Damage Categories

CarDD defines 6 primary car damage classes mapped to continuous 0-indexed integers:

| ID | Class Name | Description | Visualization Color |
| :---: | :--- | :--- | :---: |
| **0** | `dent` | Surface depressions on body panels (doors, bonnet, bumpers) | `#EF4444` (Red) |
| **1** | `scratch` | Paint scratches, abrasions, and clear-coat scuffs | `#F59E0B` (Amber) |
| **2** | `crack` | Fractures and structural splits in body panels or bumpers | `#10B981` (Green) |
| **3** | `glass_shatter` | Cracks, chips, or shattered windshield/windows | `#00F2FE` (Cyan) |
| **4** | `tire_flat` | Deflated, punctured, or flat tires | `#8B5CF6` (Purple) |
| **5** | `lamp_broken` | Damaged/cracked headlights, taillights, or indicators | `#EC4899` (Pink) |

---

## 3. Directory Layout

```
datasets/
│
├── raw/
│   └── cardd/
│       ├── images/
│       └── annotations/
│           ├── instances_train.json
│           ├── instances_val.json
│           └── instances_test.json
│
├── processed/
│   └── cardd/
│
├── detection/
│   └── cardd/
│       ├── cardd_detection.yaml
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       └── labels/
│           ├── train/
│           ├── val/
│           └── test/
│
├── segmentation/
│   └── cardd/
│       ├── cardd_segmentation.yaml
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       └── labels/
│           ├── train/
│           ├── val/
│           └── test/
│
├── metadata/
│   └── cardd/
│
└── reports/
    └── cardd/
        ├── summary_report.md
        └── summary_report.json
```

---

## 4. Label Formats

### 4.1. Detection Label Format (YOLO Bounding Box)
Each row in `labels/<split>/<image_name>.txt`:
```
<class_id> <x_center> <y_center> <width> <height>
```
*Coordinates are normalized to range `[0.0, 1.0]` relative to image width and height.*

Example:
```
0 0.452000 0.320000 0.185000 0.120000
1 0.620000 0.540000 0.220000 0.085000
```

### 4.2. Segmentation Label Format (YOLO Polygon Coordinates)
Each row in `labels/<split>/<image_name>.txt`:
```
<class_id> <x1> <y1> <x2> <y2> <x3> <y3> ...
```
*Continuous polygon coordinate vertices normalized to range `[0.0, 1.0]`.*

Example:
```
0 0.350000 0.260000 0.420000 0.200000 0.530000 0.240000 0.530000 0.370000 0.430000 0.390000 0.350000 0.350000
```

---

## 5. Dataset Validation Rules

The `CarDDDatasetValidator` executes automated sanity checks:
1. **Pairing Integrity**: Verifies corresponding `.txt` label file exists for every image and vice-versa.
2. **Bounds Checking**: Validates all coordinate points reside within `[0.0, 1.0]`.
3. **Class ID Range**: Confirms class index is strictly within `[0..5]`.
4. **Box Non-degeneracy**: Enforces strictly positive bounding box dimensions (`width > 0`, `height > 0`).
5. **Polygon Topology**: Confirms polygon segmentation annotations have at least 3 valid coordinate pairs (6 values).

---

## 6. Training Manifests for Phase 6B

### `cardd_detection.yaml`
```yaml
path: ../datasets/detection/cardd
train: images/train
val: images/val
test: images/test

nc: 6
names:
  0: dent
  1: scratch
  2: crack
  3: glass_shatter
  4: tire_flat
  5: lamp_broken
```

### `cardd_segmentation.yaml`
```yaml
path: ../datasets/segmentation/cardd
train: images/train
val: images/val
test: images/test

nc: 6
names:
  0: dent
  1: scratch
  2: crack
  3: glass_shatter
  4: tire_flat
  5: lamp_broken
```
