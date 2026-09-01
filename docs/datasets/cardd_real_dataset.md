# Real CarDD Dataset Specification & Integration (Phase 6A.2)

**Document Version:** 1.0.0  
**Generated:** 2026-08-30  
**Pipeline:** AI Car Garage Inspection System — Phase 6A.2  
**Dataset Reference:** CarDD (Car Damage Dataset) — Official COCO & SOD Release  

---

## 1. Dataset Source & Overview

- **Dataset Name:** CarDD (Car Damage Dataset)
- **Primary Source:** Official CarDD Release (`datasets/CarDD_release/`)
- **Annotation Subsets:**
  - `CarDD_COCO`: Standard COCO format with instance bounding boxes and dense segmentation polygons.
  - `CarDD_SOD`: Salient Object Detection subset with binary damage masks (`Mask`) and boundary edge maps (`Edge`).
- **Total Images:** 4,000 (all readable, zero corrupt)
- **Total Damage Annotations:** 8,740
- **Total Damage Instances:** 8,740 (every annotation has 1 bounding box and 1 closed polygon mask)
- **Image Format:** JPEG (`.jpg`)
- **Image Resolutions:** Variable real-world vehicle images (e.g. 1000×750, 1000×667, 1000×685; min width: 400px, max width: 3840px).

---

## 2. Directory Structure

```
datasets/
├── CarDD_release/                      # Original untouched release
│   ├── CarDD_COCO/
│   │   ├── annotations/
│   │   │   ├── instances_train2017.json # 2,816 images, 6,211 annotations
│   │   │   ├── instances_val2017.json   # 810 images, 1,744 annotations
│   │   │   └── instances_test2017.json  # 374 images, 785 annotations
│   │   ├── train2017/                  # 2,816 JPEG images
│   │   ├── val2017/                    # 810 JPEG images
│   │   └── test2017/                   # 374 JPEG images
│   └── CarDD_SOD/                      # Salient object detection benchmark subset
│       ├── CarDD-TR/ (Image, Mask, Edge)
│       ├── CarDD-VAL/ (Image, Mask, Edge)
│       └── CarDD-TE/ (Image, Mask, Edge)
│
├── detection/cardd/                    # Production YOLO Detection Dataset
│   ├── cardd_detection.yaml
│   ├── images/ (train: 2816, val: 810, test: 374)
│   └── labels/ (train: 2816, val: 810, test: 374)
│
├── segmentation/cardd/                 # Production YOLO Segmentation Dataset
│   ├── cardd_segmentation.yaml
│   ├── images/ (train: 2816, val: 810, test: 374)
│   └── labels/ (train: 2816, val: 810, test: 374)
│
├── fixtures/synthetic_damage/          # Synthetic fixture data (Phase 6A bootstrap)
├── metadata/
│   ├── cardd/classes.yaml
│   ├── cardd_detection.yaml
│   └── cardd_segmentation.yaml
└── reports/cardd/
    ├── real_class_distribution.csv
    ├── real_dataset_summary.json
    ├── summary_report.md
    ├── summary_report.json
    └── real_visualizations/            # 10 scenario verification samples
```

---

## 3. Class Definitions & Mapping

The dataset contains **6 standard car damage categories**. Continuous 0-indexed integer IDs are mapped for YOLO model training:

| Class ID | Class Name | COCO Category | Description |
| :---: | :--- | :--- | :--- |
| **0** | `dent` | `1: dent` | Surface indentation or depression on vehicle body panel |
| **1** | `scratch` | `2: scratch` | Linear paint abrasion or clear-coat scuff mark |
| **2** | `crack` | `3: crack` | Structural fissure or fracture in bumper, grille, or light housing |
| **3** | `glass_shatter` | `4: glass shatter` | Fractured, spiderwebbed, or shattered windscreen/window glass |
| **4** | `tire_flat` | `6: tire flat` | Punctured, deflated, or collapsed wheel tire |
| **5** | `lamp_broken` | `5: lamp broken` | Cracked, smashed, or missing headlamp/taillight assembly |

---

## 4. Class Distribution

*Generated from official CarDD COCO annotations (`real_class_distribution.csv`):*

| Class ID | Class Name | Images | Instances | Percentage |
| :---: | :--- | :---: | :---: | :---: |
| 0 | `dent` | 1,751 | 2,543 | 29.10% |
| 1 | `scratch` | 2,121 | 3,595 | 41.13% |
| 2 | `crack` | 604 | 898 | 10.27% |
| 3 | `glass_shatter` | 674 | 681 | 7.79% |
| 4 | `tire_flat` | 309 | 319 | 3.65% |
| 5 | `lamp_broken` | 693 | 704 | 8.05% |
| **TOTAL** | — | — | **8,740** | **100.00%** |

---

## 5. Train / Validation / Test Split

| Split | Images | Annotations | % of Total Images | Dent | Scratch | Crack | Glass Shatter | Tire Flat | Lamp Broken |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 2,816 | 6,211 | 70.4% | 1,796 | 2,559 | 639 | 486 | 231 | 500 |
| `val` | 810 | 1,744 | 20.25% | 511 | 711 | 187 | 134 | 61 | 140 |
| `test` | 374 | 785 | 9.35% | 236 | 325 | 72 | 61 | 27 | 64 |
| **TOTAL** | **4,000** | **8,740** | **100.0%** | **2,543** | **3,595** | **898** | **681** | **319** | **704** |

- **Data Leakage:** Verified via SHA-256 image hashes. Zero (0) duplicate image hash overlap across train, val, and test splits.
- **Coverage:** All 6 classes are well represented across every split.

---

## 6. Small Damage Analysis

Bounding box area relative to image frame area ($\text{Area} = \frac{w \times h}{W \times H} \times 100\%$):

| Category | Threshold | Total Count | % of All Instances |
| :--- | :--- | :---: | :---: |
| Very Small | $< 0.1\%$ | 85 | 0.97% |
| Small | $0.1\% - 0.5\%$ | 462 | 5.29% |
| Moderately Small | $0.5\% - 1.0\%$ | 531 | 6.08% |
| Medium | $1.0\% - 5.0\%$ | 2,337 | 26.74% |
| Large | $5.0\% - 20.0\%$ | 2,916 | 33.36% |
| Very Large | $> 20.0\%$ | 2,409 | 27.56% |

### Breakdown by Critical Classes:
- **Scratch (3,595 instances):**
  - Average Area: 11.36% | Median Area: 5.64%
  - $<0.1\%$: 3 | $0.1-0.5\%$: 148 | $0.5-1\%$: 272 | $1-5\%$: 1,256 | $5-20\%$: 1,287 | $>20\%$: 629
- **Crack (898 instances):**
  - Average Area: 3.46% | Median Area: 1.01%
  - $<0.1\%$: 61 | $0.1-0.5\%$: 238 | $0.5-1\%$: 149 | $1-5\%$: 301 | $5-20\%$: 122 | $>20\%$: 27
  - **Note:** Over 50% of cracks occupy less than 1.0% of the image frame.
- **Dent (2,543 instances):**
  - Average Area: 13.53% | Median Area: 8.17%
  - $<0.1\%$: 21 | $0.1-0.5\%$: 75 | $0.5-1\%$: 102 | $1-5\%$: 671 | $5-20\%$: 1,107 | $>20\%$: 567

**Inference Resolution Recommendation:**
Due to small hairline cracks and narrow scratches occupying $< 0.5\%$ of high-resolution images, Phase 6B training should leverage **1024×1024 or 1280×1280 resolution** or SAHI (Slicing Aided Hyper Inference) for small-object sensitivity.

---

## 7. Segmentation Complexity

- **Total Polygon Masks:** 8,740 (1 mask per annotation)
- **Minimum Vertices:** 3
- **Maximum Vertices:** 498
- **Average Vertices per Polygon:** 48.49
- **Median Vertices:** 41
- **Fidelity:** Full organic shape tracing of vehicle damage outlines, preserving concave cracks, jagged glass fractures, and panel contours.

---

## 8. Converted YOLO Manifests

### Detection: `datasets/metadata/cardd_detection.yaml`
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

### Segmentation: `datasets/metadata/cardd_segmentation.yaml`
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
