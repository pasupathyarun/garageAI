# CarDD Dataset Audit & Preparation Report (Phase 6A)

**Generated:** 2026-08-30T19:37:51.177019  
**Dataset Format:** YOLO Detection & YOLO Segmentation

---

## 1. Class Distribution

| Class ID | Class Name | Description | BBox Count | % of Total |
| :---: | :--- | :--- | :---: | :---: |
| **0** | `dent` | Surface indentation or depression on metal/composite body panels | 2543 | 29.1% |
| **1** | `scratch` | Linear paint abrasion or clear-coat scuff mark | 3595 | 41.1% |
| **2** | `crack` | Structural fissure or split in bumper, grille, or body part | 898 | 10.3% |
| **3** | `glass_shatter` | Fractured, spiderwebbed, or shattered windscreen/window glass | 681 | 7.8% |
| **4** | `tire_flat` | Punctured, deflated, or collapsed wheel tire | 319 | 3.6% |
| **5** | `lamp_broken` | Cracked, smashed, or missing headlamp/taillight lens or assembly | 704 | 8.1% |

---

## 2. Split Partitioning

### Detection Dataset
- **Total Images:** 4000
- **Total Annotations:** 8740
- **Average Bounding Box Area:** 0.172 (fraction of frame)

| Split | Images | Labels | Annotations |
| :--- | :---: | :---: | :---: |
| `train` | 2816 | 2816 | 6211 |
| `val` | 810 | 810 | 1744 |
| `test` | 374 | 374 | 785 |

### Segmentation Dataset
- **Total Images:** 4000
- **Total Masks:** 8740
- **Average Vertices per Polygon:** 48.49

| Split | Images | Labels | Masks |
| :--- | :---: | :---: | :---: |
| `train` | 2816 | 2816 | 6211 |
| `val` | 810 | 810 | 1744 |
| `test` | 374 | 374 | 785 |

---

## 3. Training Readiness

- Bounding box annotations are normalized to `[0.0, 1.0]` coordinates for Ultralytics YOLO.
- Polygon segmentation vertices are formatted as space-separated continuous coordinate tuples.
- YAML training manifests (`cardd_detection.yaml` & `cardd_segmentation.yaml`) configured for Phase 6B model training.
