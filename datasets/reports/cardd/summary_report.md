# CarDD Dataset Audit & Preparation Report (Phase 6A)

**Generated:** 2026-08-30T12:06:07.404905  
**Dataset Format:** YOLO Detection & YOLO Segmentation

---

## 1. Class Distribution

| Class ID | Class Name | Description | BBox Count | % of Total |
| :---: | :--- | :--- | :---: | :---: |
| **0** | `dent` | Surface indentation or depression on metal/composite body panels | 3 | 15.0% |
| **1** | `scratch` | Linear paint abrasion or clear-coat scuff mark | 3 | 15.0% |
| **2** | `crack` | Structural fissure or split in bumper, grille, or body part | 3 | 15.0% |
| **3** | `glass_shatter` | Fractured, spiderwebbed, or shattered windscreen/window glass | 3 | 15.0% |
| **4** | `tire_flat` | Punctured, deflated, or collapsed wheel tire | 4 | 20.0% |
| **5** | `lamp_broken` | Cracked, smashed, or missing headlamp/taillight lens or assembly | 4 | 20.0% |

---

## 2. Split Partitioning

### Detection Dataset
- **Total Images:** 20
- **Total Annotations:** 20
- **Average Bounding Box Area:** 0.0536 (fraction of frame)

| Split | Images | Labels | Annotations |
| :--- | :---: | :---: | :---: |
| `train` | 12 | 12 | 12 |
| `val` | 4 | 4 | 4 |
| `test` | 4 | 4 | 4 |

### Segmentation Dataset
- **Total Images:** 20
- **Total Masks:** 20
- **Average Vertices per Polygon:** 6.0

| Split | Images | Labels | Masks |
| :--- | :---: | :---: | :---: |
| `train` | 12 | 12 | 12 |
| `val` | 4 | 4 | 4 |
| `test` | 4 | 4 | 4 |

---

## 3. Training Readiness

- Bounding box annotations are normalized to `[0.0, 1.0]` coordinates for Ultralytics YOLO.
- Polygon segmentation vertices are formatted as space-separated continuous coordinate tuples.
- YAML training manifests (`cardd_detection.yaml` & `cardd_segmentation.yaml`) configured for Phase 6B model training.
