# Phase 6B: Car Damage Detection Model Training Documentation

## 1. Overview

Phase 6B focuses on fine-tuning an Ultralytics YOLO model on the **CarDD (Car Damage Detection)** dataset to accurately detect and classify 6 primary vehicle damage classes in real time.

```mermaid
flowchart LR
    A[Raw Frame / Capture] --> B[DamageDetector (YOLO11n-Damage)]
    B --> C{Damage Detected?}
    C -->|Yes| D[Parse BBox, Classes, Area %, Severity]
    C -->|No| E[Clean / Undamaged State]
    D --> F[Visual Badges & Severity Weights]
```

---

## 2. Damage Categories & Target Classes

| ID | Class Name | Description | BGR Color | HEX Color | Severity Weight |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **0** | `dent` | Depressions / indentations on vehicle panels | `(68, 68, 239)` | `#EF4444` | 1.5 |
| **1** | `scratch` | Surface abrasions and clear-coat paint scratches | `(11, 158, 245)` | `#F59E0B` | 1.0 |
| **2** | `crack` | Structural fissures in bumpers, grilles, lights | `(129, 185, 16)` | `#10B981` | 2.0 |
| **3** | `glass_shatter` | Cracks or shattered glass on windshield/windows | `(254, 242, 0)` | `#00F2FE` | 2.8 |
| **4** | `tire_flat` | Punctured or deflated tire | `(246, 92, 139)` | `#8B5CF6` | 3.0 |
| **5** | `lamp_broken` | Damaged headlight or taillight assembly | `(153, 72, 236)` | `#EC4899` | 2.2 |

---

## 3. Storage-Optimized Training Configuration (10 Epochs)

Given hardware storage constraints (256GB laptop, ~5GB free disk space), training parameters were configured to minimize disk footprint:

| Parameter | Value | Rationale |
| :--- | :---: | :--- |
| **Epochs** | `10` | Fast convergence with pre-trained YOLO11n weights |
| **Backbone** | `yolo11n.pt` | Ultra-compact (5.6 MB), fast MPS inference |
| **Batch Size** | `8` | Fits in Apple Silicon unified memory without swap bloat |
| **Image Size** | `640` | Optimal balance of small-damage sensitivity & memory |
| **Cache** | `False` | Prevents writing uncompressed image caches to disk |
| **Save Period** | `-1` | Only preserves `best.pt` and `last.pt` (< 35MB total) |
| **Device** | `MPS` | Hardware accelerated Metal Performance Shaders |

---

## 4. Output Artifacts

- **Model Weights:** `runs/detect/cardd_damage_10ep/weights/best.pt`
- **Training Report:** `datasets/reports/cardd/training_10ep_summary.json`
- **Detector Module:** `backend/detection/damage_detector.py`
- **Configuration:** `backend/detection/damage_config.py`
