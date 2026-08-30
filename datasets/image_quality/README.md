# Image Quality Assessment (IQA) Dataset Architecture & Guidelines

## Overview
This directory structure defines the dataset organization for future machine learning and deep learning Image Quality Assessment (IQA) models for the **AI Car Garage – Camera Guided Vehicle Inspection** system.

In Phase 4, quality checks are performed using rule-based metrics with **OpenCV + NumPy**. This dataset specification lays the groundwork for collecting, annotating, and benchmarking future AI/deep-learning-based IQA models (e.g., BRISQUE, NIMA, PaQ-2-PiQ, or custom MobileNet/ResNet classification & regression heads).

---

## Directory Organization

```
datasets/image_quality/
├── README.md                      # Dataset specification & annotation guide
├── good/                          # Sharp, properly exposed, well-framed vehicle images
├── blurry/                        # Motion blur, out-of-focus, lens jitter
├── dark/                          # Heavy underexposure, poor garage/ambient lighting
├── overexposed/                   # Sun flare, harsh flash, specular highlights
├── low_resolution/                # Sub-HD or heavily compressed images (< 640x480)
├── poor_framing/                  # Truncated vehicle parts, excessive background offset
└── occluded/                      # Objects/people blocking the vehicle inspection area
```

---

## Category Specifications & Capture Criteria

### 1. `good/`
- **Criteria**: Sharp focus (Laplacian variance > 100), mean brightness 50–210, well-balanced dynamic range, high resolution (≥ 1280x720 ideal), vehicle body panel fully centered in the inspection bounding guide.
- **Purpose**: Positive training examples for acceptable inspection quality.

### 2. `blurry/`
- **Criteria**: Intentional/unintentional camera motion during exposure, defocus blur, shaking hands.
- **Labels**: `blur_type`: [motion, defocus], `severity`: [mild, severe].

### 3. `dark/`
- **Criteria**: Nighttime captures, unlit parking garages, covered inspection bays with mean brightness < 50 or dark pixel ratio > 35%.
- **Labels**: `ambient_lux`: measured or estimated lux level.

### 4. `overexposed/`
- **Criteria**: Direct sunlight reflections on glossy paint, strong headlights or camera flash creating washed-out white zones (> 25% blown pixels).
- **Labels**: `glare_type`: [sun_reflection, artificial_flash].

### 5. `low_resolution/`
- **Criteria**: Images captured with low sensor resolution, severe digital zoom, or heavy JPEG compression artifacts.

### 6. `poor_framing/`
- **Criteria**: Vehicle is off-center, too far away (under-scaled), too close (over-scaled), or cut off by the frame borders.

### 7. `occluded/`
- **Criteria**: Obstacles (inspector's hand, tools, pedestrians, garage columns) obstructing the target inspection component.

---

## Future ML Model Training Pipeline
When transitioning beyond heuristic OpenCV filters to dedicated Deep Learning IQA:
1. **Model Architecture**: Lightweight CNN backbone (e.g., MobileNetV3 / EfficientNet-Lite) for real-time inference on mobile & web clients.
2. **Multi-Task Learning**: Predict both continuous MOS (Mean Opinion Score: 0–100) and multi-label defect classification (`[is_blurry, is_dark, is_overexposed, is_misaligned]`).
3. **Data Augmentation**: Realistic sensor noise, lens distortions, variable color temperature, and synthetic blur kernels.
