# Phase 5: Inspection Session & Vehicle Identification Documentation

## 1. Overview & Architecture

Phase 5 introduces a persistent **Inspection Session** layer that unifies vehicle identification, region selection, camera guidance, and image quality assessment into a coherent inspection lifecycle.

```mermaid
flowchart TD
    Client[Client / Mobile / Web Browser] -->|1. POST /api/inspections| Router[FastAPI Router /api/inspections]
    Router --> SessionManager[InspectionSessionManager]
    SessionManager -->|Creates INS-... session| Storage[(data/inspections/<inspection_id>/)]
    
    Client -->|2. POST /api/inspections/{id}/region| Router
    Router --> SessionManager
    
    Client -->|3. POST /api/inspections/{id}/capture| Router
    Router --> YOLO[YOLODetector (yolo11n.pt)]
    Router --> IQA[ImageQualityAssessor]
    
    IQA -->|Accepted| Save[Save JPG & JSON to region folder]
    Save -->|Attach ImageRecord| SessionManager
    SessionManager -->|session.json updated| Storage
    
    IQA -->|Rejected| Retake[Return Issues & Retake Recommendation]
    
    Client -->|4. POST /api/inspections/{id}/complete| Router
    Router --> SessionManager
    SessionManager --> Summary[Generate Completion Report]
```

---

## 2. Identifier Schemes

### 2.1. Inspection ID (`INS-YYYYMMDD-XXXX`)
- Human-readable and chronologically grouped per date.
- Format: `INS-YYYYMMDD-XXXX` (e.g. `INS-20260830-0001`).
- Sequentially generated based on existing inspection directories in `data/inspections/`.

### 2.2. Vehicle ID (`VEH-XXXX`)
- Format: `VEH-XXXX` (e.g. `VEH-0001`).
- Identifies vehicle entity across inspection sessions.
- `number_plate` is initialized to `null` in preparation for Phase 6 (License Plate OCR).

---

## 3. Status Lifecycle

| Status | Description |
| :--- | :--- |
| `CREATED` | Session created, vehicle ID allocated. |
| `VEHICLE_DETECTED` | Vehicle recognized in camera frame. |
| `POSITIONING` | Camera active, user aligning with target region guide. |
| `READY` | Camera held still within tolerances (`capture_ready: true`). |
| `CAPTURING` | Frame captured and dispatched for evaluation. |
| `QUALITY_CHECK` | Frame undergoing blur, exposure, framing, and contrast checks. |
| `ACCEPTED` | Frame meets quality standards, saved to region directory and attached. |
| `RETAKE` | Quality check failed; user prompted to retake with specific instructions. |
| `COMPLETED` | Inspection session finalized; summary report compiled. |
| `CANCELLED` | Inspection aborted. |

---

## 4. Centralized Inspection Regions

Configured centrally in `backend/inspection/models.py`:

### Core MVP Regions (Required for full completion)
1. `front` (*Front* - Bumper, grille, headlights)
2. `bonnet` (*Bonnet* - Engine hood surface)
3. `left_front_door` (*Left Front Door* - Driver front door panel)
4. `right_front_door` (*Right Front Door* - Passenger front door panel)

### Extended Vehicle Regions (Scalable)
- `rear` (*Rear*)
- `windshield` (*Windshield*)
- `roof` (*Roof*)
- `left_rear_door` (*Left Rear Door*)
- `right_rear_door` (*Right Rear Door*)
- `left_wheel` (*Front Left Wheel*)
- `right_wheel` (*Front Right Wheel*)

---

## 5. Storage Hierarchy

```
data/
└── inspections/
    └── INS-20260830-0001/
        ├── session.json
        ├── front/
        │   ├── front_20260830_113000.jpg
        │   └── front_20260830_113000_metadata.json
        ├── bonnet/
        │   ├── bonnet_20260830_113115.jpg
        │   └── bonnet_20260830_113115_metadata.json
        ├── left_front_door/
        │   ├── left_front_door_20260830_113240.jpg
        │   └── left_front_door_20260830_113240_metadata.json
        └── right_front_door/
            ├── right_front_door_20260830_113350.jpg
            └── right_front_door_20260830_113350_metadata.json
```

---

## 6. REST API Endpoints

### 6.1. Create Inspection Session
`POST /api/inspections`
```json
// Request
{
  "vehicle_class": "car",
  "notes": "Standard check-in"
}

// Response (HTTP 201)
{
  "inspection_id": "INS-20260830-0001",
  "vehicle_id": "VEH-0001",
  "status": "CREATED",
  "created_at": "2026-08-30T11:20:00.000000",
  "vehicle_class": "car",
  "number_plate": null
}
```

### 6.2. Get Inspection Details
`GET /api/inspections/{inspection_id}`
```json
// Response (HTTP 200)
{
  "inspection_id": "INS-20260830-0001",
  "vehicle_id": "VEH-0001",
  "vehicle_class": "car",
  "number_plate": null,
  "status": "POSITIONING",
  "current_region": "front",
  "completed_regions": ["front"],
  "images": [ ... ],
  "missing_regions": ["bonnet", "left_front_door", "right_front_door"],
  "core_regions": ["front", "bonnet", "left_front_door", "right_front_door"],
  "is_fully_completed": false
}
```

### 6.3. Set Inspection Region
`POST /api/inspections/{inspection_id}/region`
```json
// Request
{
  "region": "bonnet"
}

// Response (HTTP 200)
{
  "inspection_id": "INS-20260830-0001",
  "current_region": "bonnet",
  "display_name": "Bonnet",
  "status": "POSITIONING",
  "completed_regions": ["front"]
}
```

### 6.4. Capture and Assess Frame
`POST /api/inspections/{inspection_id}/capture?region=bonnet` (multipart/form-data: `file`)
```json
// Response (HTTP 200)
{
  "quality": "GOOD",
  "accepted": true,
  "quality_score": 96,
  "metrics": {
    "blur_score": 245.2,
    "brightness": 122.4,
    "dark_pixel_ratio": 0.05,
    "bright_pixel_ratio": 0.02,
    "resolution": { "width": 1280, "height": 720 },
    "framing_score": 0.92,
    "contrast_score": 58.1
  },
  "issues": [],
  "recommendation": "Image quality acceptable for inspection.",
  "saved_image": {
    "image_id": "IMG-INS-20260830-0001-bonnet-20260830_113115",
    "filename": "bonnet_20260830_113115.jpg",
    "path": "/data/inspections/INS-20260830-0001/bonnet/bonnet_20260830_113115.jpg",
    "metadata_file": "bonnet_20260830_113115_metadata.json"
  },
  "inspection_status": "ACCEPTED",
  "completed_regions": ["front", "bonnet"]
}
```

### 6.5. Complete Inspection
`POST /api/inspections/{inspection_id}/complete`
```json
// Response (HTTP 200)
{
  "inspection_id": "INS-20260830-0001",
  "vehicle_id": "VEH-0001",
  "status": "COMPLETED",
  "completed_at": "2026-08-30T11:35:00.000000",
  "total_images": 4,
  "completed_regions": ["front", "bonnet", "left_front_door", "right_front_door"],
  "missing_regions": [],
  "is_fully_completed": true,
  "summary": { ... }
}
```
