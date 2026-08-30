# AI Car Garage — Camera Guided Vehicle Inspection

Automated computer-vision guided vehicle inspection system featuring real-time camera position assistance, rule-based image quality checking, and persistent inspection session management.

---

## System Architecture

```
car_garage/
├── backend/
│   ├── detection/           # YOLO vehicle detector (yolo11n.pt)
│   ├── guidance/            # Framing & positioning guidance engine
│   ├── quality/             # Multi-metric Image Quality Assessor (IQA)
│   ├── inspection/          # Phase 5: Session Manager & Vehicle Identification
│   └── main.py              # FastAPI server & static routing
├── data/
│   └── inspections/         # Persistent inspection sessions (<id>/session.json)
├── frontend/                # Interactive UI (HUD, guidance reticle, session tracker)
├── tests/                   # Automated unit test suites
└── docs/                    # Architectural documentation (Phase 5 doc)
```

---

## Features

- **Vehicle Detection (YOLO)**: Ultralytics YOLO (`yolo11n.pt`) detection for cars, trucks, buses, and motorcycles with confidence bounding boxes and centers.
- **Camera Guidance Engine**: Real-time directional cues (`MOVE CLOSER`, `MOVE BACK`, `MOVE LEFT`, `MOVE RIGHT`, `MOVE UP`, `MOVE DOWN`, `POSITION CORRECT`) based on target bounding box overlaps.
- **Image Quality Assessment**: Blur detection (Laplacian variance), brightness/exposure limits, resolution checks, vehicle framing overlap, and contrast evaluation.
- **Phase 5 Inspection Sessions & Vehicle Identification**:
  - Readable IDs: `INS-YYYYMMDD-XXXX` (e.g. `INS-20260830-0001`) and `VEH-XXXX` (e.g. `VEH-0001`).
  - Centralized inspection regions: Core MVP (`front`, `bonnet`, `left_front_door`, `right_front_door`) and extensible zones.
  - Filesystem JSON storage at `data/inspections/<inspection_id>/session.json` and region subdirectories.
  - Real-time session checklist and completion report showing completed vs missing regions.

---

## API Endpoints

### Inspection Sessions (Phase 5)
- `POST /api/inspections`: Create new inspection session.
- `GET /api/inspections`: List all inspection sessions.
- `GET /api/inspections/{inspection_id}`: Retrieve inspection details, progress, and images.
- `POST /api/inspections/{inspection_id}/start`: Start session and set state to `POSITIONING`.
- `POST /api/inspections/{inspection_id}/region`: Set active inspection region (`front`, `bonnet`, etc.).
- `POST /api/inspections/{inspection_id}/capture`: Run quality checks on captured frame and attach accepted image to session.
- `GET /api/inspections/{inspection_id}/images`: List all accepted image records.
- `POST /api/inspections/{inspection_id}/complete`: Finalize inspection session and return completed vs missing regions report.

### Core Endpoints (Phases 1–4)
- `GET /api/health`: Health status and YOLO detector readiness.
- `POST /api/detect`: Raw YOLO vehicle detection.
- `POST /api/guide`: Combined YOLO detection + camera positioning guidance.
- `POST /api/quality/assess`: Standalone image quality assessment.

---

## Running the Application

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Server
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
Open browser at: `http://localhost:8000/`

---

## Running Tests

```bash
# Run all test suites
python3 tests/test_inspection_session.py
python3 tests/test_guidance_engine.py
python3 tests/test_image_quality.py
```
