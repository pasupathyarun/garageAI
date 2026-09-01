import os
import re
import json
import cv2
import numpy as np
import logging
from datetime import datetime
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from backend.detection.yolo_detector import YOLODetector
from backend.detection.damage_detector import DamageDetector
from backend.guidance.guidance_engine import get_guidance_state
from backend.quality.quality_assessor import ImageQualityAssessor
from backend.inspection.router import router as inspection_router

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Initialise detector globally (loaded once on startup)
detector = YOLODetector()
# Initialise damage detector
damage_detector = DamageDetector()
# Initialise quality assessor
quality_assessor = ImageQualityAssessor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models once when the server starts."""
    logger.info("Initializing application startup sequence...")
    v_success = detector.load_model()
    d_success = damage_detector.load_model()
    if not v_success:
        logger.error("CRITICAL: Failed to load vehicle YOLO weights during startup.")
    else:
        logger.info("Startup complete. Vehicle YOLO model is active and loaded.")
    if not d_success:
        logger.warning("Damage detector model could not be loaded initially.")
    else:
        logger.info("Damage detector model loaded successfully.")
    yield
    logger.info("Shutting down backend services...")


app = FastAPI(
    title="AI Car Garage - Camera Guided Vehicle Inspection",
    description="Inspection Session and Camera Guided Vehicle Inspection MVP",
    version="1.1.0",
    lifespan=lifespan,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR    = os.path.join(BASE_DIR, "frontend")
CAPTURED_DIR    = os.path.join(BASE_DIR, "captured_images")
INSPECTIONS_DIR = os.path.join(BASE_DIR, "data", "inspections")
os.makedirs(CAPTURED_DIR, exist_ok=True)
os.makedirs(INSPECTIONS_DIR, exist_ok=True)

app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")
app.mount("/captured_images", StaticFiles(directory=CAPTURED_DIR), name="captured_images")
app.mount("/data/inspections", StaticFiles(directory=INSPECTIONS_DIR), name="inspections_data")

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(inspection_router)


# ── Static routes ──────────────────────────────────────────────────────────────
@app.get("/")
async def get_index():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Frontend index.html not found."}


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "message": "AI Car Garage Backend is running.",
        "detector_loaded": detector.is_loaded,
    }


# ── Phase 2 endpoint (kept for standalone test script) ────────────────────────
@app.post("/api/detect")
async def detect_vehicles(file: UploadFile = File(...)):
    """Raw YOLO detection — returns bounding boxes without guidance."""
    if not detector.is_loaded:
        raise HTTPException(status_code=503, detail="YOLO model not loaded.")
    try:
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image format.")
        result = detector.detect(frame)
        return detector.get_detection_data(result)
    except Exception as e:
        logger.error(f"/api/detect error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Phase 3 endpoint ───────────────────────────────────────────────────────────
@app.post("/api/guide")
async def guide_camera(
    file: UploadFile = File(...),
    region: str = Query(default="Front",
                        description="Inspection region name, e.g. 'Right Front Door'"),
):
    """
    YOLO detection + guidance engine in one call.

    Returns structured guidance JSON including:
      - detection data (bbox, confidence)
      - target guide geometry
      - horizontal / vertical / scale sub-states
      - primary instruction (MOVE CLOSER, POSITION CORRECT, …)
      - capture_ready flag
    """
    if not detector.is_loaded:
        raise HTTPException(status_code=503, detail="YOLO model not loaded.")
    try:
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image format.")

        frame_h, frame_w = frame.shape[:2]

        # 1. Detect
        result         = detector.detect(frame)
        detection_data = detector.get_detection_data(result)

        # 2. Guide
        guidance = get_guidance_state(detection_data, frame_w, frame_h, region)

        return guidance

    except Exception as e:
        logger.error(f"/api/guide error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Phase 4 endpoint: Image Quality Assessment ─────────────────────────────────
@app.post("/api/quality/assess")
async def assess_image_quality(
    file: UploadFile = File(...),
    region: str = Query(default="Front",
                        description="Inspection region name, e.g. 'Right Front Door'"),
):
    """
    Evaluates captured image quality (blur, brightness, underexposure, overexposure,
    resolution, framing using YOLO detection, and contrast).

    If accepted == true:
      - Saves image to captured_images/{region}_{timestamp}.jpg
      - Saves metadata JSON file in captured_images/
      - Returns assessment result with saved file path

    If accepted == false:
      - Does NOT save accepted inspection image
      - Returns assessment result with issues and recommendation for retake
    """
    if not detector.is_loaded:
        raise HTTPException(status_code=503, detail="YOLO model not loaded.")

    try:
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image format.")

        # 1. Run YOLO Detection on captured frame for framing evaluation
        detection_result = detector.detect(frame)
        detection_data   = detector.get_detection_data(detection_result)

        # 2. Run Image Quality Assessment
        assessment = quality_assessor.assess(frame, detection_data, region)

        # 3. If accepted, save image and metadata
        if assessment["accepted"]:
            # Sanitize region slug for filename
            clean_region = re.sub(r'[^a-zA-Z0-9]+', '_', region.strip().lower()).strip('_')
            timestamp_str = datetime.now().strftime("%Y-%m-%d_%H%M%S")
            filename = f"{clean_region}_{timestamp_str}.jpg"
            image_save_path = os.path.join(CAPTURED_DIR, filename)

            # Write image file
            cv2.imwrite(image_save_path, frame)
            logger.info(f"Saved accepted inspection image to {image_save_path}")

            # Prepare metadata according to Phase 4 specifications
            metadata = {
                "timestamp": datetime.now().isoformat(),
                "inspection_region": clean_region,
                "image_filename": filename,
                "saved_path": os.path.relpath(image_save_path, BASE_DIR),
                "width": assessment["metrics"]["resolution"]["width"],
                "height": assessment["metrics"]["resolution"]["height"],
                "blur_score": assessment["metrics"]["blur_score"],
                "brightness": assessment["metrics"]["brightness"],
                "dark_pixel_ratio": assessment["metrics"]["dark_pixel_ratio"],
                "bright_pixel_ratio": assessment["metrics"]["bright_pixel_ratio"],
                "framing_score": assessment["metrics"]["framing_score"],
                "contrast_score": assessment["metrics"]["contrast_score"],
                "quality_score": assessment["quality_score"],
                "quality": assessment["quality"],
                "accepted": True
            }

            # Write companion JSON metadata
            meta_filename = f"{clean_region}_{timestamp_str}_metadata.json"
            meta_save_path = os.path.join(CAPTURED_DIR, meta_filename)
            with open(meta_save_path, "w") as mf:
                json.dump(metadata, mf, indent=2)

            assessment["saved_image"] = {
                "filename": filename,
                "path": f"/captured_images/{filename}",
                "metadata_file": meta_filename,
                "metadata": metadata
            }

        return assessment

    except Exception as e:
        logger.error(f"/api/quality/assess error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── Phase 6B endpoint: Damage Detection ───────────────────────────────────────
@app.post("/api/damages/detect")
async def detect_car_damages(
    file: UploadFile = File(...),
    confidence: float = Query(default=0.15, ge=0.01, le=1.0, description="Confidence threshold"),
    imgsz: int = Query(default=None, ge=320, le=2560, description="Optional inference image size")
):
    """
    Evaluates vehicle frame for 6 CarDD damage categories:
    dent, scratch, crack, glass_shatter, tire_flat, lamp_broken.
    """
    if not damage_detector.is_loaded:
        damage_detector.load_model()
        if not damage_detector.is_loaded:
            raise HTTPException(status_code=503, detail="Damage detection model not loaded.")

    try:
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image format.")

        frame_h, frame_w = frame.shape[:2]
        result = damage_detector.detect_damages(frame, conf_threshold=confidence, imgsz=imgsz)
        damage_data = damage_detector.get_damage_data(result, frame_shape=(frame_h, frame_w))
        return damage_data

    except Exception as e:
        logger.error(f"/api/damages/detect error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


