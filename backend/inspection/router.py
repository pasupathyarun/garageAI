"""
Inspection API Router - AI Car Garage Phase 5.

Endpoints for managing inspection sessions, vehicle identification,
region workflow, capture integration with Quality Assessor, and completion reporting.
"""

import os
import re
import cv2
import json
import logging
import numpy as np
from datetime import datetime
from typing import Optional, List
from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Depends

from backend.inspection.models import (
    InspectionStatus,
    ImageRecord,
    normalize_region_slug,
    get_region_display_name,
    CORE_INSPECTION_REGIONS,
    INSPECTION_REGIONS,
)
from backend.inspection.schemas import (
    InspectionCreateRequest,
    InspectionCreateResponse,
    RegionSelectRequest,
    RegionSelectResponse,
    InspectionCompleteResponse,
    InspectionListResponse,
    InspectionSummary,
)
from backend.inspection.session_manager import InspectionSessionManager
from backend.detection.yolo_detector import YOLODetector
from backend.quality.quality_assessor import ImageQualityAssessor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/inspections", tags=["Inspections"])

# Global session manager instance
session_manager = InspectionSessionManager()


def get_detector() -> YOLODetector:
    """Dependency helper to access the global YOLO detector from main app."""
    from backend.main import detector
    return detector


def get_quality_assessor() -> ImageQualityAssessor:
    """Dependency helper to access the global Quality Assessor from main app."""
    from backend.main import quality_assessor
    return quality_assessor


# ── 1. Create Inspection ───────────────────────────────────────────────────────
@router.post("", response_model=InspectionCreateResponse, status_code=201)
@router.post("/", response_model=InspectionCreateResponse, status_code=201)
async def create_inspection(request: InspectionCreateRequest = InspectionCreateRequest()):
    """
    Creates a new inspection session with generated readable Inspection ID and Vehicle ID.
    Initializes session directories in data/inspections/<inspection_id>/.
    """
    try:
        session = session_manager.create_inspection(
            vehicle_class=request.vehicle_class,
            number_plate=request.number_plate,
            notes=request.notes,
        )
        return InspectionCreateResponse(
            inspection_id=session.inspection_id,
            vehicle_id=session.vehicle_id,
            status=session.status,
            created_at=session.created_at,
            vehicle_class=session.vehicle_class,
            number_plate=session.number_plate,
        )
    except Exception as e:
        logger.error(f"Error creating inspection: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── 2. List Inspections ────────────────────────────────────────────────────────
@router.get("", response_model=InspectionListResponse)
@router.get("/", response_model=InspectionListResponse)
async def list_inspections():
    """Lists all historical and active inspection sessions."""
    try:
        sessions = session_manager.list_inspections()
        summaries = [
            InspectionSummary(
                inspection_id=s.inspection_id,
                vehicle_id=s.vehicle_id,
                status=s.status,
                current_region=s.current_region,
                total_images=len(s.images),
                completed_regions_count=len(s.completed_regions),
                created_at=s.created_at,
                updated_at=s.updated_at,
            )
            for s in sessions
        ]
        return InspectionListResponse(
            inspections=summaries,
            total_count=len(summaries),
        )
    except Exception as e:
        logger.error(f"Error listing inspections: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── 3. Get Inspection by ID ────────────────────────────────────────────────────
@router.get("/{inspection_id}")
async def get_inspection(inspection_id: str):
    """Retrieves full inspection session data including completed regions and image records."""
    session = session_manager.get_inspection(inspection_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Inspection session '{inspection_id}' not found.")
    
    # Calculate progress metadata
    completed_set = set(session.completed_regions)
    missing_regions = [r for r in CORE_INSPECTION_REGIONS if r not in completed_set]

    data = session.model_dump()
    data["missing_regions"] = missing_regions
    data["core_regions"] = CORE_INSPECTION_REGIONS
    data["is_fully_completed"] = len(missing_regions) == 0
    return data


# ── 4. Start Inspection ────────────────────────────────────────────────────────
@router.post("/{inspection_id}/start")
async def start_inspection(inspection_id: str):
    """Transitions inspection state to active (POSITIONING)."""
    session = session_manager.get_inspection(inspection_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Inspection session '{inspection_id}' not found.")

    updated_session = session_manager.update_status(inspection_id, InspectionStatus.POSITIONING)
    return {
        "inspection_id": inspection_id,
        "status": updated_session.status if updated_session else InspectionStatus.POSITIONING,
        "message": "Inspection session started and ready for vehicle positioning.",
    }


# ── 5. Set Inspection Region ───────────────────────────────────────────────────
@router.post("/{inspection_id}/region", response_model=RegionSelectResponse)
async def set_inspection_region(inspection_id: str, request: RegionSelectRequest):
    """Sets the active inspection region for the session."""
    session = session_manager.get_inspection(inspection_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Inspection session '{inspection_id}' not found.")

    updated_session = session_manager.set_current_region(inspection_id, request.region)
    slug = normalize_region_slug(request.region)
    display_name = get_region_display_name(slug)

    return RegionSelectResponse(
        inspection_id=inspection_id,
        current_region=slug,
        display_name=display_name,
        status=updated_session.status,
        completed_regions=updated_session.completed_regions,
    )


# ── 6. Capture Image & Attach to Inspection ───────────────────────────────────
@router.post("/{inspection_id}/capture")
async def capture_and_assess(
    inspection_id: str,
    file: UploadFile = File(...),
    region: Optional[str] = Query(default=None, description="Optional region override"),
    detector: YOLODetector = Depends(get_detector),
    quality_assessor: ImageQualityAssessor = Depends(get_quality_assessor),
):
    """
    Evaluates captured image using existing YOLO detector and ImageQualityAssessor.
    
    If accepted:
      - Saves image in data/inspections/<inspection_id>/<region>/
      - Saves companion JSON metadata
      - Creates ImageRecord and attaches to session
      - Marks region as completed
      - Updates inspection status to ACCEPTED
      
    If rejected:
      - Does not complete region
      - Updates inspection status to RETAKE
      - Returns assessment result with issues and actionable retake recommendations
    """
    session = session_manager.get_inspection(inspection_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Inspection session '{inspection_id}' not found.")

    if not detector.is_loaded:
        raise HTTPException(status_code=503, detail="YOLO detector model is not loaded.")

    try:
        # Determine target region
        target_region = region or session.current_region or "front"
        region_slug = normalize_region_slug(target_region)
        region_display = get_region_display_name(region_slug)

        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image format.")

        # 1. Run YOLO Detection on captured frame
        detection_result = detector.detect(frame)
        detection_data = detector.get_detection_data(detection_result)

        # 2. Run Image Quality Assessment
        assessment = quality_assessor.assess(frame, detection_data, region_display)

        # 3. Handle Accepted Capture
        if assessment["accepted"]:
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{region_slug}_{timestamp_str}.jpg"
            meta_filename = f"{region_slug}_{timestamp_str}_metadata.json"

            # Create region storage folder
            session_dir = session_manager.get_session_dir(inspection_id)
            region_dir = os.path.join(session_dir, region_slug)
            os.makedirs(region_dir, exist_ok=True)

            image_path = os.path.join(region_dir, filename)
            meta_path = os.path.join(region_dir, meta_filename)

            # Save JPEG image
            cv2.imwrite(image_path, frame)

            # Prepare structured metadata
            h, w = frame.shape[:2]
            metrics = assessment.get("metrics", {})
            meta_dict = {
                "inspection_id": inspection_id,
                "vehicle_id": session.vehicle_id,
                "region": region_slug,
                "timestamp": datetime.now().isoformat(),
                "filename": filename,
                "width": w,
                "height": h,
                "blur_score": metrics.get("blur_score", 0.0),
                "brightness": metrics.get("brightness", 0.0),
                "contrast_score": metrics.get("contrast_score", 0.0),
                "framing_score": metrics.get("framing_score", 0.0),
                "quality_score": assessment.get("quality_score", 0),
                "quality": assessment.get("quality", "UNKNOWN"),
                "accepted": True,
            }

            with open(meta_path, "w", encoding="utf-8") as mf:
                json.dump(meta_dict, mf, indent=2)

            # Create ImageRecord
            img_id = f"IMG-{inspection_id}-{region_slug}-{timestamp_str}"
            rel_file_path = f"/data/inspections/{inspection_id}/{region_slug}/{filename}"
            rel_meta_path = f"/data/inspections/{inspection_id}/{region_slug}/{meta_filename}"

            image_record = ImageRecord(
                image_id=img_id,
                inspection_id=inspection_id,
                vehicle_id=session.vehicle_id,
                region=region_slug,
                file_path=rel_file_path,
                metadata_path=rel_meta_path,
                captured_at=datetime.now().isoformat(),
                quality_score=assessment.get("quality_score", 0),
                quality_accepted=True,
                width=w,
                height=h,
                blur_score=metrics.get("blur_score", 0.0),
                brightness_score=metrics.get("brightness", 0.0),
                contrast_score=metrics.get("contrast_score", 0.0),
                framing_score=metrics.get("framing_score", 0.0),
            )

            # Attach to session
            updated_session = session_manager.attach_image(inspection_id, image_record)

            assessment["saved_image"] = {
                "image_id": img_id,
                "filename": filename,
                "path": rel_file_path,
                "metadata_file": meta_filename,
                "metadata_path": rel_meta_path,
            }
            assessment["inspection_status"] = updated_session.status.value if updated_session else "ACCEPTED"
            assessment["completed_regions"] = updated_session.completed_regions if updated_session else []

        else:
            # Quality failed — update status to RETAKE
            updated_session = session_manager.update_status(inspection_id, InspectionStatus.RETAKE)
            assessment["inspection_status"] = updated_session.status.value if updated_session else "RETAKE"
            assessment["completed_regions"] = updated_session.completed_regions if updated_session else []

        return assessment

    except Exception as e:
        logger.error(f"Error during inspection capture {inspection_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ── 7. List Inspection Images ─────────────────────────────────────────────────
@router.get("/{inspection_id}/images", response_model=List[ImageRecord])
async def list_inspection_images(inspection_id: str):
    """Returns all accepted image records attached to the inspection."""
    session = session_manager.get_inspection(inspection_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Inspection session '{inspection_id}' not found.")

    return session.images


# ── 8. Complete Inspection ────────────────────────────────────────────────────
@router.post("/{inspection_id}/complete", response_model=InspectionCompleteResponse)
async def complete_inspection(inspection_id: str):
    """
    Completes the inspection and generates final completion report,
    including completed regions, missing regions, and total accepted images.
    """
    summary = session_manager.complete_inspection(inspection_id)
    if not summary:
        raise HTTPException(status_code=404, detail=f"Inspection session '{inspection_id}' not found.")

    return InspectionCompleteResponse(
        inspection_id=summary["inspection_id"],
        vehicle_id=summary["vehicle_id"],
        status=InspectionStatus.COMPLETED,
        completed_at=summary["completed_at"],
        total_images=summary["total_images"],
        completed_regions=summary["completed_regions"],
        missing_regions=summary["missing_regions"],
        is_fully_completed=summary["is_fully_completed"],
        summary=summary,
    )
