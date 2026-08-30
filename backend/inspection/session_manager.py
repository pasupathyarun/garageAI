"""
Inspection Session Manager - AI Car Garage Phase 5.

Service layer managing inspection sessions, vehicle identification,
filesystem JSON persistence, status lifecycle, region tracking, and image attachments.
"""

import os
import re
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

from backend.inspection.models import (
    InspectionSession,
    InspectionStatus,
    ImageRecord,
    VehicleInfo,
    CORE_INSPECTION_REGIONS,
    INSPECTION_REGIONS,
    normalize_region_slug,
    get_region_display_name,
)

logger = logging.getLogger(__name__)


class InspectionSessionManager:
    """
    Manages inspection sessions and persistence in data/inspections/<inspection_id>/.
    """

    def __init__(self, base_data_dir: Optional[str] = None):
        if base_data_dir is None:
            # Default project root / data / inspections
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            self.base_dir = os.path.join(project_root, "data", "inspections")
        else:
            self.base_dir = base_data_dir

        os.makedirs(self.base_dir, exist_ok=True)
        logger.info(f"InspectionSessionManager initialized with storage dir: {self.base_dir}")

    # ── Identifier Generation ──────────────────────────────────────────────────

    def generate_inspection_id(self, date: Optional[datetime] = None) -> str:
        """
        Generates a readable sequential inspection ID formatted as INS-YYYYMMDD-XXXX.
        Example: INS-20260830-0001
        """
        if date is None:
            date = datetime.now()
        date_str = date.strftime("%Y%m%d")
        pattern = re.compile(rf"^INS-{date_str}-(\d{{4}})$")

        highest_num = 0
        if os.path.exists(self.base_dir):
            for entry in os.listdir(self.base_dir):
                match = pattern.match(entry)
                if match:
                    num = int(match.group(1))
                    if num > highest_num:
                        highest_num = num

        next_num = highest_num + 1
        return f"INS-{date_str}-{next_num:04d}"

    def generate_vehicle_id(self) -> str:
        """
        Generates a persistent sequential vehicle ID formatted as VEH-XXXX.
        Example: VEH-0001
        Scans all existing inspection sessions across all days to increment.
        """
        pattern = re.compile(r"^VEH-(\d{4,})$")
        highest_num = 0

        if os.path.exists(self.base_dir):
            for entry in os.listdir(self.base_dir):
                session_path = os.path.join(self.base_dir, entry, "session.json")
                if os.path.exists(session_path):
                    try:
                        with open(session_path, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            veh_id = data.get("vehicle_id", "")
                            match = pattern.match(veh_id)
                            if match:
                                num = int(match.group(1))
                                if num > highest_num:
                                    highest_num = num
                    except Exception as e:
                        logger.warning(f"Error reading {session_path} for vehicle id: {e}")

        next_num = highest_num + 1
        return f"VEH-{next_num:04d}"

    # ── Persistence Helpers ───────────────────────────────────────────────────

    def get_session_dir(self, inspection_id: str) -> str:
        return os.path.join(self.base_dir, inspection_id)

    def get_session_file_path(self, inspection_id: str) -> str:
        return os.path.join(self.get_session_dir(inspection_id), "session.json")

    def _save_session(self, session: InspectionSession) -> None:
        """Saves session object to data/inspections/<inspection_id>/session.json"""
        session_dir = self.get_session_dir(session.inspection_id)
        os.makedirs(session_dir, exist_ok=True)
        session_file = self.get_session_file_path(session.inspection_id)

        # Update modified timestamp
        session.updated_at = datetime.now().isoformat()

        with open(session_file, "w", encoding="utf-8") as f:
            json.dump(session.model_dump(), f, indent=2)
        logger.info(f"Saved inspection session {session.inspection_id} to {session_file}")

    # ── Service Methods ────────────────────────────────────────────────────────

    def create_inspection(
        self,
        vehicle_class: Optional[str] = "car",
        number_plate: Optional[str] = None,
        notes: Optional[str] = None,
        custom_inspection_id: Optional[str] = None,
        custom_vehicle_id: Optional[str] = None,
    ) -> InspectionSession:
        """
        Creates and persists a new inspection session with initialized directory structure.
        """
        inspection_id = custom_inspection_id or self.generate_inspection_id()
        vehicle_id = custom_vehicle_id or self.generate_vehicle_id()
        now_str = datetime.now().isoformat()

        session = InspectionSession(
            inspection_id=inspection_id,
            vehicle_id=vehicle_id,
            vehicle_class=vehicle_class or "car",
            number_plate=number_plate,
            status=InspectionStatus.CREATED,
            created_at=now_str,
            updated_at=now_str,
            current_region=None,
            completed_regions=[],
            images=[],
            notes=notes,
        )

        session_dir = self.get_session_dir(inspection_id)
        os.makedirs(session_dir, exist_ok=True)

        # Pre-create region subdirectories for core inspection regions
        for region_slug in CORE_INSPECTION_REGIONS:
            os.makedirs(os.path.join(session_dir, region_slug), exist_ok=True)

        self._save_session(session)
        logger.info(f"Created new inspection session: {inspection_id} (Vehicle: {vehicle_id})")
        return session

    def get_inspection(self, inspection_id: str) -> Optional[InspectionSession]:
        """
        Loads an existing inspection session from filesystem JSON.
        """
        session_file = self.get_session_file_path(inspection_id)
        if not os.path.exists(session_file):
            logger.warning(f"Inspection session {inspection_id} not found at {session_file}")
            return None

        try:
            with open(session_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return InspectionSession(**data)
        except Exception as e:
            logger.error(f"Failed to load inspection session {inspection_id}: {e}", exc_info=True)
            return None

    def list_inspections(self) -> List[InspectionSession]:
        """
        Lists all inspection sessions found in the storage directory.
        """
        sessions = []
        if not os.path.exists(self.base_dir):
            return sessions

        for entry in sorted(os.listdir(self.base_dir), reverse=True):
            session_file = os.path.join(self.base_dir, entry, "session.json")
            if os.path.exists(session_file):
                try:
                    with open(session_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        sessions.append(InspectionSession(**data))
                except Exception as e:
                    logger.warning(f"Failed to load session from {session_file}: {e}")
        return sessions

    def update_status(self, inspection_id: str, new_status: InspectionStatus) -> Optional[InspectionSession]:
        """
        Updates the lifecycle status of an inspection session.
        """
        session = self.get_inspection(inspection_id)
        if not session:
            return None

        session.status = new_status
        self._save_session(session)
        logger.info(f"Updated inspection {inspection_id} status to {new_status.value}")
        return session

    def set_current_region(self, inspection_id: str, region_name: str) -> Optional[InspectionSession]:
        """
        Sets the active inspection region, ensures its folder exists, and updates state.
        """
        session = self.get_inspection(inspection_id)
        if not session:
            return None

        slug = normalize_region_slug(region_name)
        session.current_region = slug

        # Ensure region directory exists
        region_dir = os.path.join(self.get_session_dir(inspection_id), slug)
        os.makedirs(region_dir, exist_ok=True)

        # Transition status to POSITIONING if currently in basic state
        if session.status in [InspectionStatus.CREATED, InspectionStatus.ACCEPTED, InspectionStatus.RETAKE]:
            session.status = InspectionStatus.POSITIONING

        self._save_session(session)
        logger.info(f"Inspection {inspection_id} active region set to: {slug}")
        return session

    def attach_image(
        self,
        inspection_id: str,
        image_record: ImageRecord,
    ) -> Optional[InspectionSession]:
        """
        Attaches a captured image record to the inspection session,
        updates completed regions (if accepted), and sets status.
        """
        session = self.get_inspection(inspection_id)
        if not session:
            return None

        session.images.append(image_record)

        if image_record.quality_accepted:
            slug = normalize_region_slug(image_record.region)
            if slug not in session.completed_regions:
                session.completed_regions.append(slug)
            session.status = InspectionStatus.ACCEPTED
        else:
            session.status = InspectionStatus.RETAKE

        self._save_session(session)
        logger.info(f"Attached image {image_record.image_id} to inspection {inspection_id} (accepted={image_record.quality_accepted})")
        return session

    def get_images(self, inspection_id: str) -> Optional[List[ImageRecord]]:
        """
        Returns all attached images for a session.
        """
        session = self.get_inspection(inspection_id)
        if not session:
            return None
        return session.images

    def complete_inspection(self, inspection_id: str) -> Optional[Dict[str, Any]]:
        """
        Completes an inspection session, calculating completed vs missing regions.
        """
        session = self.get_inspection(inspection_id)
        if not session:
            return None

        completed_set = set(session.completed_regions)
        missing_regions = [r for r in CORE_INSPECTION_REGIONS if r not in completed_set]
        is_fully_completed = len(missing_regions) == 0

        session.status = InspectionStatus.COMPLETED
        self._save_session(session)

        accepted_images = [img for img in session.images if img.quality_accepted]

        summary = {
            "inspection_id": session.inspection_id,
            "vehicle_id": session.vehicle_id,
            "vehicle_class": session.vehicle_class,
            "number_plate": session.number_plate,
            "status": session.status.value,
            "created_at": session.created_at,
            "completed_at": session.updated_at,
            "total_images": len(session.images),
            "accepted_images_count": len(accepted_images),
            "completed_regions": session.completed_regions,
            "completed_regions_display": [get_region_display_name(r) for r in session.completed_regions],
            "missing_regions": missing_regions,
            "missing_regions_display": [get_region_display_name(r) for r in missing_regions],
            "is_fully_completed": is_fully_completed,
            "core_regions_required": CORE_INSPECTION_REGIONS,
        }

        logger.info(f"Completed inspection {inspection_id}. Missing regions: {missing_regions}")
        return summary
