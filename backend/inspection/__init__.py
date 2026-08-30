"""
Inspection Session Module - AI Car Garage Phase 5.
"""

from backend.inspection.models import (
    InspectionStatus,
    CORE_INSPECTION_REGIONS,
    INSPECTION_REGIONS,
    VehicleInfo,
    ImageRecord,
    InspectionSession,
    normalize_region_slug,
    get_region_display_name,
)
from backend.inspection.session_manager import InspectionSessionManager
from backend.inspection.router import router as inspection_router

__all__ = [
    "InspectionStatus",
    "CORE_INSPECTION_REGIONS",
    "INSPECTION_REGIONS",
    "VehicleInfo",
    "ImageRecord",
    "InspectionSession",
    "normalize_region_slug",
    "get_region_display_name",
    "InspectionSessionManager",
    "inspection_router",
]
