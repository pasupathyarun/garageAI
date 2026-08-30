"""
Domain models and Enums for Inspection Sessions - AI Car Garage Phase 5.
"""

from enum import Enum
from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field
from datetime import datetime


class InspectionStatus(str, Enum):
    CREATED = "CREATED"
    VEHICLE_DETECTED = "VEHICLE_DETECTED"
    POSITIONING = "POSITIONING"
    READY = "READY"
    CAPTURING = "CAPTURING"
    QUALITY_CHECK = "QUALITY_CHECK"
    ACCEPTED = "ACCEPTED"
    RETAKE = "RETAKE"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


# Centralized configuration for inspection regions
# Standardized slug identifiers mapped to display titles and category metadata
INSPECTION_REGIONS: Dict[str, Dict[str, Any]] = {
    "front": {
        "slug": "front",
        "display_name": "Front",
        "is_core": True,
        "description": "Front bumper, grille, and headlights",
    },
    "bonnet": {
        "slug": "bonnet",
        "display_name": "Bonnet",
        "is_core": True,
        "description": "Engine hood / bonnet surface",
    },
    "left_front_door": {
        "slug": "left_front_door",
        "display_name": "Left Front Door",
        "is_core": True,
        "description": "Driver side front door panel",
    },
    "right_front_door": {
        "slug": "right_front_door",
        "display_name": "Right Front Door",
        "is_core": True,
        "description": "Passenger side front door panel",
    },
    "rear": {
        "slug": "rear",
        "display_name": "Rear",
        "is_core": False,
        "description": "Rear bumper, boot/trunk lid, and taillights",
    },
    "windshield": {
        "slug": "windshield",
        "display_name": "Windshield",
        "is_core": False,
        "description": "Front windscreen glass and frame",
    },
    "roof": {
        "slug": "roof",
        "display_name": "Roof",
        "is_core": False,
        "description": "Vehicle roof panel",
    },
    "left_rear_door": {
        "slug": "left_rear_door",
        "display_name": "Left Rear Door",
        "is_core": False,
        "description": "Left rear door panel",
    },
    "right_rear_door": {
        "slug": "right_rear_door",
        "display_name": "Right Rear Door",
        "is_core": False,
        "description": "Right rear door panel",
    },
    "left_wheel": {
        "slug": "left_wheel",
        "display_name": "Front Left Wheel",
        "is_core": False,
        "description": "Left wheel rim and tire",
    },
    "right_wheel": {
        "slug": "right_wheel",
        "display_name": "Front Right Wheel",
        "is_core": False,
        "description": "Right wheel rim and tire",
    },
}

# List of core regions required for standard inspection
CORE_INSPECTION_REGIONS: List[str] = [
    slug for slug, info in INSPECTION_REGIONS.items() if info["is_core"]
]


def normalize_region_slug(region: str) -> str:
    """
    Normalizes any region name or slug into standard lowercase underscore slug.
    Examples: 'Front' -> 'front', 'Left Front Door' -> 'left_front_door'
    """
    if not region:
        return "front"
    cleaned = region.strip().lower().replace("-", "_").replace(" ", "_")
    # Clean multiple consecutive underscores
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned


def get_region_display_name(region_slug: str) -> str:
    """Returns human-readable display name for a given region slug."""
    slug = normalize_region_slug(region_slug)
    if slug in INSPECTION_REGIONS:
        return INSPECTION_REGIONS[slug]["display_name"]
    # Fallback to title case
    return slug.replace("_", " ").title()


class VehicleInfo(BaseModel):
    vehicle_id: str
    vehicle_class: Optional[str] = "car"
    confidence: Optional[float] = None
    first_detected_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    number_plate: Optional[str] = None  # Prepared for Phase 6 OCR (remains null for Phase 5)


class ImageRecord(BaseModel):
    image_id: str
    inspection_id: str
    vehicle_id: str
    region: str
    file_path: str
    metadata_path: str
    captured_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    quality_score: int
    quality_accepted: bool
    width: int
    height: int
    blur_score: float
    brightness_score: float
    contrast_score: float
    framing_score: float


class InspectionSession(BaseModel):
    inspection_id: str
    vehicle_id: str
    vehicle_class: Optional[str] = "car"
    number_plate: Optional[str] = None
    status: InspectionStatus = InspectionStatus.CREATED
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    current_region: Optional[str] = None
    completed_regions: List[str] = Field(default_factory=list)
    images: List[ImageRecord] = Field(default_factory=list)
    notes: Optional[str] = None
