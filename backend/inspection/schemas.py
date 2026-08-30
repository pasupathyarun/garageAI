"""
Pydantic Schemas for API requests and responses - AI Car Garage Phase 5.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from backend.inspection.models import (
    InspectionStatus,
    ImageRecord,
    InspectionSession,
)


class InspectionCreateRequest(BaseModel):
    vehicle_class: Optional[str] = Field(default="car", description="Vehicle type: car, truck, bus, motorcycle")
    number_plate: Optional[str] = Field(default=None, description="Optional license plate (Phase 6)")
    notes: Optional[str] = Field(default=None, description="Optional inspector notes")


class InspectionCreateResponse(BaseModel):
    inspection_id: str
    vehicle_id: str
    status: InspectionStatus
    created_at: str
    vehicle_class: Optional[str] = "car"
    number_plate: Optional[str] = None


class RegionSelectRequest(BaseModel):
    region: str = Field(..., description="Target inspection region, e.g. 'front', 'bonnet', 'Front', 'Left Front Door'")


class RegionSelectResponse(BaseModel):
    inspection_id: str
    current_region: str
    display_name: str
    status: InspectionStatus
    completed_regions: List[str]


class InspectionCompleteResponse(BaseModel):
    inspection_id: str
    vehicle_id: str
    status: InspectionStatus
    completed_at: str
    total_images: int
    completed_regions: List[str]
    missing_regions: List[str]
    is_fully_completed: bool
    summary: Dict[str, Any]


class InspectionSummary(BaseModel):
    inspection_id: str
    vehicle_id: str
    status: InspectionStatus
    current_region: Optional[str]
    total_images: int
    completed_regions_count: int
    created_at: str
    updated_at: str


class InspectionListResponse(BaseModel):
    inspections: List[InspectionSummary]
    total_count: int
