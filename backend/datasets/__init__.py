"""
Car Damage Datasets Module - AI Car Garage Phase 6A.
"""

from backend.datasets.cardd_config import (
    CARDD_CLASSES,
    CLASS_TO_ID,
    ID_TO_CLASS,
    CATEGORY_METADATA,
    DETECTION_DIR,
    SEGMENTATION_DIR,
    RAW_DIR,
    PROCESSED_DIR,
    METADATA_DIR,
    REPORTS_DIR,
    ensure_cardd_directories,
)
from backend.datasets.coco_converter import (
    CarDDCOCOConverter,
    coco_bbox_to_yolo,
    coco_polygon_to_yolo,
)
from backend.datasets.dataset_validator import CarDDDatasetValidator
from backend.datasets.dataset_analyzer import CarDDDatasetAnalyzer
from backend.datasets.synthetic_cardd_builder import generate_sample_cardd_dataset

__all__ = [
    "CARDD_CLASSES",
    "CLASS_TO_ID",
    "ID_TO_CLASS",
    "CATEGORY_METADATA",
    "DETECTION_DIR",
    "SEGMENTATION_DIR",
    "RAW_DIR",
    "PROCESSED_DIR",
    "METADATA_DIR",
    "REPORTS_DIR",
    "ensure_cardd_directories",
    "CarDDCOCOConverter",
    "coco_bbox_to_yolo",
    "coco_polygon_to_yolo",
    "CarDDDatasetValidator",
    "CarDDDatasetAnalyzer",
    "generate_sample_cardd_dataset",
]
