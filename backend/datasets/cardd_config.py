"""
CarDD Dataset Configuration - AI Car Garage Phase 6A.

Defines damage classes, directory paths, train/val/test split ratios,
and validation parameters for car damage detection and segmentation.
"""

import os
from typing import Dict, List, Any

# Root Project Directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")

# CarDD Subdirectories
RAW_DIR = os.path.join(DATASETS_DIR, "raw", "cardd")
PROCESSED_DIR = os.path.join(DATASETS_DIR, "processed", "cardd")
DETECTION_DIR = os.path.join(DATASETS_DIR, "detection", "cardd")
SEGMENTATION_DIR = os.path.join(DATASETS_DIR, "segmentation", "cardd")
METADATA_DIR = os.path.join(DATASETS_DIR, "metadata", "cardd")
REPORTS_DIR = os.path.join(DATASETS_DIR, "reports", "cardd")

# ── Damage Classes Definition ──────────────────────────────────────────────────
# 6 primary car damage classes defined in CarDD dataset
CARDD_CLASSES: List[str] = [
    "dent",           # ID 0
    "scratch",        # ID 1
    "crack",          # ID 2
    "glass_shatter",  # ID 3
    "tire_flat",      # ID 4
    "lamp_broken",    # ID 5
]

# Mapping between class names and continuous 0-indexed integer IDs
CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(CARDD_CLASSES)}
ID_TO_CLASS: Dict[int, str] = {i: name for i, name in enumerate(CARDD_CLASSES)}

# Extended category metadata including descriptions and color palettes for visualization
CATEGORY_METADATA: Dict[str, Dict[str, Any]] = {
    "dent": {
        "id": 0,
        "name": "Dent",
        "slug": "dent",
        "description": "Surface indentation or depression on metal/composite body panels",
        "color_hex": "#EF4444",  # Red
        "color_bgr": (68, 68, 239),
    },
    "scratch": {
        "id": 1,
        "name": "Scratch",
        "slug": "scratch",
        "description": "Linear paint abrasion or clear-coat scuff mark",
        "color_hex": "#F59E0B",  # Amber/Orange
        "color_bgr": (11, 158, 245),
    },
    "crack": {
        "id": 2,
        "name": "Crack",
        "slug": "crack",
        "description": "Structural fissure or split in bumper, grille, or body part",
        "color_hex": "#10B981",  # Emerald Green
        "color_bgr": (129, 185, 16),
    },
    "glass_shatter": {
        "id": 3,
        "name": "Glass Shatter",
        "slug": "glass_shatter",
        "description": "Fractured, spiderwebbed, or shattered windscreen/window glass",
        "color_hex": "#00F2FE",  # Cyan
        "color_bgr": (254, 242, 0),
    },
    "tire_flat": {
        "id": 4,
        "name": "Tire Flat",
        "slug": "tire_flat",
        "description": "Punctured, deflated, or collapsed wheel tire",
        "color_hex": "#8B5CF6",  # Purple
        "color_bgr": (246, 92, 139),
    },
    "lamp_broken": {
        "id": 5,
        "name": "Lamp Broken",
        "slug": "lamp_broken",
        "description": "Cracked, smashed, or missing headlamp/taillight lens or assembly",
        "color_hex": "#EC4899",  # Pink
        "color_bgr": (153, 72, 236),
    },
}

# Standard train/validation/test split ratios
DEFAULT_SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

# Supported image file extensions
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_cardd_directories():
    """Ensures all required CarDD dataset directories are created."""
    dirs = [
        RAW_DIR,
        PROCESSED_DIR,
        os.path.join(DETECTION_DIR, "images", "train"),
        os.path.join(DETECTION_DIR, "images", "val"),
        os.path.join(DETECTION_DIR, "images", "test"),
        os.path.join(DETECTION_DIR, "labels", "train"),
        os.path.join(DETECTION_DIR, "labels", "val"),
        os.path.join(DETECTION_DIR, "labels", "test"),
        os.path.join(SEGMENTATION_DIR, "images", "train"),
        os.path.join(SEGMENTATION_DIR, "images", "val"),
        os.path.join(SEGMENTATION_DIR, "images", "test"),
        os.path.join(SEGMENTATION_DIR, "labels", "train"),
        os.path.join(SEGMENTATION_DIR, "labels", "val"),
        os.path.join(SEGMENTATION_DIR, "labels", "test"),
        METADATA_DIR,
        REPORTS_DIR,
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return dirs
