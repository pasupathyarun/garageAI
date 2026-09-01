import os
import sys
import numpy as np
import cv2
import pytest

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.detection.damage_detector import DamageDetector
from backend.detection.damage_config import (
    DAMAGE_CLASSES,
    DAMAGE_COLORS_BGR,
    DAMAGE_COLORS_HEX,
    DAMAGE_SEVERITY_WEIGHTS
)


def test_damage_classes_mapping():
    """Validates 6 CarDD damage classes and indices."""
    assert len(DAMAGE_CLASSES) == 6
    assert DAMAGE_CLASSES[0] == "dent"
    assert DAMAGE_CLASSES[1] == "scratch"
    assert DAMAGE_CLASSES[2] == "crack"
    assert DAMAGE_CLASSES[3] == "glass_shatter"
    assert DAMAGE_CLASSES[4] == "tire_flat"
    assert DAMAGE_CLASSES[5] == "lamp_broken"


def test_damage_colors_and_weights():
    """Validates color palette and severity weights."""
    for cls_name in DAMAGE_CLASSES.values():
        assert cls_name in DAMAGE_COLORS_BGR
        assert cls_name in DAMAGE_COLORS_HEX
        assert cls_name in DAMAGE_SEVERITY_WEIGHTS
        assert DAMAGE_SEVERITY_WEIGHTS[cls_name] > 0


def test_damage_detector_init_and_fallback():
    """Validates initialization and fallback loading."""
    detector = DamageDetector(model_path="non_existent_weights.pt")
    loaded = detector.load_model()
    # Should fallback to yolo11n.pt if trained weights not found yet
    assert loaded is True
    assert detector.is_loaded is True


def test_damage_detector_inference_on_synthetic_frame():
    """Runs inference on a synthetic image to verify response schema."""
    detector = DamageDetector()
    detector.load_model()

    # Create dummy 1280x720 3-channel image
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)

    result = detector.detect_damages(frame)
    damage_data = detector.get_damage_data(result, frame_shape=(720, 1280))

    assert "damage_detected" in damage_data
    assert "total_damages" in damage_data
    assert "damages" in damage_data
    assert "summary" in damage_data
    assert isinstance(damage_data["damages"], list)

    annotated = detector.draw_damages(frame, damage_data)
    assert annotated is not None
    assert annotated.shape == frame.shape
