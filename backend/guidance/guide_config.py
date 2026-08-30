"""
Guide Configuration for AI Car Garage - Phase 3

All target positions are expressed as fractions of the frame dimensions (0.0 – 1.0).
This makes the guide resolution-independent.

TARGET BOX: The rectangular region in the camera frame where the vehicle should be positioned.
  - target_cx, target_cy: center of the target box (fraction of frame width/height)
  - target_w,  target_h:  width and height of the target box (fraction of frame)

TOLERANCES:
  - center_tolerance:  how far (fraction of frame) the vehicle center may be from the target center
                       before a directional instruction is issued.
  - scale_min / scale_max: acceptable ratio of vehicle_area / target_area.
                            Below scale_min → TOO FAR.  Above scale_max → TOO CLOSE.
  - min_confidence:    minimum YOLO confidence to act on.
"""

# ── Default guide (used if a region has no specific override) ──────────────────
DEFAULT_GUIDE = {
    "target_cx": 0.50,       # horizontally centred
    "target_cy": 0.50,       # vertically centred
    "target_w":  0.55,       # 55 % of frame width
    "target_h":  0.55,       # 55 % of frame height
    "center_tolerance": 0.08, # 8 % of frame dimension = "close enough"
    "scale_min":  0.25,      # vehicle must occupy at least 25 % of target area
    "scale_max":  2.20,      # vehicle must not be more than 2.2× target area
    "min_confidence": 0.40,
}

# ── Per-region overrides ───────────────────────────────────────────────────────
# Only keys that differ from DEFAULT_GUIDE need to be listed here.
# The engine merges the override with DEFAULT_GUIDE at runtime.
REGION_GUIDES = {
    "Front": {
        "target_cx": 0.50,
        "target_cy": 0.52,
        "target_w":  0.60,
        "target_h":  0.50,
    },
    "Rear": {
        "target_cx": 0.50,
        "target_cy": 0.52,
        "target_w":  0.60,
        "target_h":  0.50,
    },
    "Left Side": {
        "target_cx": 0.50,
        "target_cy": 0.50,
        "target_w":  0.75,
        "target_h":  0.45,
    },
    "Right Side": {
        "target_cx": 0.50,
        "target_cy": 0.50,
        "target_w":  0.75,
        "target_h":  0.45,
    },
    "Bonnet": {
        "target_cx": 0.50,
        "target_cy": 0.45,
        "target_w":  0.60,
        "target_h":  0.55,
        "center_tolerance": 0.10,
    },
    "Roof": {
        "target_cx": 0.50,
        "target_cy": 0.40,
        "target_w":  0.65,
        "target_h":  0.40,
        "center_tolerance": 0.10,
    },
    "Left Front Door": {
        "target_cx": 0.50,
        "target_cy": 0.50,
        "target_w":  0.50,
        "target_h":  0.55,
    },
    "Right Front Door": {
        "target_cx": 0.50,
        "target_cy": 0.50,
        "target_w":  0.50,
        "target_h":  0.55,
    },
    "Left Rear Door": {
        "target_cx": 0.50,
        "target_cy": 0.50,
        "target_w":  0.50,
        "target_h":  0.55,
    },
    "Right Rear Door": {
        "target_cx": 0.50,
        "target_cy": 0.50,
        "target_w":  0.50,
        "target_h":  0.55,
    },
    "Front Left Wheel": {
        "target_cx": 0.50,
        "target_cy": 0.55,
        "target_w":  0.35,
        "target_h":  0.40,
        "center_tolerance": 0.06,
        "scale_min": 0.30,
    },
    "Front Right Wheel": {
        "target_cx": 0.50,
        "target_cy": 0.55,
        "target_w":  0.35,
        "target_h":  0.40,
        "center_tolerance": 0.06,
        "scale_min": 0.30,
    },
    "Rear Left Wheel": {
        "target_cx": 0.50,
        "target_cy": 0.55,
        "target_w":  0.35,
        "target_h":  0.40,
        "center_tolerance": 0.06,
        "scale_min": 0.30,
    },
    "Rear Right Wheel": {
        "target_cx": 0.50,
        "target_cy": 0.55,
        "target_w":  0.35,
        "target_h":  0.40,
        "center_tolerance": 0.06,
        "scale_min": 0.30,
    },
}

# Recommended camera angles (degrees from vertical / pitch) per region
RECOMMENDED_ANGLES = {
    "Front":            90,
    "Rear":             90,
    "Left Side":        90,
    "Right Side":       90,
    "Bonnet":           45,
    "Roof":             30,
    "Left Front Door":  90,
    "Right Front Door": 90,
    "Left Rear Door":   90,
    "Right Rear Door":  90,
    "Front Left Wheel": 90,
    "Front Right Wheel":90,
    "Rear Left Wheel":  90,
    "Rear Right Wheel": 90,
}


def get_guide_for_region(region: str) -> dict:
    """Return the merged guide config for the given region name."""
    override = REGION_GUIDES.get(region, {})
    return {**DEFAULT_GUIDE, **override}
