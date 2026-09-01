import os

# Car Damage Detection Configuration (Phase 6B)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Primary damage detection model weights
DAMAGE_MODEL_PATH = os.path.join(BASE_DIR, "runs", "detect", "cardd_damage_10ep", "weights", "best.pt")
FALLBACK_MODEL_PATH = os.path.join(BASE_DIR, "yolo11n.pt")

# Confidence & IoU thresholds
DAMAGE_CONFIDENCE_THRESHOLD = 0.25
DAMAGE_IOU_THRESHOLD = 0.45
DAMAGE_IMAGE_SIZE = 640

# CarDD 6 Damage Classes
DAMAGE_CLASSES = {
    0: "dent",
    1: "scratch",
    2: "crack",
    3: "glass_shatter",
    4: "tire_flat",
    5: "lamp_broken"
}

# Color palette (BGR for OpenCV visualization)
DAMAGE_COLORS_BGR = {
    "dent": (68, 68, 239),         # Red #EF4444
    "scratch": (11, 158, 245),     # Amber #F59E0B
    "crack": (129, 185, 16),       # Green #10B981
    "glass_shatter": (254, 242, 0),# Cyan #00F2FE
    "tire_flat": (246, 92, 139),   # Purple #8B5CF6
    "lamp_broken": (153, 72, 236), # Pink #EC4899
    "unknown": (200, 200, 200)
}

# HEX colors for Web / UI reporting
DAMAGE_COLORS_HEX = {
    "dent": "#EF4444",
    "scratch": "#F59E0B",
    "crack": "#10B981",
    "glass_shatter": "#00F2FE",
    "tire_flat": "#8B5CF6",
    "lamp_broken": "#EC4899",
    "unknown": "#9CA3AF"
}

# Damage severity baseline weights (used in Phase 7)
DAMAGE_SEVERITY_WEIGHTS = {
    "scratch": 1.0,
    "dent": 1.5,
    "crack": 2.0,
    "lamp_broken": 2.2,
    "glass_shatter": 2.8,
    "tire_flat": 3.0
}
