"""
Quality Assessment Configuration for AI Car Garage - Phase 4

All thresholds in this module are baseline prototype defaults.
NOTE: These thresholds are heuristic prototype values and must be calibrated
using a real vehicle-inspection dataset under varied lighting and camera conditions.
"""

QUALITY_CONFIG = {
    # ── 1. Blur Detection (Variance of Laplacian) ──────────────────────────────
    # Higher value = sharper image. Values below threshold are flagged as blurry.
    "blur_threshold": 100.0,

    # ── 2. Brightness Check (Grayscale mean intensity: 0 to 255) ───────────────
    # Values below min are too dark; values above max are too bright.
    "min_brightness": 50.0,
    "max_brightness": 210.0,

    # ── 3. Underexposure Check (Low-intensity pixel distribution) ───────────────
    # Percentage of pixels with intensity < dark_pixel_threshold.
    "dark_pixel_threshold": 18,
    "max_dark_pixel_ratio": 0.35,  # Max 35% very dark pixels

    # ── 4. Overexposure Check (High-intensity pixel distribution) ──────────────
    # Percentage of pixels with intensity > bright_pixel_threshold.
    "bright_pixel_threshold": 240,
    "max_bright_pixel_ratio": 0.25,  # Max 25% blown-out white pixels

    # ── 5. Resolution Check ────────────────────────────────────────────────────
    # Minimum image dimensions required for reliable vehicle inspection.
    # Note: Images are not upscaled to artificially pass this check.
    "min_width": 640,
    "min_height": 480,

    # ── 6. Framing Check ───────────────────────────────────────────────────────
    # Evaluates vehicle presence, bounding box coverage, and guide alignment.
    # Minimum framing score (0.0 to 1.0) required to consider vehicle well-framed.
    "min_framing_score": 0.60,

    # ── 7. Contrast Check (Grayscale standard deviation) ───────────────────────
    # Low standard deviation indicates washed-out or flat lighting.
    "enable_contrast_check": True,
    "min_contrast": 25.0,
}
