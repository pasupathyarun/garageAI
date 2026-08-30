"""
Guidance Engine - AI Car Garage Phase 3

Pure logic module — no UI code, no camera access, no YOLO.
Receives a detection dict and frame dimensions, returns structured guidance.
"""

from backend.guidance.guide_config import get_guide_for_region, RECOMMENDED_ANGLES

# ── Sub-state labels ───────────────────────────────────────────────────────────
H_LEFT    = "TOO_LEFT"
H_RIGHT   = "TOO_RIGHT"
H_ALIGNED = "ALIGNED"

V_HIGH    = "TOO_HIGH"
V_LOW     = "TOO_LOW"
V_ALIGNED = "ALIGNED"

S_FAR     = "TOO_FAR"
S_CLOSE   = "TOO_CLOSE"
S_OK      = "CORRECT"

OVERALL_SEARCHING = "SEARCHING"
OVERALL_POSITION  = "POSITIONING"
OVERALL_CORRECT   = "POSITION_CORRECT"


# ── Individual sub-calculators ─────────────────────────────────────────────────

def calculate_horizontal_guidance(vehicle_cx: float,
                                  target_cx: float,
                                  tolerance: float) -> str:
    """
    Returns H_LEFT, H_RIGHT, or H_ALIGNED.

    vehicle_cx and target_cx are pixel coordinates.
    tolerance is a pixel distance.
    """
    delta = vehicle_cx - target_cx
    if delta < -tolerance:
        return H_LEFT      # vehicle is to the left → instruct user to move camera right
    if delta > tolerance:
        return H_RIGHT     # vehicle is to the right → instruct user to move camera left
    return H_ALIGNED


def calculate_vertical_guidance(vehicle_cy: float,
                                target_cy: float,
                                tolerance: float) -> str:
    """Returns V_HIGH, V_LOW, or V_ALIGNED."""
    delta = vehicle_cy - target_cy
    if delta < -tolerance:
        return V_HIGH      # vehicle is above target → move camera down
    if delta > tolerance:
        return V_LOW       # vehicle is below target → move camera up
    return V_ALIGNED


def calculate_distance_guidance(vehicle_area: float,
                                target_area: float,
                                scale_min: float,
                                scale_max: float) -> str:
    """
    Returns S_FAR, S_CLOSE, or S_OK.
    Compares vehicle_area / target_area against thresholds.
    """
    if target_area <= 0:
        return S_FAR
    ratio = vehicle_area / target_area
    if ratio < scale_min:
        return S_FAR
    if ratio > scale_max:
        return S_CLOSE
    return S_OK


def get_primary_instruction(h_state: str,
                            v_state: str,
                            scale_state: str) -> tuple[str, str]:
    """
    Applies priority ordering and returns (overall_state, instruction_text).

    Priority:
      1. Horizontal misalignment
      2. Vertical misalignment
      3. Scale (distance) issue
      4. All correct
    """
    if h_state == H_LEFT:
        return OVERALL_POSITION, "MOVE CAMERA RIGHT →"
    if h_state == H_RIGHT:
        return OVERALL_POSITION, "← MOVE CAMERA LEFT"
    if v_state == V_HIGH:
        return OVERALL_POSITION, "↓ MOVE CAMERA DOWN"
    if v_state == V_LOW:
        return OVERALL_POSITION, "↑ MOVE CAMERA UP"
    if scale_state == S_FAR:
        return OVERALL_POSITION, "↑ MOVE CLOSER"
    if scale_state == S_CLOSE:
        return OVERALL_POSITION, "↓ MOVE FARTHER"
    return OVERALL_CORRECT, "✓ POSITION CORRECT"


# ── Top-level entry point ──────────────────────────────────────────────────────

def get_guidance_state(detection_data: dict,
                       frame_w: int,
                       frame_h: int,
                       region: str = "Front") -> dict:
    """
    Main entry point called by the FastAPI /api/guide endpoint.

    Args:
        detection_data: output of YOLODetector.get_detection_data()
        frame_w / frame_h: dimensions of the source frame in pixels
        region: selected inspection region name (e.g. "Right Front Door")

    Returns a structured guidance dict ready to be serialised as JSON.
    """
    guide = get_guide_for_region(region)
    recommended_angle = RECOMMENDED_ANGLES.get(region, 90)

    # ── Target guide pixel geometry ────────────────────────────────────────────
    target_cx_px = guide["target_cx"] * frame_w
    target_cy_px = guide["target_cy"] * frame_h
    target_w_px  = guide["target_w"]  * frame_w
    target_h_px  = guide["target_h"]  * frame_h
    target_area  = target_w_px * target_h_px

    tol_x = guide["center_tolerance"] * frame_w
    tol_y = guide["center_tolerance"] * frame_h

    # ── Base response shape ────────────────────────────────────────────────────
    base = {
        "vehicle_detected": False,
        "confidence": 0.0,
        "vehicle_bbox": None,
        "vehicle_center": None,
        "target_center":  {"x": round(target_cx_px), "y": round(target_cy_px)},
        "target_box": {
            "x": round(target_cx_px - target_w_px / 2),
            "y": round(target_cy_px - target_h_px / 2),
            "w": round(target_w_px),
            "h": round(target_h_px),
        },
        "horizontal": H_ALIGNED,
        "vertical":   V_ALIGNED,
        "scale":      S_FAR,
        "distance_label": "TOO FAR",
        "overall_state":  OVERALL_SEARCHING,
        "instruction":    "SEARCHING FOR VEHICLE...",
        "capture_ready":  False,
        "recommended_angle": recommended_angle,
    }

    # ── No detection ───────────────────────────────────────────────────────────
    if not detection_data.get("detected") or not detection_data.get("objects"):
        return base

    # ── Pick highest-confidence object ────────────────────────────────────────
    best = max(detection_data["objects"], key=lambda o: o["confidence"])

    if best["confidence"] < guide["min_confidence"]:
        return base

    bbox   = best["bbox"]
    v_cx   = best["center"]["x"]
    v_cy   = best["center"]["y"]
    v_w    = best["width"]
    v_h    = best["height"]
    v_area = v_w * v_h

    # ── Sub-guidance ───────────────────────────────────────────────────────────
    h_state     = calculate_horizontal_guidance(v_cx, target_cx_px, tol_x)
    v_state     = calculate_vertical_guidance(v_cy, target_cy_px, tol_y)
    scale_state = calculate_distance_guidance(v_area, target_area,
                                              guide["scale_min"],
                                              guide["scale_max"])

    overall_state, instruction = get_primary_instruction(h_state, v_state, scale_state)
    capture_ready = (overall_state == OVERALL_CORRECT)

    distance_label_map = {S_FAR: "TOO FAR", S_CLOSE: "TOO CLOSE", S_OK: "CORRECT"}

    return {
        "vehicle_detected": True,
        "confidence": round(best["confidence"], 2),
        "vehicle_bbox":   bbox,
        "vehicle_center": {"x": v_cx, "y": v_cy},
        "target_center":  {"x": round(target_cx_px), "y": round(target_cy_px)},
        "target_box": {
            "x": round(target_cx_px - target_w_px / 2),
            "y": round(target_cy_px - target_h_px / 2),
            "w": round(target_w_px),
            "h": round(target_h_px),
        },
        "horizontal":     h_state,
        "vertical":       v_state,
        "scale":          scale_state,
        "distance_label": distance_label_map[scale_state],
        "overall_state":  overall_state,
        "instruction":    instruction,
        "capture_ready":  capture_ready,
        "recommended_angle": recommended_angle,
    }


# ── Convenience class wrapper (importable from tests / other modules) ──────────
class GuidanceEngine:
    """Thin wrapper around the module-level functions for easy instantiation."""

    def analyse(self,
                detection_data: dict,
                frame_w: int,
                frame_h: int,
                region: str = "Front") -> dict:
        return get_guidance_state(detection_data, frame_w, frame_h, region)
