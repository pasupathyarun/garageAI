"""
Image Quality Assessor (IQA) - AI Car Garage Phase 4

Performs rule-based quality evaluation using OpenCV and NumPy:
  1. Blur detection (Variance of Laplacian)
  2. Brightness check (Mean pixel intensity)
  3. Underexposure check (Low-intensity dark pixel ratio)
  4. Overexposure check (High-intensity bright pixel ratio)
  5. Resolution check (Image width/height vs minimums)
  6. Framing check (YOLO vehicle detection & target guide alignment)
  7. Contrast check (Grayscale standard deviation)

Pure analysis module — independent from UI and storage.
"""

import math
import cv2
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from backend.quality.quality_config import QUALITY_CONFIG
from backend.guidance.guide_config import get_guide_for_region


class ImageQualityAssessor:
    """
    Assesses image quality against configurable inspection standards.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = {**QUALITY_CONFIG, **(config or {})}

    # ── 1. Blur Detection ──────────────────────────────────────────────────────
    def check_blur(self, gray: np.ndarray) -> Dict[str, Any]:
        """
        Calculates sharpness score using the Variance of Laplacian method.
        Higher score = sharper image.
        """
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        thresh = float(self.config.get("blur_threshold", 100.0))
        passed = laplacian_var >= thresh

        return {
            "passed": passed,
            "score": round(laplacian_var, 2),
            "threshold": thresh,
            "message": "Sharpness acceptable" if passed else "Image is blurry",
            "issue": None if passed else "Image is blurry",
            "recommendation_hint": "Hold the camera steady" if not passed else None
        }

    # ── 2. Brightness Check ────────────────────────────────────────────────────
    def check_brightness(self, gray: np.ndarray) -> Dict[str, Any]:
        """
        Calculates mean pixel intensity (0-255).
        """
        mean_val = float(gray.mean())
        min_b = float(self.config.get("min_brightness", 50.0))
        max_b = float(self.config.get("max_brightness", 210.0))

        if mean_val < min_b:
            passed = False
            msg = "Image is too dark"
            issue = "Image is too dark"
            hint = "Move to a better-lit area or turn on lights"
        elif mean_val > max_b:
            passed = False
            msg = "Image is too bright"
            issue = "Image is too bright"
            hint = "Avoid direct glare or reduce exposure"
        else:
            passed = True
            msg = "Brightness acceptable"
            issue = None
            hint = None

        return {
            "passed": passed,
            "score": round(mean_val, 2),
            "min_threshold": min_b,
            "max_threshold": max_b,
            "message": msg,
            "issue": issue,
            "recommendation_hint": hint
        }

    # ── 3. Underexposure Check ─────────────────────────────────────────────────
    def check_underexposure(self, gray: np.ndarray) -> Dict[str, Any]:
        """
        Calculates percentage of pixels below the dark pixel threshold.
        """
        dark_thresh = int(self.config.get("dark_pixel_threshold", 18))
        max_ratio = float(self.config.get("max_dark_pixel_ratio", 0.35))

        total_pixels = gray.size
        dark_pixels = int(np.count_nonzero(gray < dark_thresh))
        ratio = float(dark_pixels / max(1, total_pixels))
        passed = ratio <= max_ratio

        return {
            "passed": passed,
            "ratio": round(ratio, 4),
            "max_ratio": max_ratio,
            "message": "Exposure shadows acceptable" if passed else "Image contains too much dark/underexposed area",
            "issue": None if passed else "Image contains too much dark/underexposed area",
            "recommendation_hint": "Improve lighting in shadow regions" if not passed else None
        }

    # ── 4. Overexposure Check ──────────────────────────────────────────────────
    def check_overexposure(self, gray: np.ndarray) -> Dict[str, Any]:
        """
        Calculates percentage of pixels above the bright pixel threshold.
        """
        bright_thresh = int(self.config.get("bright_pixel_threshold", 240))
        max_ratio = float(self.config.get("max_bright_pixel_ratio", 0.25))

        total_pixels = gray.size
        bright_pixels = int(np.count_nonzero(gray > bright_thresh))
        ratio = float(bright_pixels / max(1, total_pixels))
        passed = ratio <= max_ratio

        return {
            "passed": passed,
            "ratio": round(ratio, 4),
            "max_ratio": max_ratio,
            "message": "Exposure highlights acceptable" if passed else "Image contains too much overexposure",
            "issue": None if passed else "Image contains too much overexposure",
            "recommendation_hint": "Angle camera away from harsh reflections" if not passed else None
        }

    # ── 5. Resolution Check ────────────────────────────────────────────────────
    def check_resolution(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Validates image dimensions against minimum width and height.
        """
        h, w = image.shape[:2]
        min_w = int(self.config.get("min_width", 640))
        min_h = int(self.config.get("min_height", 480))

        passed = (w >= min_w) and (h >= min_h)

        return {
            "passed": passed,
            "width": w,
            "height": h,
            "min_width": min_w,
            "min_height": min_h,
            "message": f"Resolution ({w}x{h}) acceptable" if passed else "Image resolution is too low",
            "issue": None if passed else "Image resolution is too low",
            "recommendation_hint": f"Ensure camera resolution is at least {min_w}x{min_h}" if not passed else None
        }

    # ── 6. Framing Check ───────────────────────────────────────────────────────
    def check_framing(self,
                      detection_data: Optional[Dict[str, Any]],
                      frame_w: int,
                      frame_h: int,
                      region: str = "Front") -> Dict[str, Any]:
        """
        Evaluates vehicle position and scale using Phase 3 YOLO detection
        and region guide target geometry.
        """
        min_score = float(self.config.get("min_framing_score", 0.60))

        # No detection available or no vehicle found
        if not detection_data or not detection_data.get("detected") or not detection_data.get("objects"):
            return {
                "passed": False,
                "score": 0.0,
                "min_score": min_score,
                "message": "Vehicle is not detected in frame",
                "issue": "Vehicle is not properly framed",
                "recommendation_hint": "Reposition the camera toward the vehicle and capture again"
            }

        # Select highest-confidence vehicle detection
        best = max(detection_data["objects"], key=lambda o: o["confidence"])
        bbox = best["bbox"]
        v_cx, v_cy = best["center"]["x"], best["center"]["y"]
        v_w, v_h = best["width"], best["height"]
        v_area = max(1.0, float(v_w * v_h))

        # Target guide geometry
        guide = get_guide_for_region(region)
        t_cx = guide["target_cx"] * frame_w
        t_cy = guide["target_cy"] * frame_h
        t_w = guide["target_w"] * frame_w
        t_h = guide["target_h"] * frame_h
        t_area = max(1.0, float(t_w * t_h))

        # 1. Alignment score (distance between vehicle center and target center)
        max_dist = math.sqrt(frame_w ** 2 + frame_h ** 2) * 0.30
        center_dist = math.sqrt((v_cx - t_cx) ** 2 + (v_cy - t_cy) ** 2)
        align_score = max(0.0, min(1.0, 1.0 - (center_dist / max(1.0, max_dist))))

        # 2. Overlap / Scale score
        inter_x1 = max(bbox["x1"], t_cx - t_w / 2)
        inter_y1 = max(bbox["y1"], t_cy - t_h / 2)
        inter_x2 = min(bbox["x2"], t_cx + t_w / 2)
        inter_y2 = min(bbox["y2"], t_cy + t_h / 2)

        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        # Coverage score
        overlap_score = min(1.0, inter_area / min(v_area, t_area))

        # Composite framing score (0.0 to 1.0)
        framing_score = round(float(0.45 * align_score + 0.55 * overlap_score), 2)
        passed = framing_score >= min_score

        return {
            "passed": passed,
            "score": framing_score,
            "min_score": min_score,
            "vehicle_bbox_area": round(v_area, 1),
            "target_area": round(t_area, 1),
            "confidence": round(best["confidence"], 2),
            "message": "Vehicle framing is acceptable" if passed else "Vehicle is not properly framed",
            "issue": None if passed else "Vehicle is not properly framed",
            "recommendation_hint": "Reposition the vehicle inside the guide and capture again" if not passed else None
        }

    # ── 7. Contrast Check ──────────────────────────────────────────────────────
    def check_contrast(self, gray: np.ndarray) -> Dict[str, Any]:
        """
        Calculates standard deviation of grayscale intensities.
        """
        if not self.config.get("enable_contrast_check", True):
            return {
                "passed": True,
                "score": 0.0,
                "message": "Contrast check disabled",
                "issue": None,
                "recommendation_hint": None
            }

        std_val = float(gray.std())
        min_contrast = float(self.config.get("min_contrast", 25.0))
        passed = std_val >= min_contrast

        return {
            "passed": passed,
            "score": round(std_val, 2),
            "min_threshold": min_contrast,
            "message": "Contrast acceptable" if passed else "Image contrast is too low",
            "issue": None if passed else "Image contrast is too low",
            "recommendation_hint": "Ensure adequate lighting contrast" if not passed else None
        }

    # ── Comprehensive Assessment Entry Point ───────────────────────────────────
    def assess(self,
               image: np.ndarray,
               detection_data: Optional[Dict[str, Any]] = None,
               region: str = "Front") -> Dict[str, Any]:
        """
        Runs all image quality checks and aggregates the results into a structured decision.

        Args:
            image: BGR format image (numpy.ndarray from cv2.imdecode or cv2.imread).
            detection_data: Phase 2/3 detection dictionary (optional, used for framing check).
            region: Vehicle inspection region name (e.g. "Right Front Door", "Front").

        Returns:
            Structured dictionary matching Phase 4 specifications.
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return {
                "accepted": False,
                "quality": "POOR",
                "quality_score": 0,
                "metrics": {
                    "blur_score": 0.0,
                    "brightness": 0.0,
                    "dark_pixel_ratio": 1.0,
                    "bright_pixel_ratio": 0.0,
                    "resolution": {"width": 0, "height": 0},
                    "framing_score": 0.0,
                    "contrast_score": 0.0
                },
                "issues": ["Invalid or corrupted image data"],
                "recommendation": "Check camera stream and capture again.",
                "checks": {}
            }

        # Convert to Grayscale for metrics
        if len(image.shape) == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif len(image.shape) == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

        frame_h, frame_w = image.shape[:2]

        # 1. Run all individual checks
        blur_res       = self.check_blur(gray)
        brightness_res = self.check_brightness(gray)
        under_res      = self.check_underexposure(gray)
        over_res       = self.check_overexposure(gray)
        res_res        = self.check_resolution(image)
        framing_res    = self.check_framing(detection_data, frame_w, frame_h, region)
        contrast_res   = self.check_contrast(gray)

        all_checks = {
            "blur": blur_res,
            "brightness": brightness_res,
            "underexposure": under_res,
            "overexposure": over_res,
            "resolution": res_res,
            "framing": framing_res,
            "contrast": contrast_res,
        }

        # 2. Gather all detected issues & recommendation hints
        issues: List[str] = []
        hints: List[str] = []

        for check_name, res in all_checks.items():
            if not res["passed"]:
                if res.get("issue"):
                    issues.append(res["issue"])
                if res.get("recommendation_hint") and res["recommendation_hint"] not in hints:
                    hints.append(res["recommendation_hint"])

        # 3. Acceptance decision
        accepted = (len(issues) == 0)
        quality_str = "GOOD" if accepted else "POOR"

        # 4. Calculate overall quality score (0 to 100)
        quality_score = self._compute_quality_score(all_checks, accepted)

        # 5. Synthesize clean recommendation
        if accepted:
            recommendation = "Image quality acceptable"
        else:
            if hints:
                recommendation = ", ".join(hints) + "."
            else:
                recommendation = "Please retake the photo following the alignment guide."

        return {
            "accepted": accepted,
            "quality": quality_str,
            "quality_score": quality_score,
            "metrics": {
                "blur_score": blur_res["score"],
                "brightness": brightness_res["score"],
                "dark_pixel_ratio": under_res["ratio"],
                "bright_pixel_ratio": over_res["ratio"],
                "resolution": {
                    "width": res_res["width"],
                    "height": res_res["height"]
                },
                "framing_score": framing_res["score"],
                "contrast_score": contrast_res["score"]
            },
            "issues": issues,
            "recommendation": recommendation,
            "checks": {
                "blur": {
                    "passed": blur_res["passed"],
                    "score": blur_res["score"],
                    "message": blur_res["message"]
                },
                "brightness": {
                    "passed": brightness_res["passed"],
                    "score": brightness_res["score"],
                    "message": brightness_res["message"]
                },
                "underexposure": {
                    "passed": under_res["passed"],
                    "ratio": under_res["ratio"],
                    "message": under_res["message"]
                },
                "overexposure": {
                    "passed": over_res["passed"],
                    "ratio": over_res["ratio"],
                    "message": over_res["message"]
                },
                "resolution": {
                    "passed": res_res["passed"],
                    "width": res_res["width"],
                    "height": res_res["height"],
                    "message": res_res["message"]
                },
                "framing": {
                    "passed": framing_res["passed"],
                    "score": framing_res["score"],
                    "message": framing_res["message"]
                },
                "contrast": {
                    "passed": contrast_res["passed"],
                    "score": contrast_res["score"],
                    "message": contrast_res["message"]
                },
            }
        }

    def _compute_quality_score(self, checks: Dict[str, Any], accepted: bool) -> int:
        """
        Computes a normalized 0-100 quality score.
        If accepted: 80 - 100 based on metrics.
        If rejected: deducted proportionally to failed checks.
        """
        if accepted:
            # Score base 85 + bonuses for sharpness, ideal brightness, framing
            blur_norm = min(1.0, checks["blur"]["score"] / 300.0)
            bright_norm = 1.0 - abs(checks["brightness"]["score"] - 128.0) / 128.0
            framing_norm = checks["framing"]["score"]
            contrast_norm = min(1.0, checks["contrast"]["score"] / 70.0)

            score = 80 + 5 * blur_norm + 5 * bright_norm + 5 * framing_norm + 5 * contrast_norm
            return int(round(min(100, max(80, score))))
        else:
            base = 75
            deductions = 0
            if not checks["blur"]["passed"]:
                blur_deficit = max(0.0, 1.0 - (checks["blur"]["score"] / max(1.0, checks["blur"]["threshold"])))
                deductions += 25 * blur_deficit + 10
            if not checks["brightness"]["passed"]:
                deductions += 20
            if not checks["underexposure"]["passed"]:
                deductions += 15
            if not checks["overexposure"]["passed"]:
                deductions += 15
            if not checks["resolution"]["passed"]:
                deductions += 25
            if not checks["framing"]["passed"]:
                deductions += 25
            if not checks["contrast"]["passed"]:
                deductions += 10

            score = max(10, base - deductions)
            return int(round(score))
