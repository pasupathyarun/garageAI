"""
Image Quality Assessment (IQA) Calibration CLI & Test Suite
AI Car Garage - Phase 4

Usage:
  1. Calibration against a specific image:
     python tests/test_image_quality.py path/to/image.jpg [region]

  2. Running the full automated test suite (8 test cases):
     python tests/test_image_quality.py --test-all
     (or run without arguments)
"""

import os
import sys
import cv2
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.quality.quality_assessor import ImageQualityAssessor
from backend.quality.quality_config import QUALITY_CONFIG


def run_cli_calibration(image_path: str, region: str = "Front"):
    """Evaluates an image file and prints formatted metrics for threshold calibration."""
    if not os.path.exists(image_path):
        print(f"ERROR: Image file '{image_path}' not found.")
        sys.exit(1)

    image = cv2.imread(image_path)
    if image is None:
        print(f"ERROR: Could not decode image '{image_path}'.")
        sys.exit(1)

    h, w = image.shape[:2]
    assessor = ImageQualityAssessor()

    # Synthetic vehicle detection for standalone calibration (if real YOLO is not run in CLI)
    synthetic_detection = {
        "detected": True,
        "objects": [{
            "class": "car",
            "confidence": 0.92,
            "bbox": {
                "x1": int(0.15 * w),
                "y1": int(0.15 * h),
                "x2": int(0.85 * w),
                "y2": int(0.85 * h)
            },
            "center": {"x": int(w // 2), "y": int(h // 2)},
            "width": int(0.70 * w),
            "height": int(0.70 * h)
        }]
    }

    res = assessor.assess(image, synthetic_detection, region=region)
    metrics = res["metrics"]

    print("\n=======================================================")
    print("      AI CAR GARAGE — IMAGE QUALITY ASSESSMENT         ")
    print("=======================================================")
    print(f"Image:              {image_path}")
    print(f"Inspection Region:  {region}")
    print(f"Resolution:         {metrics['resolution']['width']} x {metrics['resolution']['height']} px")
    print(f"Blur score:         {metrics['blur_score']}  (Threshold: {QUALITY_CONFIG['blur_threshold']})")
    print(f"Brightness:         {metrics['brightness']}  (Range: {QUALITY_CONFIG['min_brightness']} - {QUALITY_CONFIG['max_brightness']})")
    print(f"Dark pixel ratio:   {metrics['dark_pixel_ratio'] * 100:.2f}%  (Max: {QUALITY_CONFIG['max_dark_pixel_ratio'] * 100}%)")
    print(f"Bright pixel ratio: {metrics['bright_pixel_ratio'] * 100:.2f}%  (Max: {QUALITY_CONFIG['max_bright_pixel_ratio'] * 100}%)")
    print(f"Framing score:      {metrics['framing_score']}  (Min: {QUALITY_CONFIG['min_framing_score']})")
    print(f"Contrast:           {metrics['contrast_score']}  (Min: {QUALITY_CONFIG['min_contrast']})")
    print("-------------------------------------------------------")
    print(f"Quality Score:      {res['quality_score']} / 100")
    print(f"Final result:       {res['quality']}")
    print(f"Accepted:           {res['accepted']}")
    print("-------------------------------------------------------")

    if res["issues"]:
        print("Issues:")
        for issue in res["issues"]:
            print(f"  ❌ {issue}")
    else:
        print("Issues:             None (All checks passed)")

    print(f"Recommendation:     {res['recommendation']}")
    print("=======================================================\n")


# ── Synthetic Generator Helpers for 8 Test Cases ───────────────────────────────

def create_sharp_image(w=1280, h=720) -> np.ndarray:
    """Generates a high-contrast sharp image with textures and patterns."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Background gradient
    for y in range(h):
        img[y, :, :] = int(90 + 50 * (y / h))
    # Add sharp geometric details and text
    cv2.rectangle(img, (int(0.2 * w), int(0.2 * h)), (int(0.8 * w), int(0.8 * h)), (200, 200, 200), -1)
    cv2.rectangle(img, (int(0.25 * w), int(0.25 * h)), (int(0.75 * w), int(0.75 * h)), (60, 60, 60), 4)
    cv2.putText(img, "VEHICLE INSPECTION TARGET", (int(0.3 * w), int(0.5 * h)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    # High frequency grid pattern for laplacian variance
    for x in range(0, w, 20):
        cv2.line(img, (x, 0), (x, h), (180, 180, 180), 1)
    for y in range(0, h, 20):
        cv2.line(img, (0, y), (w, y), (180, 180, 180), 1)
    return img


def create_blurry_image(base_img: np.ndarray) -> np.ndarray:
    """Applies heavy Gaussian blur."""
    return cv2.GaussianBlur(base_img, (51, 51), 25.0)


def create_dark_image(w=1280, h=720) -> np.ndarray:
    """Generates very dark underexposed image."""
    img = np.full((h, w, 3), 15, dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (400, 400), (25, 25, 25), -1)
    return img


def create_bright_image(w=1280, h=720) -> np.ndarray:
    """Generates very bright overexposed image."""
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (400, 400), (255, 255, 255), -1)
    return img


def create_low_res_image() -> np.ndarray:
    """Generates image below minimum resolution."""
    return np.full((320, 240, 3), 128, dtype=np.uint8)


def get_good_detection(w=1280, h=720) -> dict:
    return {
        "detected": True,
        "objects": [{
            "class": "car",
            "confidence": 0.95,
            "bbox": {"x1": int(0.20 * w), "y1": int(0.20 * h), "x2": int(0.80 * w), "y2": int(0.80 * h)},
            "center": {"x": int(0.50 * w), "y": int(0.50 * h)},
            "width": int(0.60 * w),
            "height": int(0.60 * h)
        }]
    }


def get_poor_framing_detection(w=1280, h=720) -> dict:
    """Vehicle detection near corner / tiny scale."""
    return {
        "detected": True,
        "objects": [{
            "class": "car",
            "confidence": 0.88,
            "bbox": {"x1": 10, "y1": 10, "x2": 150, "y2": 120},
            "center": {"x": 80, "y": 65},
            "width": 140,
            "height": 110
        }]
    }


def run_all_tests():
    """Runs the 8 mandatory Phase 4 test cases and reports results."""
    assessor = ImageQualityAssessor()
    sharp_img = create_sharp_image(1280, 720)
    good_det = get_good_detection(1280, 720)

    test_cases = [
        # 1. Sharp, properly exposed image → GOOD
        {
            "name": "1. Sharp, properly exposed image",
            "image": sharp_img,
            "detection": good_det,
            "expect_accepted": True,
            "expect_quality": "GOOD",
            "expected_issue": None
        },
        # 2. Blurry image → POOR
        {
            "name": "2. Blurry image",
            "image": create_blurry_image(sharp_img),
            "detection": good_det,
            "expect_accepted": False,
            "expect_quality": "POOR",
            "expected_issue": "Image is blurry"
        },
        # 3. Very dark image → POOR
        {
            "name": "3. Very dark image",
            "image": create_dark_image(),
            "detection": good_det,
            "expect_accepted": False,
            "expect_quality": "POOR",
            "expected_issue": "Image is too dark"
        },
        # 4. Very bright image → POOR
        {
            "name": "4. Very bright image",
            "image": create_bright_image(),
            "detection": good_det,
            "expect_accepted": False,
            "expect_quality": "POOR",
            "expected_issue": "Image is too bright"
        },
        # 5. Low-resolution image → POOR
        {
            "name": "5. Low-resolution image (240x320)",
            "image": create_low_res_image(),
            "detection": good_det,
            "expect_accepted": False,
            "expect_quality": "POOR",
            "expected_issue": "Image resolution is too low"
        },
        # 6. Poorly framed vehicle → POOR
        {
            "name": "6. Poorly framed vehicle",
            "image": sharp_img,
            "detection": get_poor_framing_detection(1280, 720),
            "expect_accepted": False,
            "expect_quality": "POOR",
            "expected_issue": "Vehicle is not properly framed"
        },
        # 7. Good image with acceptable framing → GOOD
        {
            "name": "7. Good image with acceptable framing",
            "image": sharp_img,
            "detection": good_det,
            "expect_accepted": True,
            "expect_quality": "GOOD",
            "expected_issue": None
        },
        # 8. Image with multiple problems (dark + blurry) → POOR with multiple issues
        {
            "name": "8. Image with multiple problems (Dark + Blurry + Low-res)",
            "image": create_blurry_image(create_low_res_image()),
            "detection": get_poor_framing_detection(240, 320),
            "expect_accepted": False,
            "expect_quality": "POOR",
            "expected_issue": "multiple"
        },
    ]

    print("\n=======================================================")
    print("      AI CAR GARAGE — PHASE 4 IQA UNIT TEST SUITE      ")
    print("=======================================================\n")

    passed_count = 0
    failed_count = 0

    for tc in test_cases:
        res = assessor.assess(tc["image"], tc["detection"], region="Front")

        acc_ok = (res["accepted"] == tc["expect_accepted"])
        qual_ok = (res["quality"] == tc["expect_quality"])

        issue_ok = True
        if tc["expected_issue"] == "multiple":
            issue_ok = len(res["issues"]) >= 2
        elif tc["expected_issue"] is not None:
            issue_ok = any(tc["expected_issue"].lower() in issue.lower() for issue in res["issues"])

        if acc_ok and qual_ok and issue_ok:
            passed_count += 1
            print(f"  ✅ PASS | {tc['name']}")
            print(f"           Result: {res['quality']} (Score: {res['quality_score']}/100), Issues: {res['issues']}")
        else:
            failed_count += 1
            print(f"  ❌ FAIL | {tc['name']}")
            print(f"           Expected accepted={tc['expect_accepted']}, got {res['accepted']}")
            print(f"           Expected quality={tc['expect_quality']}, got {res['quality']}")
            print(f"           Issues detected: {res['issues']}")
        print()

    print(f"Summary: {passed_count} passed, {failed_count} failed out of {len(test_cases)} tests.")
    print("=======================================================\n")
    return failed_count == 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] not in ["--test-all", "-t"]:
        img_path = sys.argv[1]
        region_arg = sys.argv[2] if len(sys.argv) > 2 else "Front"
        run_cli_calibration(img_path, region_arg)
    else:
        success = run_all_tests()
        sys.exit(0 if success else 1)
