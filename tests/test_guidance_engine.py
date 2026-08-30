"""
Unit tests for the Phase 3 Guidance Engine.
Uses synthetic bounding boxes — no camera, no YOLO required.

Run with:
    python3 tests/test_guidance_engine.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.guidance.guidance_engine import get_guidance_state

FRAME_W, FRAME_H = 1280, 720
REGION = "Front"

# Helper: build a minimal detection_data dict from a bbox
def make_detection(x1, y1, x2, y2, conf=0.90):
    w = x2 - x1
    h = y2 - y1
    return {
        "detected": True,
        "objects": [{
            "class": "car",
            "confidence": conf,
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "center": {"x": x1 + w // 2, "y": y1 + h // 2},
            "width": w,
            "height": h,
        }]
    }

NO_VEHICLE = {"detected": False, "objects": []}

TESTS = [
    # ── 1. Centred, correct size → POSITION CORRECT ────────────────────────────
    {
        "name": "1. Centred + correct size → POSITION CORRECT",
        "detection": make_detection(
            x1=int(0.50 * FRAME_W - 0.35 * FRAME_W),
            y1=int(0.52 * FRAME_H - 0.26 * FRAME_H),
            x2=int(0.50 * FRAME_W + 0.35 * FRAME_W),
            y2=int(0.52 * FRAME_H + 0.26 * FRAME_H),
        ),
        "expect_instruction_contains": "POSITION CORRECT",
        "expect_capture_ready": True,
    },
    # ── 2. Too far left → MOVE CAMERA RIGHT ───────────────────────────────────
    {
        "name": "2. Too far left → MOVE CAMERA RIGHT",
        "detection": make_detection(50, 260, 460, 540),   # vehicle on left edge
        "expect_instruction_contains": "RIGHT",
        "expect_capture_ready": False,
    },
    # ── 3. Too far right → MOVE CAMERA LEFT ───────────────────────────────────
    {
        "name": "3. Too far right → MOVE CAMERA LEFT",
        "detection": make_detection(820, 260, 1230, 540),  # vehicle on right edge
        "expect_instruction_contains": "LEFT",
        "expect_capture_ready": False,
    },
    # ── 4. Too high → MOVE CAMERA DOWN ────────────────────────────────────────
    {
        "name": "4. Too high → MOVE CAMERA DOWN",
        "detection": make_detection(390, 10, 890, 200),    # vehicle at top
        "expect_instruction_contains": "DOWN",
        "expect_capture_ready": False,
    },
    # ── 5. Too low → MOVE CAMERA UP ───────────────────────────────────────────
    {
        "name": "5. Too low → MOVE CAMERA UP",
        "detection": make_detection(390, 560, 890, 710),   # vehicle at bottom
        "expect_instruction_contains": "UP",
        "expect_capture_ready": False,
    },
    # ── 6. Too small (far away) → MOVE CLOSER ─────────────────────────────────
    {
        "name": "6. Too small → MOVE CLOSER",
        "detection": make_detection(580, 330, 700, 390),   # tiny bbox in centre
        "expect_instruction_contains": "CLOSER",
        "expect_capture_ready": False,
    },
    # ── 7. Too large (too close) → MOVE FARTHER ───────────────────────────────
    {
        "name": "7. Too large → MOVE FARTHER",
        "detection": make_detection(0, 0, FRAME_W, FRAME_H),  # fills entire frame
        "expect_instruction_contains": "FARTHER",
        "expect_capture_ready": False,
    },
    # ── 8. No vehicle → SEARCHING ─────────────────────────────────────────────
    {
        "name": "8. No vehicle → SEARCHING FOR VEHICLE",
        "detection": NO_VEHICLE,
        "expect_instruction_contains": "SEARCHING",
        "expect_capture_ready": False,
    },
    # ── 9. All correct → capture_ready True ───────────────────────────────────
    {
        "name": "9. All correct → capture_ready = True",
        "detection": make_detection(
            x1=int(0.50 * FRAME_W - 0.35 * FRAME_W),
            y1=int(0.52 * FRAME_H - 0.26 * FRAME_H),
            x2=int(0.50 * FRAME_W + 0.35 * FRAME_W),
            y2=int(0.52 * FRAME_H + 0.26 * FRAME_H),
        ),
        "expect_instruction_contains": "POSITION CORRECT",
        "expect_capture_ready": True,
    },
]


def run_tests():
    passed = 0
    failed = 0
    for t in TESTS:
        result = get_guidance_state(t["detection"], FRAME_W, FRAME_H, REGION)
        instr  = result["instruction"]
        cap_ok = result["capture_ready"]

        ok_instr = t["expect_instruction_contains"].upper() in instr.upper()
        ok_cap   = cap_ok == t["expect_capture_ready"]

        if ok_instr and ok_cap:
            print(f"  ✅  PASS  |  {t['name']}")
            print(f"            instruction='{instr}'  capture_ready={cap_ok}")
            passed += 1
        else:
            print(f"  ❌  FAIL  |  {t['name']}")
            if not ok_instr:
                print(f"            Expected '{t['expect_instruction_contains']}' in instruction")
                print(f"            Got: '{instr}'")
            if not ok_cap:
                print(f"            Expected capture_ready={t['expect_capture_ready']}, got {cap_ok}")
            failed += 1
        print()

    print(f"Results: {passed} passed, {failed} failed out of {len(TESTS)} tests")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    print("\n=== AI Car Garage — Guidance Engine Unit Tests ===\n")
    run_tests()
