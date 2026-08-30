"""
Unit Test Suite for Phase 5: Inspection Session and Vehicle Identification.
Tests domain models, session manager, ID generation, status lifecycle,
image attachment, quality integration, and API router.

Run with:
    python3 tests/test_inspection_session.py
"""

import os
import sys
import shutil
import tempfile
import unittest
import numpy as np
import cv2
from datetime import datetime

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.inspection.models import (
    InspectionStatus,
    CORE_INSPECTION_REGIONS,
    INSPECTION_REGIONS,
    ImageRecord,
    InspectionSession,
    normalize_region_slug,
    get_region_display_name,
)
from backend.inspection.session_manager import InspectionSessionManager
from fastapi.testclient import TestClient
from backend.main import app


class TestInspectionSession(unittest.TestCase):

    def setUp(self):
        # Create a temporary directory for test storage
        self.test_dir = tempfile.mkdtemp(prefix="test_garage_inspections_")
        self.manager = InspectionSessionManager(base_data_dir=self.test_dir)
        self.client = TestClient(app)

    def tearDown(self):
        # Clean up temporary directory
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    # ── Test 1: Inspection Creation & Initial State ────────────────────────────
    def test_01_inspection_creation(self):
        session = self.manager.create_inspection(
            vehicle_class="car",
            notes="Initial test inspection"
        )
        self.assertIsNotNone(session)
        self.assertTrue(session.inspection_id.startswith("INS-"))
        self.assertTrue(session.vehicle_id.startswith("VEH-"))
        self.assertEqual(session.status, InspectionStatus.CREATED)
        self.assertEqual(session.completed_regions, [])
        self.assertEqual(session.images, [])
        self.assertIsNone(session.number_plate)  # null for Phase 5

        # Check session directory and file exist
        session_dir = os.path.join(self.test_dir, session.inspection_id)
        self.assertTrue(os.path.exists(session_dir))
        self.assertTrue(os.path.exists(os.path.join(session_dir, "session.json")))

    # ── Test 2: Unique Inspection IDs (INS-YYYYMMDD-XXXX) ──────────────────────
    def test_02_unique_inspection_ids(self):
        date_str = datetime.now().strftime("%Y%m%d")
        id1 = self.manager.generate_inspection_id()
        self.assertEqual(id1, f"INS-{date_str}-0001")

        s1 = self.manager.create_inspection()
        id2 = self.manager.generate_inspection_id()
        self.assertEqual(id2, f"INS-{date_str}-0002")

        s2 = self.manager.create_inspection()
        self.assertNotEqual(s1.inspection_id, s2.inspection_id)
        self.assertEqual(s2.inspection_id, f"INS-{date_str}-0002")

    # ── Test 3: Vehicle ID Generation (VEH-XXXX) ──────────────────────────────
    def test_03_vehicle_id_generation(self):
        v1 = self.manager.generate_vehicle_id()
        self.assertEqual(v1, "VEH-0001")

        s1 = self.manager.create_inspection()
        self.assertEqual(s1.vehicle_id, "VEH-0001")

        s2 = self.manager.create_inspection()
        self.assertEqual(s2.vehicle_id, "VEH-0002")

    # ── Test 4: Status Transitions ────────────────────────────────────────────
    def test_04_status_transitions(self):
        session = self.manager.create_inspection()
        self.assertEqual(session.status, InspectionStatus.CREATED)

        # Transition to POSITIONING
        session = self.manager.update_status(session.inspection_id, InspectionStatus.POSITIONING)
        self.assertEqual(session.status, InspectionStatus.POSITIONING)

        # Transition to CAPTURING
        session = self.manager.update_status(session.inspection_id, InspectionStatus.CAPTURING)
        self.assertEqual(session.status, InspectionStatus.CAPTURING)

        # Transition to COMPLETED
        session = self.manager.update_status(session.inspection_id, InspectionStatus.COMPLETED)
        self.assertEqual(session.status, InspectionStatus.COMPLETED)

    # ── Test 5: Region Selection & Directory Creation ─────────────────────────
    def test_05_region_selection(self):
        session = self.manager.create_inspection()
        self.assertIsNone(session.current_region)

        # Select 'Front'
        updated = self.manager.set_current_region(session.inspection_id, "Front")
        self.assertEqual(updated.current_region, "front")
        self.assertEqual(updated.status, InspectionStatus.POSITIONING)

        # Verify region folder created
        region_dir = os.path.join(self.test_dir, session.inspection_id, "front")
        self.assertTrue(os.path.exists(region_dir))

        # Select 'Left Front Door'
        updated = self.manager.set_current_region(session.inspection_id, "Left Front Door")
        self.assertEqual(updated.current_region, "left_front_door")
        door_dir = os.path.join(self.test_dir, session.inspection_id, "left_front_door")
        self.assertTrue(os.path.exists(door_dir))

    # ── Test 6: Image Attachment with Quality Metrics ─────────────────────────
    def test_06_image_attachment(self):
        session = self.manager.create_inspection()
        img_rec = ImageRecord(
            image_id="IMG-001",
            inspection_id=session.inspection_id,
            vehicle_id=session.vehicle_id,
            region="front",
            file_path=f"/data/inspections/{session.inspection_id}/front/front_sample.jpg",
            metadata_path=f"/data/inspections/{session.inspection_id}/front/front_sample_meta.json",
            quality_score=95,
            quality_accepted=True,
            width=1280,
            height=720,
            blur_score=240.5,
            brightness_score=115.0,
            contrast_score=55.2,
            framing_score=0.88,
        )

        updated = self.manager.attach_image(session.inspection_id, img_rec)
        self.assertEqual(len(updated.images), 1)
        self.assertEqual(updated.images[0].quality_score, 95)
        self.assertIn("front", updated.completed_regions)
        self.assertEqual(updated.status, InspectionStatus.ACCEPTED)

    # ── Test 7: Accepted Quality Result Flow ──────────────────────────────────
    def test_07_accepted_quality_flow(self):
        session = self.manager.create_inspection()
        self.manager.set_current_region(session.inspection_id, "bonnet")

        good_img = ImageRecord(
            image_id="IMG-BONNET-01",
            inspection_id=session.inspection_id,
            vehicle_id=session.vehicle_id,
            region="bonnet",
            file_path="dummy.jpg",
            metadata_path="dummy.json",
            quality_score=92,
            quality_accepted=True,
            width=1920,
            height=1080,
            blur_score=180.0,
            brightness_score=120.0,
            contrast_score=50.0,
            framing_score=0.90,
        )

        updated = self.manager.attach_image(session.inspection_id, good_img)
        self.assertEqual(updated.status, InspectionStatus.ACCEPTED)
        self.assertIn("bonnet", updated.completed_regions)

    # ── Test 8: Rejected Quality Result Flow ──────────────────────────────────
    def test_08_rejected_quality_flow(self):
        session = self.manager.create_inspection()
        self.manager.set_current_region(session.inspection_id, "bonnet")

        bad_img = ImageRecord(
            image_id="IMG-BONNET-02",
            inspection_id=session.inspection_id,
            vehicle_id=session.vehicle_id,
            region="bonnet",
            file_path="dummy.jpg",
            metadata_path="dummy.json",
            quality_score=35,
            quality_accepted=False,
            width=640,
            height=480,
            blur_score=20.0,  # very blurry
            brightness_score=30.0,
            contrast_score=15.0,
            framing_score=0.10,
        )

        updated = self.manager.attach_image(session.inspection_id, bad_img)
        self.assertEqual(updated.status, InspectionStatus.RETAKE)
        # Should NOT mark region completed
        self.assertNotIn("bonnet", updated.completed_regions)

    # ── Test 9: Inspection Completion (Full Coverage) ─────────────────────────
    def test_09_inspection_completion_full(self):
        session = self.manager.create_inspection()

        # Complete all 4 core regions
        for r in CORE_INSPECTION_REGIONS:
            img = ImageRecord(
                image_id=f"IMG-{r}",
                inspection_id=session.inspection_id,
                vehicle_id=session.vehicle_id,
                region=r,
                file_path=f"path/{r}.jpg",
                metadata_path=f"path/{r}.json",
                quality_score=90,
                quality_accepted=True,
                width=1280,
                height=720,
                blur_score=200.0,
                brightness_score=110.0,
                contrast_score=50.0,
                framing_score=0.85,
            )
            self.manager.attach_image(session.inspection_id, img)

        summary = self.manager.complete_inspection(session.inspection_id)
        self.assertIsNotNone(summary)
        self.assertEqual(summary["status"], "COMPLETED")
        self.assertTrue(summary["is_fully_completed"])
        self.assertEqual(summary["missing_regions"], [])
        self.assertEqual(len(summary["completed_regions"]), 4)

    # ── Test 10: Inspection Completion (Missing Regions Reported) ─────────────
    def test_10_inspection_completion_missing_regions(self):
        session = self.manager.create_inspection()

        # Complete only 'front'
        img = ImageRecord(
            image_id="IMG-FRONT",
            inspection_id=session.inspection_id,
            vehicle_id=session.vehicle_id,
            region="front",
            file_path="path/front.jpg",
            metadata_path="path/front.json",
            quality_score=90,
            quality_accepted=True,
            width=1280,
            height=720,
            blur_score=200.0,
            brightness_score=110.0,
            contrast_score=50.0,
            framing_score=0.85,
        )
        self.manager.attach_image(session.inspection_id, img)

        summary = self.manager.complete_inspection(session.inspection_id)
        self.assertEqual(summary["status"], "COMPLETED")
        self.assertFalse(summary["is_fully_completed"])
        self.assertIn("bonnet", summary["missing_regions"])
        self.assertIn("left_front_door", summary["missing_regions"])
        self.assertIn("right_front_door", summary["missing_regions"])
        self.assertEqual(len(summary["missing_regions"]), 3)

    # ── Test 11: JSON Filesystem Persistence ──────────────────────────────────
    def test_11_json_persistence(self):
        session = self.manager.create_inspection(notes="Persistent storage test")
        session_file = self.manager.get_session_file_path(session.inspection_id)
        self.assertTrue(os.path.exists(session_file))

        # Re-instantiate manager pointing to same base directory
        new_manager = InspectionSessionManager(base_data_dir=self.test_dir)
        loaded_session = new_manager.get_inspection(session.inspection_id)

        self.assertIsNotNone(loaded_session)
        self.assertEqual(loaded_session.inspection_id, session.inspection_id)
        self.assertEqual(loaded_session.vehicle_id, session.vehicle_id)
        self.assertEqual(loaded_session.notes, "Persistent storage test")

    # ── Test 12: List Inspections & Image Retrieval ───────────────────────────
    def test_12_list_inspections_and_images(self):
        s1 = self.manager.create_inspection()
        s2 = self.manager.create_inspection()

        inspections = self.manager.list_inspections()
        self.assertEqual(len(inspections), 2)

        img = ImageRecord(
            image_id="IMG-123",
            inspection_id=s1.inspection_id,
            vehicle_id=s1.vehicle_id,
            region="front",
            file_path="f.jpg",
            metadata_path="m.json",
            quality_score=90,
            quality_accepted=True,
            width=1280,
            height=720,
            blur_score=150.0,
            brightness_score=100.0,
            contrast_score=45.0,
            framing_score=0.8,
        )
        self.manager.attach_image(s1.inspection_id, img)
        images = self.manager.get_images(s1.inspection_id)
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].image_id, "IMG-123")

    # ── Test 13: FastAPI API Router Endpoints ─────────────────────────────────
    def test_13_api_router_endpoints(self):
        # 1. Create inspection
        res = self.client.post("/api/inspections", json={"vehicle_class": "car", "notes": "API test"})
        self.assertEqual(res.status_code, 201)
        data = res.json()
        ins_id = data["inspection_id"]
        self.assertTrue(ins_id.startswith("INS-"))

        # 2. Get inspection
        res = self.client.get(f"/api/inspections/{ins_id}")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["inspection_id"], ins_id)

        # 3. Start inspection
        res = self.client.post(f"/api/inspections/{ins_id}/start")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "POSITIONING")

        # 4. Set region
        res = self.client.post(f"/api/inspections/{ins_id}/region", json={"region": "front"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["current_region"], "front")

        # 5. List images
        res = self.client.get(f"/api/inspections/{ins_id}/images")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), [])

        # 6. Complete inspection
        res = self.client.post(f"/api/inspections/{ins_id}/complete")
        self.assertEqual(res.status_code, 200)
        comp_data = res.json()
        self.assertEqual(comp_data["status"], "COMPLETED")
        self.assertIn("missing_regions", comp_data)


def run_tests():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestInspectionSession)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
