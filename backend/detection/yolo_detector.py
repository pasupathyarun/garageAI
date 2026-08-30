import cv2
import numpy as np
import logging
from ultralytics import YOLO
from backend.detection.detector_config import (
    MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    IMAGE_SIZE,
    TARGET_CLASSES,
    CLASS_LABELS
)

logger = logging.getLogger(__name__)

class YOLODetector:
    def __init__(self):
        self.model = None
        self.is_loaded = False

    def load_model(self):
        """Loads the pretrained YOLO model weights."""
        if self.is_loaded:
            logger.info("YOLO Model already loaded.")
            return True
        try:
            logger.info(f"Loading YOLO model from {MODEL_PATH}...")
            self.model = YOLO(MODEL_PATH)
            self.is_loaded = True
            logger.info("YOLO Model loaded successfully.")
            return True
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            self.model = None
            self.is_loaded = False
            return False

    def detect(self, frame):
        """Runs inference on a single OpenCV frame (numpy BGR)."""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("YOLO Model is not loaded. Call load_model() first.")
        
        try:
            # Run inference
            results = self.model.predict(
                source=frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE_THRESHOLD,
                classes=TARGET_CLASSES,
                verbose=False
            
            )
            return results[0] if results else None
        except Exception as e:
            logger.error(f"Error during YOLO inference: {e}")
            return None

    def get_detection_data(self, result):
        """
        Parses YOLO iu  'inference results into a structured format.
        
        Returns:
            dict: {
                "detected": bool,
                "objects": [
                    {
                        "class": str,
                        "confidence": float,
                        "bbox": { "x1": int, "y1": int, "x2": int, "y2": int },
                        "center": { "x": int, "y": int },
                        "width": int,
                        "height": int
                    }
                ]
            }
        """
        if result is None or len(result.boxes) == 0:
            return {"detected": False, "objects": []}

        objects = []
        for box in result.boxes:
            # Extract coordinates (converted to standard Python types)
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0].item())
            class_id = int(box.cls[0].item())
            class_name = CLASS_LABELS.get(class_id, "unknown")

            # Calculate geometry properties
            width = x2 - x1
            height = y2 - y1
            center_x = x1 + (width // 2)
            center_y = y1 + (height // 2)

            objects.append({
                "class": class_name,
                "confidence": round(confidence, 2),
                "bbox": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                },
                "center": {
                    "x": center_x,
                    "y": center_y
                },
                "width": width,
                "height": height
            })

        return {
            "detected": len(objects) > 0,
            "objects": objects
        }

    def draw_detections(self, frame, detection_data):
        """
        Draws bounding boxes, labels, and center points on the frame using OpenCV.
        
        Args:
            frame (numpy.ndarray): OpenCV BGR frame.
            detection_data (dict): Structured parsed objects.
            
        Returns:
            numpy.ndarray: Annotated frame.
        """
        annotated_frame = frame.copy()
        
        if not detection_data["detected"]:
            # Draw visual alert if no vehicle found
            cv2.putText(
                annotated_frame, 
                "SEARCHING FOR VEHICLE...", 
                (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, 
                (0, 165, 255), 
                2, 
                cv2.LINE_AA
            )
            return annotated_frame

        for obj in detection_data["objects"]:
            bbox = obj["bbox"]
            center = obj["center"]
            label = f"{obj['class'].upper()} {int(obj['confidence'] * 100)}%"

            # 1. Draw Bounding Box (Vibrant Orange-Red color)
            cv2.rectangle(
                annotated_frame, 
                (bbox["x1"], bbox["y1"]), 
                (bbox["x2"], bbox["y2"]), 
                (0, 165, 255),  # BGR color for bright orange/amber
                2
            )

            # 2. Draw Label Badge Background
            label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            y_label_start = max(bbox["y1"], label_size[1] + 10)
            cv2.rectangle(
                annotated_frame,
                (bbox["x1"], y_label_start - label_size[1] - 8),
                (bbox["x1"] + label_size[0] + 10, y_label_start),
                (0, 165, 255),
                cv2.FILLED
            )

            # 3. Draw Label text (white on orange background)
            cv2.putText(
                annotated_frame,
                label,
                (bbox["x1"] + 5, y_label_start - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            # 4. Draw Center Point Indicator
            cv2.circle(
                annotated_frame, 
                (center["x"], center["y"]), 
                6, 
                (0, 0, 255),  # Red center point
                cv2.FILLED
            )
            cv2.circle(
                annotated_frame, 
                (center["x"], center["y"]), 
                10, 
                (255, 255, 255),  # White ring around center
                1
            )

        return annotated_frame
