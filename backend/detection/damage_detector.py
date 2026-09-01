import os
import cv2
import numpy as np
import logging
from ultralytics import YOLO
from backend.detection.damage_config import (
    DAMAGE_MODEL_PATH,
    FALLBACK_MODEL_PATH,
    DAMAGE_CONFIDENCE_THRESHOLD,
    DAMAGE_IOU_THRESHOLD,
    DAMAGE_IMAGE_SIZE,
    DAMAGE_CLASSES,
    DAMAGE_COLORS_BGR,
    DAMAGE_COLORS_HEX,
    DAMAGE_SEVERITY_WEIGHTS
)

logger = logging.getLogger(__name__)


class DamageDetector:
    """
    Ultralytics YOLO damage detector fine-tuned on CarDD dataset.
    Detects 6 damage categories:
      0: dent
      1: scratch
      2: crack
      3: glass_shatter
      4: tire_flat
      5: lamp_broken
    """

    def __init__(self, model_path: str = None):
        self.model_path = model_path or DAMAGE_MODEL_PATH
        self.model = None
        self.is_loaded = False

    def load_model(self) -> bool:
        """Loads fine-tuned CarDD damage model or fallback weights."""
        target_path = self.model_path
        if not os.path.exists(target_path):
            if os.path.exists(FALLBACK_MODEL_PATH):
                logger.warning(f"Damage model {target_path} not found. Loading fallback model {FALLBACK_MODEL_PATH}.")
                target_path = FALLBACK_MODEL_PATH
            else:
                logger.error(f"Neither damage model {target_path} nor fallback {FALLBACK_MODEL_PATH} exists.")
                self.is_loaded = False
                return False

        try:
            logger.info(f"Loading damage detection model from {target_path}...")
            self.model = YOLO(target_path)
            self.is_loaded = True
            logger.info("Damage detection model loaded successfully.")
            return True
        except Exception as e:
            logger.error(f"Failed to load damage model: {e}")
            self.is_loaded = False
            self.model = None
            return False

    def detect_damages(self, frame: np.ndarray, conf_threshold: float = None, imgsz: int = None):
        """
        Runs damage inference on an OpenCV BGR frame.
        Automatically uses imgsz=1280 for high-resolution images (>1200px) when not explicitly overridden.
        """
        if not self.is_loaded or self.model is None:
            self.load_model()
            if not self.is_loaded:
                raise RuntimeError("Damage detection model is not loaded.")

        conf = conf_threshold if conf_threshold is not None else DAMAGE_CONFIDENCE_THRESHOLD
        
        # Adaptive inference resolution: 1280 for high-res photos, 640 for live video frames
        if imgsz is not None:
            target_imgsz = imgsz
        else:
            h, w = frame.shape[:2]
            target_imgsz = 1280 if max(h, w) >= 1200 else DAMAGE_IMAGE_SIZE

        try:
            results = self.model.predict(
                source=frame,
                imgsz=target_imgsz,
                conf=conf,
                iou=DAMAGE_IOU_THRESHOLD,
                verbose=False
            )
            return results[0] if results else None
        except Exception as e:
            logger.error(f"Error during damage detection: {e}")
            return None

    def get_damage_data(self, result, frame_shape=None) -> dict:
        """
        Parses damage detection predictions into structured JSON output.
        """
        if result is None or len(result.boxes) == 0:
            return {
                "damage_detected": False,
                "total_damages": 0,
                "damages": [],
                "summary": {cls_name: 0 for cls_name in DAMAGE_CLASSES.values()}
            }

        frame_h, frame_w = frame_shape if frame_shape else (720, 1280)
        damages = []
        summary = {cls_name: 0 for cls_name in DAMAGE_CLASSES.values()}

        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0].item())
            class_id = int(box.cls[0].item())
            class_name = DAMAGE_CLASSES.get(class_id, result.names.get(class_id, "unknown"))

            width = max(1, x2 - x1)
            height = max(1, y2 - y1)
            area_px = width * height
            frame_area = max(1, frame_w * frame_h)
            area_pct = round((area_px / frame_area) * 100, 2)

            summary[class_name] = summary.get(class_name, 0) + 1

            damages.append({
                "damage_type": class_name,
                "class_id": class_id,
                "confidence": round(confidence, 3),
                "bbox": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                },
                "center": {
                    "x": x1 + (width // 2),
                    "y": y1 + (height // 2)
                },
                "width": width,
                "height": height,
                "area_percentage": area_pct,
                "color_hex": DAMAGE_COLORS_HEX.get(class_name, "#9CA3AF"),
                "severity_weight": DAMAGE_SEVERITY_WEIGHTS.get(class_name, 1.0)
            })

        return {
            "damage_detected": len(damages) > 0,
            "total_damages": len(damages),
            "damages": damages,
            "summary": summary
        }

    def draw_damages(self, frame: np.ndarray, damage_data: dict) -> np.ndarray:
        """
        Overlays colored damage bounding boxes, category tags, and confidence badges.
        """
        annotated = frame.copy()
        if not damage_data.get("damage_detected", False):
            return annotated

        for item in damage_data["damages"]:
            bbox = item["bbox"]
            cls_name = item["damage_type"]
            conf = item["confidence"]
            bgr_color = DAMAGE_COLORS_BGR.get(cls_name, (200, 200, 200))

            # 1. Draw outer damage boundary
            cv2.rectangle(
                annotated,
                (bbox["x1"], bbox["y1"]),
                (bbox["x2"], bbox["y2"]),
                bgr_color,
                2
            )

            # 2. Draw label background
            label = f"{cls_name.upper().replace('_', ' ')} {int(conf * 100)}%"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            y_start = max(bbox["y1"], label_size[1] + 8)
            cv2.rectangle(
                annotated,
                (bbox["x1"], y_start - label_size[1] - 6),
                (bbox["x1"] + label_size[0] + 8, y_start),
                bgr_color,
                cv2.FILLED
            )

            # 3. Label text
            cv2.putText(
                annotated,
                label,
                (bbox["x1"] + 4, y_start - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        return annotated
