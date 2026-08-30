# YOLO Detector Configuration

# Path to the pretrained model weights. yolo11n.pt is selected as the default.
MODEL_PATH = "yolo11n.pt"

# Minimum confidence score threshold to filter detections (default 0.40)
CONFIDENCE_THRESHOLD = 0.40

# Input image size for YOLO inference (640 is default and lightweight)
IMAGE_SIZE = 640

# Target vehicle COCO classes to detect
# 2: car, 3: motorcycle, 5: bus, 7: truck
TARGET_CLASSES = [2, 3, 5, 7]

# Human-readable labels mapping for COCO class indices
CLASS_LABELS = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}
