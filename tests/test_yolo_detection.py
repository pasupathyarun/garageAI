import os
import sys
import cv2

# Set path relative to project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.detection.yolo_detector import YOLODetector

def run_test(image_path):
    if not os.path.exists(image_path):
        print(f"ERROR: Target image path '{image_path}' does not exist.")
        sys.exit(1)

    print(f"Loading YOLO detector...")
    detector = YOLODetector()
    if not detector.load_model():
        print("ERROR: Failed to load YOLO weights.")
        sys.exit(1)

    print(f"Reading input image: {image_path}")
    frame = cv2.imread(image_path)
    if frame is None:
        print("ERROR: Could not decode image. Verify it is a valid format.")
        sys.exit(1)

    print("Running inference...")
    result = detector.detect(frame)
    data = detector.get_detection_data(result)

    print("\n--- DETECTION RESULT ---")
    if data["detected"]:
        print(f"Status: VEHICLE DETECTED (Count: {len(data['objects'])})")
        for i, obj in enumerate(data["objects"], 1):
            print(f"\nObject {i}:")
            print(f"  Class:       {obj['class']}")
            print(f"  Confidence:  {int(obj['confidence'] * 100)}%")
            print(f"  BBox coordinates: (x1: {obj['bbox']['x1']}, y1: {obj['bbox']['y1']}, x2: {obj['bbox']['x2']}, y2: {obj['bbox']['y2']})")
            print(f"  Center Point:     (x: {obj['center']['x']}, y: {obj['center']['y']})")
            print(f"  Width/Height:     {obj['width']}x{obj['height']} px")
    else:
        print("Status: SEARCHING FOR VEHICLE...")
        print("No vehicles matching classes (car, motorcycle, bus, truck) were detected.")

    # Generate visualized output image
    annotated_frame = detector.draw_detections(frame, data)
    
    # Save the output image next to tests directory
    output_filename = "annotated_" + os.path.basename(image_path)
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)
    
    cv2.imwrite(output_path, annotated_frame)
    print(f"\nSaved visualized annotated image to: {output_path}")
    print("------------------------\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tests/test_yolo_detection.py <image_path>")
        sys.exit(1)
    
    run_test(sys.argv[1])
