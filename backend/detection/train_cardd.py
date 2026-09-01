import os
import sys
import json
import logging
import torch
from datetime import datetime
from ultralytics import YOLO

# Add root directory to path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainCarDD")


def train_damage_model(
    epochs: int = 10,
    batch_size: int = 8,
    imgsz: int = 640,
    base_model: str = "yolo11n.pt",
    project_dir: str = "runs/detect",
    run_name: str = "cardd_damage_10ep",
    resume: bool = False
):
    """
    Trains YOLO11n on CarDD dataset for damage detection with strict low-storage parameters.
    """
    logger.info("=================================================================")
    logger.info("  AI Car Garage — CarDD Damage Detection Model Training (Phase 6B)")
    logger.info(f"  Storage Profile: Low Disk Space (~5GB free, {epochs} epochs)")
    logger.info("=================================================================")

    # 1. Manifest path
    data_yaml = os.path.join(BASE_DIR, "datasets", "metadata", "cardd_detection.yaml")
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Dataset manifest not found: {data_yaml}")

    # 2. Select compute device (MPS on Apple Silicon, else CPU)
    if torch.backends.mps.is_available():
        device = "mps"
        logger.info("Hardware Acceleration: Apple Silicon MPS (Metal Performance Shaders) detected.")
    elif torch.cuda.is_available():
        device = 0
        logger.info(f"Hardware Acceleration: CUDA GPU detected ({torch.cuda.get_device_name(0)}).")
    else:
        device = "cpu"
        logger.info("Hardware Acceleration: CPU mode.")

    last_pt = os.path.join(BASE_DIR, project_dir, run_name, "weights", "last.pt")
    if resume and os.path.exists(last_pt):
        logger.info(f"Resuming training from checkpoint: {last_pt}")
        model = YOLO(last_pt)
        start_time = datetime.now()
        results = model.train(resume=True)
    else:
        # 3. Model initialization
        model_source = os.path.join(BASE_DIR, base_model) if not os.path.isabs(base_model) else base_model
        logger.info(f"Initializing YOLO backbone from: {model_source}")
        model = YOLO(model_source)

        # 4. Execute training
        logger.info(f"Starting training run: epochs={epochs}, batch={batch_size}, imgsz={imgsz}, cache=False")
        start_time = datetime.now()

        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            device=device,
            project=os.path.join(BASE_DIR, project_dir),
            name=run_name,
            exist_ok=True,
            cache=False,        # Disable disk caching to preserve storage
            save_period=-1,     # Only save best.pt and last.pt
            plots=True,
            workers=2,
            val=True,
            patience=5,
            verbose=True
        )

    duration = (datetime.now() - start_time).total_seconds()
    logger.info(f"Training complete in {duration:.2f} seconds ({duration / 60:.2f} mins).")

    # 5. Extract results & validation metrics
    weights_path = os.path.join(BASE_DIR, project_dir, run_name, "weights", "best.pt")
    logger.info(f"Best model weights saved to: {weights_path}")

    # Generate summary report
    report_dir = os.path.join(BASE_DIR, "datasets", "reports", "cardd")
    os.makedirs(report_dir, exist_ok=True)
    summary_path = os.path.join(report_dir, "training_10ep_summary.json")

    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "task": "detect",
        "backbone": base_model,
        "epochs": epochs,
        "batch_size": batch_size,
        "imgsz": imgsz,
        "device": str(device),
        "duration_seconds": round(duration, 2),
        "weights_path": os.path.relpath(weights_path, BASE_DIR),
        "classes": {
            0: "dent",
            1: "scratch",
            2: "crack",
            3: "glass_shatter",
            4: "tire_flat",
            5: "lamp_broken"
        }
    }

    # Extract metrics if available
    try:
        if hasattr(results, "results_dict"):
            summary_data["metrics"] = results.results_dict
    except Exception as e:
        logger.warning(f"Could not extract results_dict: {e}")

    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)

    logger.info(f"Training summary saved to: {summary_path}")
    return weights_path, summary_data


if __name__ == "__main__":
    train_damage_model(epochs=10, batch_size=8, imgsz=640)
