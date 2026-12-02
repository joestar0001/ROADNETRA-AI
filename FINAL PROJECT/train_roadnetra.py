"""
ROADNETRA AI - Multi-Class Road Infrastructure & Defect Model Training (Model A)
Problem Statement 03.1: Vision in the Wild (IEEE Hackathon 2026)

Upgraded for YOLO11 + 960px alignment (matching POTHOLE_IMGSZ=960) + optional ONNX export.

Usage:
    python train_roadnetra.py --data datasets/unified_infrastructure/data.yaml --model yolo11s.pt --epochs 80
"""

import argparse
import os
import shutil
import torch
from ultralytics import YOLO


def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(BASE_DIR, "datasets/unified_infrastructure/data.yaml"))
    ap.add_argument("--model", default="yolo11s.pt", help="e.g. yolo11s.pt, yolo11m.pt, or models/yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=960, help="Match inference POTHOLE_IMGSZ=960 for small signs & distant potholes")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--export-onnx", action="store_true", help="Also export models/pothole_best.onnx for faster CPU inference")
    args = ap.parse_args()

    if torch.backends.mps.is_available():
        device = "mps"
        print("Using Apple Silicon Metal Performance Shaders (MPS) GPU acceleration!")
    elif torch.cuda.is_available():
        device = 0
        print(f"Using NVIDIA CUDA GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("Using CPU device.")

    RUNS_DIR = os.path.join(BASE_DIR, "runs")
    print(f"\n==========================================")
    print("ROADNETRA AI - MODEL A TRAINING PIPELINE")
    print(f"Dataset YAML : {args.data}")
    print(f"Base Weights : {args.model}")
    print(f"Resolution   : {args.imgsz}px | Epochs: {args.epochs}")
    print(f"==========================================\n")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        patience=args.patience,
        cos_lr=True,
        close_mosaic=15,
        # --- "Vision in the Wild" Field Robustness Hyperparameters ---
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=6.0,             # Restrained tilt so upright traffic signs stay recognizable
        translate=0.1,
        scale=0.5,
        perspective=0.0005,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.15,         # Boosts minority classes (damaged_sign, damaged_divider)
        project=RUNS_DIR,
        name="roadnetra_infra_v2",
        exist_ok=True,
        plots=True,
    )

    best_weights = os.path.join(RUNS_DIR, "roadnetra_infra_v2", "weights", "best.pt")
    target_weights = os.path.join(BASE_DIR, "models", "pothole_best.pt")
    if os.path.exists(best_weights):
        os.makedirs(os.path.dirname(target_weights), exist_ok=True)
        shutil.copy(best_weights, target_weights)
        print(f"Saved deployment checkpoint to: {target_weights}")

        best_model = YOLO(target_weights)
        val = best_model.val(data=args.data, imgsz=args.imgsz, device=device, verbose=True)
        print(f"Overall mAP@50: {val.box.map50:.4f} | mAP@50-95: {val.box.map:.4f}")
        for idx, name in best_model.names.items():
            if idx < len(val.box.maps):
                print(f"  Class {idx} ({name}): mAP@50-95={val.box.maps[idx]:.4f}")

        if args.export_onnx:
            onnx_file = best_model.export(format="onnx", imgsz=args.imgsz, simplify=True)
            print(f"Exported ONNX checkpoint: {onnx_file}")


if __name__ == "__main__":
    main()
