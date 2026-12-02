"""Stage-2 Judge Crop Classifier Trainer (`yolo11n-cls`).

Trains a lightweight 224x224 crop classifier to separate true road hazards/accidents
from common false alarms (normal traffic, shadows/paint, intact signs/dividers),
then installs `FINAL PROJECT/models/judge_cls.pt` which `judge.py` loads automatically.

Expected directory structure under `--data`:
    <data>/train/<class_name>/*.jpg
    <data>/val/<class_name>/*.jpg
Negative class folder names should start with `false_` (e.g. `false_normal_traffic`,
`false_shadow_paint`, `false_intact_sign`) or be `normal_traffic`, `intact_road`, `intact_sign`.

Usage:
    python training/train_judge_classifier.py --data data/judge_crops --epochs 35
"""
import argparse
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "judge_crops"))
    ap.add_argument("--model", default="yolo11n-cls.pt")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(ROOT / "runs"),
        name="judge_crop_cls",
        exist_ok=True,
    )
    best = ROOT / "runs" / "judge_crop_cls" / "weights" / "best.pt"
    target = ROOT / "FINAL PROJECT" / "models" / "judge_cls.pt"
    if best.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, target)
        print(f"Installed Stage-2 Judge classifier to {target}")
        if args.export_onnx:
            YOLO(str(target)).export(format="onnx", imgsz=args.imgsz)


if __name__ == "__main__":
    main()
