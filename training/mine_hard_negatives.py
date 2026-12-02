"""Hard-negative miner for RoadNetra AI.

Runs Model A (pothole/infra) and/or Model B (accident) on a folder of normal,
incident-free driving or CCTV footage and exports:
  1. Full false-alarm frames + empty YOLO `.txt` labels -> `--out/yolo_hard_negatives/`
     (feed straight into `train_eval_local.py --hard-negatives-dir ...`).
  2. Padded ROI crops -> `--out/judge_crops/false_<class>/`
     (feed into `train_judge_classifier.py` to train the Stage-2 crop verifier).

Usage:
    python training/mine_hard_negatives.py --source path/to/normal_traffic_videos_or_images --target accident
    python training/mine_hard_negatives.py --source path/to/clean_roads --target infra
"""
import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _save_false_positive(frame, box, cls_name, conf, idx, out_dir):
    hn_dir = out_dir / "yolo_hard_negatives"
    crop_dir = out_dir / "judge_crops" / f"false_{cls_name}"
    hn_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    stem = f"hn_{cls_name}_{idx:05d}_{int(conf*100)}"
    cv2.imwrite(str(hn_dir / f"{stem}.jpg"), frame)
    (hn_dir / f"{stem}.txt").write_text("", encoding="utf-8")

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px1, py1 = max(0, x1 - int(bw * 0.25)), max(0, y1 - int(bh * 0.25))
    px2, py2 = min(w, x2 + int(bw * 0.25)), min(h, y2 + int(bh * 0.25))
    crop = frame[py1:py2, px1:px2]
    if crop.size > 0:
        cv2.imwrite(str(crop_dir / f"{stem}.jpg"), crop)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="Folder of normal incident-free videos or images")
    ap.add_argument("--target", choices=["accident", "infra"], default="accident")
    ap.add_argument("--weights", default="", help="Override model weights path")
    ap.add_argument("--conf", type=float, default=0.30, help="Confidence floor for catching false positives")
    ap.add_argument("--imgsz", type=int, default=0)
    ap.add_argument("--stride", type=int, default=15, help="Sample every Nth video frame")
    ap.add_argument("--out", default=str(ROOT / "data" / "mined_negatives"))
    args = ap.parse_args()

    weights = args.weights or (
        str(ROOT / "models" / "accident_best.pt") if args.target == "accident"
        else str(ROOT / "FINAL PROJECT" / "models" / "pothole_best.pt")
    )
    imgsz = args.imgsz or (640 if args.target == "accident" else 960)
    model = YOLO(weights)
    out_dir = Path(args.out) / args.target

    src = Path(args.source)
    files = [src] if src.is_file() else sorted(src.rglob("*"))
    saved = 0

    for p in files:
        if p.suffix.lower() in IMG_EXT:
            frame = cv2.imread(str(p))
            if frame is None:
                continue
            res = model.predict(frame, conf=args.conf, imgsz=imgsz, verbose=False)[0]
            for b in res.boxes or []:
                cls_name = "severe_accident" if args.target == "accident" else model.names[int(b.cls[0])]
                saved += 1
                _save_false_positive(frame, b.xyxy[0].tolist(), cls_name, float(b.conf[0]), saved, out_dir)
        elif p.suffix.lower() in VID_EXT:
            cap = cv2.VideoCapture(str(p))
            fidx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if fidx % max(1, args.stride) == 0:
                    res = model.predict(frame, conf=args.conf, imgsz=imgsz, verbose=False)[0]
                    for b in res.boxes or []:
                        cls_name = "severe_accident" if args.target == "accident" else model.names[int(b.cls[0])]
                        saved += 1
                        _save_false_positive(frame, b.xyxy[0].tolist(), cls_name, float(b.conf[0]), saved, out_dir)
                fidx += 1
            cap.release()

    print(f"Mined {saved} hard-negative false alarms into {out_dir}")


if __name__ == "__main__":
    main()
