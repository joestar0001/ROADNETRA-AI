"""RoadNetra AI - Model A (Road Infrastructure) - Automated Colab Training Script.

Downloads public GitHub YOLO datasets + Kaggle datasets (via kagglehub with urllib fallback)
+ optional Roboflow Universe projects, remaps them to the 4-class RoadNetra contract,
deduplicates with perceptual hashing, balances minority classes, trains YOLO11 at 960px,
evaluates per-class mAP, exports pothole_best.pt + pothole_best.onnx, and backs up to Drive.

Target classes:
  0: pothole
  1: damaged_sign
  2: damaged_divider
  3: faded_zebra_crossing

HOW TO RUN IN GOOGLE COLAB (Runtime -> Change runtime type -> T4 GPU):
    !pip -q install "ultralytics>=8.3.0" onnx onnxruntime kagglehub roboflow pyyaml albumentations
    !python /content/colab_model_a.py --model yolo11s.pt --epochs 80 --imgsz 960 --batch 16
"""
import argparse
import json
import os
import random
import shutil
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/{}"

# Zero-auth public GitHub YOLO datasets (downloaded as repo zip archives)
DEFAULT_GITHUB_REPOS = [
    "HoqueMahmudul/Pothole-detection-using-YOLOv8",
    "PeterHdd/pothole-detection-yolo",
]
DEFAULT_KAGGLE_SLUGS = [
    "andrewmvd/pothole-detection",
]
# Normal street / traffic / intact sign frames used as empty-label hard negatives
DEFAULT_NEG_KAGGLE_SLUGS = [
    "rahat52/traffic-density-singapore",
    "valentynsichkar/traffic-signs-dataset-in-yolo-format",
]

CLASSES = {
    0: "pothole",
    1: "damaged_sign",
    2: "damaged_divider",
    3: "faded_zebra_crossing",
}

SYNONYMS = {
    "pothole": 0, "potholes": 0, "asphalt_pothole": 0, "road_pothole": 0, "d40": 0,
    "damaged_sign": 1, "damaged_traffic_sign": 1, "broken_sign": 1, "bent_sign": 1, "sign_damage": 1,
    "damaged_divider": 2, "broken_divider": 2, "damaged_guardrail": 2, "guardrail_damage": 2, "barrier_damage": 2,
    "faded_zebra_crossing": 3, "faded_zebra": 3, "faded_crosswalk": 3, "zebra_crossing": 3, "damaged_crosswalk": 3,
}

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_BOX_AREA = 0.0003
MAX_SIDE = 960


def canonical_class_id(raw_name):
    norm = str(raw_name or "").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in SYNONYMS:
        return SYNONYMS[norm]
    if "pothole" in norm:
        return 0
    if "sign" in norm and ("damag" in norm or "brok" in norm or "bent" in norm):
        return 1
    if ("divider" in norm or "barrier" in norm or "guardrail" in norm) and ("damag" in norm or "brok" in norm):
        return 2
    if "zebra" in norm or "crosswalk" in norm:
        return 3
    return None


def clean_box(x, y, w, h):
    x1, y1 = max(0.0, min(1.0, x - w / 2.0)), max(0.0, min(1.0, y - h / 2.0))
    x2, y2 = max(0.0, min(1.0, x + w / 2.0)), max(0.0, min(1.0, y + h / 2.0))
    nw, nh = x2 - x1, y2 - y1
    if nw <= 0.004 or nh <= 0.004 or (nw * nh) < MIN_BOX_AREA:
        return None
    return (round((x1 + x2) / 2.0, 6), round((y1 + y2) / 2.0, 6), round(nw, 6), round(nh, 6))


def parse_yolo_label(text, id_map):
    out = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            src_id = int(float(parts[0]))
        except ValueError:
            continue
        dst_id = id_map.get(src_id)
        if dst_id is None:
            continue
        nums = [float(v) for v in parts[1:]]
        if len(nums) == 4:
            box = clean_box(*nums)
        else:
            xs, ys = nums[0::2], nums[1::2]
            if not xs or not ys:
                continue
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            box = clean_box((x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1)
        if box is not None:
            out.append((dst_id, *box))
    return out


def parse_voc_xml(xml_path: Path, img_w: int, img_h: int):
    out = []
    try:
        root = ET.parse(xml_path).getroot()
        for obj in root.findall("object"):
            name = obj.findtext("name", "")
            cid = canonical_class_id(name)
            if cid is None:
                continue
            bb = obj.find("bndbox")
            if bb is None:
                continue
            xmin = float(bb.findtext("xmin", 0))
            ymin = float(bb.findtext("ymin", 0))
            xmax = float(bb.findtext("xmax", 0))
            ymax = float(bb.findtext("ymax", 0))
            box = clean_box(
                ((xmin + xmax) / 2.0) / max(1, img_w),
                ((ymin + ymax) / 2.0) / max(1, img_h),
                (xmax - xmin) / max(1, img_w),
                (ymax - ymin) / max(1, img_h),
            )
            if box is not None:
                out.append((cid, *box))
    except Exception:
        return []
    return out


def dhash(bgr):
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).tobytes()


def resize_max_side(bgr, max_side=MAX_SIDE):
    h, w = bgr.shape[:2]
    s = max_side / float(max(h, w))
    return cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1.0 else bgr


def download_github_repos(repos, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    dirs = []
    for repo in repos:
        safe = repo.replace("/", "__")
        ext_dir = cache_dir / f"gh_{safe}"
        if ext_dir.exists():
            dirs.append(ext_dir)
            continue
        for branch in ("main", "master"):
            url = f"https://github.com/{repo}/archive/refs/heads/{branch}.zip"
            zip_path = cache_dir / f"gh_{safe}_{branch}.zip"
            try:
                print(f"[DOWNLOAD] GitHub: {repo} ({branch})")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=180) as r, open(zip_path, "wb") as f:
                    shutil.copyfileobj(r, f, length=1 << 20)
                with zipfile.ZipFile(zip_path) as zf:
                    zf.extractall(ext_dir)
                dirs.append(ext_dir)
                break
            except Exception as e:
                print(f"[WARN] GitHub {repo} ({branch}) skipped: {e}")
    return dirs


def download_kaggle_slugs(slugs, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    dirs = []
    for slug in slugs:
        safe = slug.replace("/", "__")
        ext_dir = cache_dir / safe
        if ext_dir.exists():
            dirs.append(ext_dir)
            continue
        try:
            import kagglehub
            print(f"[DOWNLOAD] KaggleHub: {slug}")
            dl_path = Path(kagglehub.dataset_download(slug))
            dirs.append(dl_path)
            continue
        except Exception as e:
            print(f"[INFO] kagglehub fallback for {slug} ({e})")

        zip_path = cache_dir / f"{safe}.zip"
        try:
            print(f"[DOWNLOAD] Kaggle URL: {slug}")
            req = urllib.request.Request(KAGGLE_URL.format(slug), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=240) as r, open(zip_path, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(ext_dir)
            dirs.append(ext_dir)
        except Exception as e:
            print(f"[WARN] Skipping Kaggle dataset {slug}: {e}")
    return dirs


def download_roboflow_specs(specs, api_key, cache_dir: Path):
    if not specs:
        return []
    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key)
    dirs = []
    for spec in specs:
        ws, proj, ver = spec.split("/")
        print(f"[DOWNLOAD] Roboflow: {spec}")
        ds = rf.workspace(ws).project(proj).version(int(ver)).download("yolov8", location=str(cache_dir / f"rf_{ws}_{proj}_v{ver}"))
        dirs.append(Path(ds.location))
    return dirs


def _load_source_class_map(source_dir: Path):
    yamls = list(source_dir.rglob("data.yaml"))
    if not yamls:
        ct = list(source_dir.rglob("classes.txt"))
        if ct:
            names = {i: line.strip() for i, line in enumerate(ct[0].read_text(encoding="utf-8").splitlines()) if line.strip()}
        else:
            return {0: 0, 1: 1, 2: 2, 3: 3}
    else:
        cfg = yaml.safe_load(yamls[0].read_text(encoding="utf-8")) or {}
        names = cfg.get("names", {})
        if isinstance(names, list):
            names = {i: n for i, n in enumerate(names)}
    id_map = {}
    for k, v in names.items():
        cid = canonical_class_id(v)
        if cid is not None:
            id_map[int(k)] = cid
    return id_map


def _find_label(img_path: Path):
    for cand in (
        img_path.with_suffix(".txt"),
        img_path.parent.parent / "labels" / (img_path.stem + ".txt"),
        img_path.parents[2] / "labels" / img_path.parent.name / (img_path.stem + ".txt") if len(img_path.parents) >= 3 else None,
        img_path.with_suffix(".xml"),
        img_path.parent.parent / "annotations" / (img_path.stem + ".xml"),
    ):
        if cand and cand.exists():
            return cand
    return None


def build_infra_dataset(pos_dirs, neg_dirs, out_dir: Path, max_neg_per_source=350, seed=42):
    rng = random.Random(seed)
    records = []
    seen = set()
    dups = 0

    for sdir in pos_dirs:
        id_map = _load_source_class_map(sdir)
        for img_path in sorted(sdir.rglob("*")):
            if img_path.suffix.lower() not in IMG_EXT:
                continue
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h = dhash(bgr)
            if h in seen:
                dups += 1
                continue
            seen.add(h)
            lbl = _find_label(img_path)
            if lbl is None:
                continue
            if lbl.suffix.lower() == ".xml":
                ih, iw = bgr.shape[:2]
                boxes = parse_voc_xml(lbl, iw, ih)
            else:
                boxes = parse_yolo_label(lbl.read_text(encoding="utf-8"), id_map)
            records.append({"bgr": resize_max_side(bgr), "boxes": boxes})

    for ndir in neg_dirs:
        imgs = [p for p in sorted(ndir.rglob("*")) if p.suffix.lower() in IMG_EXT]
        rng.shuffle(imgs)
        added = 0
        for img_path in imgs:
            if added >= max_neg_per_source:
                break
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            h = dhash(bgr)
            if h in seen:
                dups += 1
                continue
            seen.add(h)
            records.append({"bgr": resize_max_side(bgr), "boxes": []})
            added += 1

    pos_total = sum(1 for r in records if r["boxes"])
    if pos_total == 0:
        raise RuntimeError("No labeled defect images found in downloaded sources. Pass --roboflow-key/--roboflow-projects or --prebuilt-zip.")

    rng.shuffle(records)
    n = len(records)
    n_train = int(round(n * 0.70))
    n_val = int(round(n * 0.15))
    splits = {"train": records[:n_train], "val": records[n_train:n_train + n_val], "test": records[n_train + n_val:]}

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sp in ("train", "val", "test"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    cls_counts = Counter(b[0] for r in splits["train"] for b in r["boxes"])
    if cls_counts:
        top = max(cls_counts.values())
        extra = []
        for cid in sorted(CLASSES):
            c = cls_counts.get(cid, 0)
            if 0 < c < top * 0.65:
                pool = [r for r in splits["train"] if any(b[0] == cid for b in r["boxes"])]
                need = min(len(pool) * 3, int((top * 0.75 - c) / max(1, sum(1 for r in pool for b in r["boxes"] if b[0] == cid) / len(pool))))
                for k in range(max(0, need)):
                    extra.append(pool[k % len(pool)])
        splits["train"].extend(extra)

    report = {"total_unique_images": n, "duplicates_dropped": dups, "splits": {}}
    for sp, items in splits.items():
        counts = Counter()
        negs = 0
        for idx, rec in enumerate(items):
            stem = f"infra_{sp}_{idx:06d}"
            cv2.imwrite(str(out_dir / "images" / sp / f"{stem}.jpg"), rec["bgr"], [cv2.IMWRITE_JPEG_QUALITY, 92])
            lines = [f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in rec["boxes"]]
            (out_dir / "labels" / sp / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            if rec["boxes"]:
                for b in rec["boxes"]:
                    counts[CLASSES[b[0]]] += 1
            else:
                negs += 1
        report["splits"][sp] = {"images": len(items), "negative_images": negs, "boxes_by_class": dict(counts)}

    cfg = {"path": str(out_dir.resolve()), "train": "images/train", "val": "images/val", "test": "images/test", "names": CLASSES}
    (out_dir / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (out_dir / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[DATASET REPORT]", json.dumps(report, indent=2))
    return out_dir / "data.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--github-repos", nargs="*", default=DEFAULT_GITHUB_REPOS)
    ap.add_argument("--kaggle-slugs", nargs="*", default=DEFAULT_KAGGLE_SLUGS)
    ap.add_argument("--negative-kaggle-slugs", nargs="*", default=DEFAULT_NEG_KAGGLE_SLUGS)
    ap.add_argument("--roboflow-key", default=os.environ.get("ROBOFLOW_API_KEY", ""))
    ap.add_argument("--roboflow-projects", nargs="*", default=[])
    ap.add_argument("--prebuilt-zip", default="")
    ap.add_argument("--work-dir", default="/content")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    work = Path(args.work_dir)
    data_dir = work / "dataset"
    run_dir = work / "roadnetra_runs" / "infra_yolo11"

    if args.resume and (run_dir / "weights" / "last.pt").exists():
        YOLO(str(run_dir / "weights" / "last.pt")).train(resume=True)
    else:
        if args.prebuilt_zip and Path(args.prebuilt_zip).exists():
            with zipfile.ZipFile(args.prebuilt_zip) as zf:
                zf.extractall(data_dir)
            data_yaml = next(data_dir.rglob("data.yaml"))
            cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
            cfg["path"] = str(data_yaml.parent.resolve())
            data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        else:
            cache = work / "_cache"
            pos_dirs = download_github_repos(args.github_repos, cache)
            pos_dirs.extend(download_kaggle_slugs(args.kaggle_slugs, cache))
            if args.roboflow_projects and args.roboflow_key:
                pos_dirs.extend(download_roboflow_specs(args.roboflow_projects, args.roboflow_key, cache))
            neg_dirs = download_kaggle_slugs(args.negative_kaggle_slugs, cache)
            data_yaml = build_infra_dataset(pos_dirs, neg_dirs, data_dir)

        device = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        YOLO(args.model).train(
            data=str(data_yaml),
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            cos_lr=True,
            close_mosaic=15,
            hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
            degrees=6.0, translate=0.1, scale=0.5, perspective=0.0005,
            fliplr=0.5, mosaic=1.0, mixup=0.15, copy_paste=0.15,
            project=str(work / "roadnetra_runs"),
            name="infra_yolo11",
            exist_ok=True,
            plots=True,
        )

    best_pt = run_dir / "weights" / "best.pt"
    best = YOLO(str(best_pt))
    val = best.val(data=str(data_dir / "data.yaml"), imgsz=args.imgsz)
    print(f"\n[EVAL] mAP@50: {val.box.map50:.4f} | mAP@50-95: {val.box.map:.4f}")
    for idx, name in best.names.items():
        if idx < len(val.box.maps):
            print(f"  Class {idx} ({name}): mAP@50-95 = {val.box.maps[idx]:.4f}")

    out_pt = work / "pothole_best.pt"
    shutil.copy2(best_pt, out_pt)
    onnx_file = YOLO(str(out_pt)).export(format="onnx", imgsz=args.imgsz, simplify=True)
    print(f"[EXPORT] Ready: {out_pt} and {onnx_file}")

    drive_dst = Path("/content/drive/MyDrive/roadnetra_infra")
    if Path("/content/drive/MyDrive").exists():
        drive_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_pt, drive_dst / "pothole_best.pt")
        shutil.copy2(onnx_file, drive_dst / "pothole_best.onnx")
        print(f"[DRIVE] Backed up weights to {drive_dst}")


if __name__ == "__main__":
    main()
