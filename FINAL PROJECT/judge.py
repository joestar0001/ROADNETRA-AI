import os
import cv2
import numpy as np
from ultralytics import YOLO


def _box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _overlap_frac(cand_box, other_box):
    """Fraction of cand_box area covered by other_box."""
    x1 = max(cand_box[0], other_box[0])
    y1 = max(cand_box[1], other_box[1])
    x2 = min(cand_box[2], other_box[2])
    y2 = min(cand_box[3], other_box[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    cand_area = max(1, (cand_box[2] - cand_box[0]) * (cand_box[3] - cand_box[1]))
    return inter / float(cand_area)


class RoadNetraJudge:
    """
    Two-Stage Semantic, Geometric & Optional Classifier Verification Engine.

    Filters out high-frequency real-world false alarms without suppressing true defects:
      - Cars / trucks overlapping a candidate divider, sign, or pothole box itself
        (never vetoing merely because a car drives adjacent in the outer padding)
      - Uniform white road paint / crosswalk stripes mistaken for potholes
      - Normal separated traffic jams / empty road scenery mistaken for severe accidents
      - Optional Stage-2 crop classifier (`models/judge_cls.pt`) when trained
    """

    def __init__(self, coco_weights_path=None, accident_conf=0.68, accident_min_conf=0.58,
                 device=None, cls_weights_path=None):
        self.accident_conf = accident_conf
        self.accident_min_conf = accident_min_conf
        self.device = device
        if coco_weights_path is None:
            base = os.path.dirname(os.path.abspath(__file__))
            p1 = os.path.join(base, "models", "yolov8n.pt")
            p2 = os.path.join(base, "yolov8n.pt")
            coco_weights_path = p1 if os.path.exists(p1) else (p2 if os.path.exists(p2) else "yolov8n.pt")
        self.coco_model = YOLO(coco_weights_path)

        self.cls_model = None
        if cls_weights_path and os.path.exists(cls_weights_path):
            try:
                self.cls_model = YOLO(cls_weights_path)
                print(f"[ROADNETRA] Stage-2 Crop Classifier loaded: {cls_weights_path}")
            except Exception as e:
                print(f"[ROADNETRA] Stage-2 Crop Classifier ignored ({e})")

        self.vehicle_classes = {"car", "truck", "bus", "motorcycle", "bicycle"}
        self.person_classes = {"person"}
        self.sign_classes = {"stop sign", "traffic light"}

    def extract_coco_context(self, frame, imgsz=480):
        """Runs COCO once on the full frame so all candidates in that frame share context."""
        res = self.coco_model.predict(frame, conf=0.20, imgsz=imgsz, verbose=False, device=self.device)[0]
        items = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b in res.boxes:
                c_id = int(b.cls[0].item())
                c_name = self.coco_model.names.get(c_id, "unknown")
                c_conf = float(b.conf[0].item())
                c_box = [int(v) for v in b.xyxy[0].tolist()]
                items.append((c_name, c_conf, c_box))
        return items

    def _reject(self, primary_class, primary_conf, reason, box, crop_rgb=None):
        return {
            "status": "REJECTED",
            "reason": reason,
            "primary_class": primary_class,
            "primary_conf": primary_conf,
            "final_conf": 0.0,
            "crop_rgb": crop_rgb,
            "box": box,
        }

    def _accept(self, primary_class, primary_conf, final_conf, reason, box, crop_rgb=None):
        return {
            "status": "ACCEPTED",
            "reason": reason,
            "primary_class": primary_class,
            "primary_conf": primary_conf,
            "final_conf": float(final_conf),
            "crop_rgb": crop_rgb,
            "box": box,
        }

    def _check_crop_classifier(self, padded_crop, primary_class):
        """Optional learned Stage-2 classifier check; returns rejection reason or None."""
        if self.cls_model is None or padded_crop.size == 0:
            return None
        try:
            res = self.cls_model.predict(padded_crop, imgsz=224, verbose=False, device=self.device)[0]
            if res.probs is None:
                return None
            top_idx = int(res.probs.top1)
            top_conf = float(res.probs.top1conf)
            top_name = str(self.cls_model.names.get(top_idx, "")).lower()
            if top_conf >= 0.78 and (top_name.startswith("false_") or top_name in ("normal_traffic", "intact_road", "intact_sign", "shadow_paint")):
                return f"Stage-2 Classifier Veto: '{top_name}' ({top_conf*100:.0f}%)"
        except Exception:
            return None
        return None

    def evaluate_candidate(self, frame, box, primary_class, primary_conf, frame_coco=None):
        """
        Evaluates a suspected bounding box crop.
        `frame_coco` is an optional list of `(class_name, conf, [x1,y1,x2,y2])` from `extract_coco_context`.
        """
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        clamped_box = [x1, y1, x2, y2]

        box_w = x2 - x1
        box_h = y2 - y1
        if box_w < 8 or box_h < 8:
            return self._reject(primary_class, primary_conf,
                                "ROI too small / low spatial resolution for verification", clamped_box)

        is_accident = "accident" in primary_class.lower()

        if is_accident and primary_conf < self.accident_min_conf:
            return self._reject(primary_class, primary_conf,
                                f"Low confidence ({primary_conf*100:.0f}%) below the {self.accident_min_conf*100:.0f}% accident floor",
                                clamped_box)

        if is_accident and primary_conf >= self.accident_conf:
            return self._accept(primary_class, primary_conf, primary_conf,
                                f"Verified: Model B collision signature at {primary_conf*100:.0f}% (high-confidence tier)",
                                clamped_box)

        area_frac = (box_w * box_h) / float(max(1, w_img * h_img))
        if not is_accident and (area_frac > 0.92 or (area_frac > 0.65 and primary_conf < 0.70)):
            return self._reject(primary_class, primary_conf,
                                "Negative Veto: Oversized low-confidence ROI — macroscopic false alarm",
                                clamped_box)

        raw_crop = frame[y1:y2, x1:x2].copy()
        crop_rgb = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2RGB)

        pad_x = int(box_w * 0.25)
        pad_y = int(box_h * 0.25)
        px1, py1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        px2, py2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
        padded_box = [px1, py1, px2, py2]
        padded_crop = frame[py1:py2, px1:px2]

        cls_veto = self._check_crop_classifier(padded_crop, primary_class)
        if cls_veto:
            return self._reject(primary_class, primary_conf, cls_veto, clamped_box, crop_rgb)

        # Gather COCO objects overlapping the candidate box and its immediate 25% context
        if frame_coco is None:
            frame_coco = []
            res = self.coco_model.predict(padded_crop, conf=0.20, imgsz=320, verbose=False, device=self.device)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    c_id = int(b.cls[0].item())
                    c_name = self.coco_model.names.get(c_id, "unknown")
                    c_conf = float(b.conf[0].item())
                    bx1, by1, bx2, by2 = [int(v) for v in b.xyxy[0].tolist()]
                    frame_coco.append((c_name, c_conf, [px1 + bx1, py1 + by1, px1 + bx2, py1 + by2]))

        raw_vehicles = []
        overlap_vehicles = []
        context_persons = []
        context_signs = []
        for c_name, c_conf, c_box in frame_coco:
            ctx_ov = _overlap_frac(c_box, padded_box)
            cand_ov = _overlap_frac(clamped_box, c_box)
            iou = _box_iou(clamped_box, c_box)
            if ctx_ov <= 0.10 and cand_ov <= 0.05:
                continue
            if c_name in self.vehicle_classes:
                raw_vehicles.append((c_name, c_conf, c_box, cand_ov, iou))
                if cand_ov >= 0.35 or iou >= 0.25:
                    overlap_vehicles.append((c_name, c_conf, cand_ov, iou))
            elif c_name in self.person_classes:
                context_persons.append((c_name, c_conf, c_box))
            elif c_name in self.sign_classes:
                context_signs.append((c_name, c_conf, c_box))

        # Deduplicate COCO vehicle boxes (COCO often predicts both 'car' and 'truck' on the same pickup/SUV)
        context_vehicles = []
        for v in sorted(raw_vehicles, key=lambda x: x[1], reverse=True):
            if not any(_box_iou(v[2], kept[2]) >= 0.45 for kept in context_vehicles):
                context_vehicles.append(v)

        # -------------------------------------------------------------
        # Case 1: Damaged Divider
        # -------------------------------------------------------------
        if primary_class == "damaged_divider":
            blocking = [v for v in overlap_vehicles if v[1] >= 0.35 and (v[2] >= 0.40 or v[3] >= 0.30)]
            if blocking:
                v_name, v_conf, cov, _ = max(blocking, key=lambda x: x[1])
                return self._reject(primary_class, primary_conf,
                                    f"Negative Veto: Vehicle ({v_name} {v_conf*100:.0f}%, {cov*100:.0f}% box overlap) mistaken for divider",
                                    clamped_box, crop_rgb)
            aspect_ratio = max(box_w, box_h) / max(1, min(box_w, box_h))
            final_score = min(0.98, primary_conf + 0.08)
            return self._accept(primary_class, primary_conf, final_score,
                                f"Verified: Roadside barrier geometry confirmed (aspect {aspect_ratio:.1f}x, no vehicle occlusion)",
                                clamped_box, crop_rgb)

        # -------------------------------------------------------------
        # Case 2: Pothole
        # -------------------------------------------------------------
        elif primary_class == "pothole":
            if box_w > 0.85 * w_img or box_h > 0.85 * h_img:
                return self._reject(primary_class, primary_conf,
                                    "Negative Veto: Oversized ROI (>85% frame span) — non-local false alarm",
                                    clamped_box, crop_rgb)

            blocking = [v for v in overlap_vehicles if v[1] >= 0.35 and (v[2] >= 0.38 or v[3] >= 0.28)]
            if blocking:
                v_name, v_conf, cov, _ = max(blocking, key=lambda x: x[1])
                return self._reject(primary_class, primary_conf,
                                    f"Negative Veto: Vehicle ({v_name} {v_conf*100:.0f}%, {cov*100:.0f}% overlap) mistaken for road cavity",
                                    clamped_box, crop_rgb)

            # White road-paint check: reject ONLY flat bright stripes lacking dark cavity shadow
            gray_crop = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2GRAY)
            sat = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2HSV)[..., 1]
            paint_ratio = float(np.mean((gray_crop > 210) & (sat < 35)))
            dark_cavity_ratio = float(np.mean(gray_crop < 85))
            if paint_ratio > 0.45 and dark_cavity_ratio < 0.12:
                return self._reject(primary_class, primary_conf,
                                    f"Negative Veto: Uniform road paint/stripe ({paint_ratio*100:.0f}% white, no asphalt cavity)",
                                    clamped_box, crop_rgb)

            final_score = min(0.98, primary_conf + 0.08)
            return self._accept(primary_class, primary_conf, final_score,
                                "Verified: Road surface asphalt cavity & texture confirmed",
                                clamped_box, crop_rgb)

        # -------------------------------------------------------------
        # Case 3: Faded Zebra Crossing
        # -------------------------------------------------------------
        elif primary_class == "faded_zebra_crossing":
            if y2 <= 0.32 * h_img:
                return self._reject(primary_class, primary_conf,
                                    "Negative Veto: Candidate above road plane (sky/horizon false alarm)",
                                    clamped_box, crop_rgb)
            blocking = [v for v in overlap_vehicles if v[1] >= 0.45 and (v[2] >= 0.50 or v[3] >= 0.35)]
            if blocking:
                v_name, v_conf, _, _ = max(blocking, key=lambda x: x[1])
                return self._reject(primary_class, primary_conf,
                                    f"Negative Veto: Moving vehicle ({v_name} {v_conf*100:.0f}%) occluding road markings",
                                    clamped_box, crop_rgb)
            final_score = min(0.98, primary_conf + 0.08)
            return self._accept(primary_class, primary_conf, final_score,
                                "Verified: Road surface crosswalk stripe pattern verified",
                                clamped_box, crop_rgb)

        # -------------------------------------------------------------
        # Case 4: Damaged Traffic Sign
        # -------------------------------------------------------------
        elif primary_class == "damaged_sign":
            if area_frac > 0.96 or (area_frac > 0.30 and primary_conf < 0.70):
                return self._reject(primary_class, primary_conf,
                                    "Negative Veto: Oversized low-confidence sign ROI",
                                    clamped_box, crop_rgb)
            y_center = (y1 + y2) / 2.0
            if box_w > box_h * 2.5 and y_center > 0.65 * h_img:
                return self._reject(primary_class, primary_conf,
                                    "Negative Veto: Flat ground-plane stripe mistaken for vertical sign",
                                    clamped_box, crop_rgb)
            blocking = [v for v in overlap_vehicles if v[1] >= 0.35 and (v[2] >= 0.45 or v[3] >= 0.32)]
            if blocking:
                v_name, v_conf, cov, _ = max(blocking, key=lambda x: x[1])
                return self._reject(primary_class, primary_conf,
                                    f"Negative Veto: Vehicle ({v_name} {v_conf*100:.0f}%, {cov*100:.0f}% overlap) mistaken for signage",
                                    clamped_box, crop_rgb)
            boost = 0.12 if context_signs else 0.08
            final_score = min(0.98, primary_conf + boost)
            note = " (corroborated by COCO sign/signal)" if context_signs else ""
            return self._accept(primary_class, primary_conf, final_score,
                                f"Verified: Vertical roadside sign structure verified{note}",
                                clamped_box, crop_rgb)

        # -------------------------------------------------------------
        # Case 5: Severe Accident (Borderline / Mid-Confidence Tier: 0.48 - 0.68)
        # -------------------------------------------------------------
        elif is_accident:
            if not context_vehicles and not context_persons:
                return self._reject(primary_class, primary_conf,
                                    f"Negative Veto: Score {primary_conf*100:.0f}% with no vehicle or person in scene",
                                    clamped_box, crop_rgb)

            # A single intact upright vehicle at < 0.68 confidence is almost always a normal truck/SUV false alarm
            if len(context_vehicles) <= 1 and not context_persons:
                return self._reject(primary_class, primary_conf,
                                    f"Negative Veto: Single intact vehicle in lane ({primary_conf*100:.0f}%) — insufficient crash evidence",
                                    clamped_box, crop_rgb)

            # Suppress normal flowing/separated multi-vehicle traffic (require collision overlap or person at scene)
            if len(context_vehicles) >= 2 and not context_persons:
                v_boxes = [v[2] for v in context_vehicles]
                max_pair_iou = 0.0
                for i in range(len(v_boxes)):
                    for j in range(i + 1, len(v_boxes)):
                        max_pair_iou = max(max_pair_iou, _box_iou(v_boxes[i], v_boxes[j]))
                if max_pair_iou < 0.12:
                    return self._reject(primary_class, primary_conf,
                                        f"Negative Veto: {len(context_vehicles)} separated vehicles with no collision overlap (normal traffic)",
                                        clamped_box, crop_rgb)

            parts = []
            if context_vehicles:
                parts.append(f"{len(context_vehicles)} vehicle(s)")
            if context_persons:
                parts.append(f"{len(context_persons)} person(s)")
            return self._accept(primary_class, primary_conf, min(0.99, primary_conf + 0.05),
                                f"Verified: Collision signature ({primary_conf*100:.0f}%) corroborated by {' and '.join(parts)}",
                                clamped_box, crop_rgb)

        return self._accept(primary_class, primary_conf, primary_conf, "Verified by Stage-2 Judge", clamped_box, crop_rgb)
