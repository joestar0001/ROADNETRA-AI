import os
import json
import math
import queue
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta

import cv2

from operations import estimate_repair
import notifications


# Authority keys shared with every dashboard
AUTHORITY_NAMES = {
    "pwd": "Municipal / State PWD",
    "nhai": "NHAI",
    "hosp": "108 Emergency & Hospital",
    "pol": "Traffic Police",
}
AUTHORITY_STEPS = ["Notified", "Acknowledged", "En route", "Resolved"]

TYPE_META = {
    "pothole": {"category": "pothole", "label": "Pothole", "model": "Model A · Road Infrastructure"},
    "damaged_sign": {"category": "damage", "label": "Damaged Traffic Sign", "model": "Model A · Road Infrastructure"},
    "damaged_divider": {"category": "damage", "label": "Damaged Divider / Crash Barrier", "model": "Model A · Road Infrastructure"},
    "faded_zebra_crossing": {"category": "damage", "label": "Faded Zebra Crossing", "model": "Model A · Road Infrastructure"},
    "severe_accident": {"category": "accident", "label": "Severe Accident", "model": "Model B · Severe Accident"},
}
PRIORITY = {"Critical": "P1", "High": "P2", "Medium": "P3", "Low": "P4"}
SLA_HOURS = {"Critical": 1, "High": 24, "Medium": 72, "Low": 168}
BOX_COLORS = {  # BGR
    "pothole": (48, 59, 255),
    "damaged_sign": (10, 214, 255),
    "damaged_divider": (10, 159, 255),
    "faded_zebra_crossing": (10, 214, 255),
    "severe_accident": (58, 69, 255),
}

TERMINAL_STATUSES = {"Resolved", "Closed", "Rejected"}


def canonical_type(t):
    t = (t or "pothole").lower()
    if "accident" in t:
        return "severe_accident"
    return t if t in TYPE_META else "pothole"


def _iou(a, b):
    """IoU of two normalized [x, y, w, h] boxes."""
    if not a or not b:
        return 0.0
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _haversine_km(lat1, lng1, lat2, lng2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def parse_valid_coords(lat, lng):
    """Validate latitude/longitude pair. Returns (lat, lng) floats or raises ValueError."""
    if isinstance(lat, bool) or isinstance(lng, bool):
        raise ValueError("Invalid boolean GPS coordinate")
    try:
        la = float(lat)
        ln = float(lng)
    except (TypeError, ValueError):
        raise ValueError("GPS latitude and longitude must be valid numbers")
    if not (math.isfinite(la) and math.isfinite(ln)):
        raise ValueError("GPS coordinates must be finite")
    if not (-90.0 <= la <= 90.0 and -180.0 <= ln <= 180.0):
        raise ValueError("GPS coordinates out of geographic bounds")
    if abs(la) < 1e-6 and abs(ln) < 1e-6:
        raise ValueError("Null-island (0, 0) GPS coordinates rejected")
    return round(la, 6), round(ln, 6)


def _derive_origin(source, camera_id):
    src_name = str((source or {}).get("name") or "")
    kind = str((source or {}).get("kind") or "live")
    if src_name.startswith("mobile_") or camera_id == "MOBILE":
        return "mobile_app"
    if kind == "seed":
        return "seed"
    if kind == "manual":
        return "operator"
    if kind == "live":
        return "laptop_camera"
    return "laptop_upload"


class MultiAgencyDispatcher:
    """
    Central Authoritative Incident Engine for Road Rakshak AI.

    Single source of truth backed by SQLite (plus JSON mirror cache):
      - Stores every confirmed incident with shared evidence image paths, GPS, severity & SLA
      - Prevents duplicate incident creation via idempotency keys & geo/spatial-temporal deduplication
      - Tracks multi-authority workflow status & persisted notification deliveries
      - Emits real-time SSE & long-poll change wakeups only after DB persistence
    """

    def __init__(self, data_file=None, evidence_dir=None, cameras_file=None, seed_demo=True,
                 merge_window_infra_min=720, merge_window_accident_min=15, db_file=None):
        base = os.path.dirname(os.path.abspath(__file__))
        self.data_file = data_file or os.path.join(base, "data", "incidents_cache.json")
        self.db_file = db_file or os.path.join(os.path.dirname(self.data_file), "roadnetra.db")
        self.cameras_file = cameras_file or os.path.join(base, "data", "cameras.json")
        self.evidence_dir = evidence_dir or os.path.join(base, "static", "evidence")
        os.makedirs(os.path.dirname(self.data_file), exist_ok=True)
        os.makedirs(self.evidence_dir, exist_ok=True)
        self.merge_window_infra = timedelta(minutes=merge_window_infra_min)
        self.merge_window_accident = timedelta(minutes=merge_window_accident_min)
        self.lock = threading.RLock()
        self._subs_lock = threading.Lock()
        self._subscribers = set()
        self.boot_id = uuid.uuid4().hex[:8]
        self.version = 0
        self._init_db()
        self.cameras = self._load_cameras()
        self.incidents = self._load(seed_demo)

    # ------------------------------------------------------------------ realtime pub/sub
    def subscribe(self):
        q = queue.Queue(maxsize=128)
        with self._subs_lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q):
        with self._subs_lock:
            self._subscribers.discard(q)

    def emit_event(self, event_type, payload):
        msg = {
            "event": event_type,
            "version": self.version,
            "boot_id": self.boot_id,
            "time": datetime.now().isoformat(timespec="seconds"),
            "data": payload,
        }
        with self._subs_lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(msg)
                except Exception:
                    pass

    # ------------------------------------------------------------------ storage (SQLite authoritative + JSON mirror)
    def _connect(self):
        conn = sqlite3.connect(self.db_file, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self):
        try:
            with self._connect() as conn:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS incidents (
                        id TEXT PRIMARY KEY,
                        type TEXT NOT NULL,
                        category TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        priority TEXT NOT NULL,
                        status TEXT NOT NULL,
                        lat REAL,
                        lng REAL,
                        detected_at TEXT,
                        resolved_at TEXT,
                        payload_json TEXT NOT NULL
                    )"""
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents(status)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_incidents_geo ON incidents(lat, lng)")
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )"""
                )
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS idempotency_keys (
                        key TEXT PRIMARY KEY,
                        incident_id TEXT NOT NULL,
                        response_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )"""
                )
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS notifications (
                        id TEXT PRIMARY KEY,
                        incident_id TEXT NOT NULL,
                        authority TEXT NOT NULL,
                        channel TEXT NOT NULL,
                        target TEXT,
                        status TEXT NOT NULL,
                        error TEXT,
                        acked_at TEXT,
                        created_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )"""
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_notif_auth ON notifications(authority, status)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_notif_inc ON notifications(incident_id)")
        except Exception as e:
            print("[DISPATCHER SQLITE INIT ERR]", e)

    def _meta_get(self, key, default=None):
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
                return row[0] if row else default
        except Exception:
            return default

    def _meta_set(self, key, value, conn=None):
        try:
            if conn is not None:
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))
            else:
                with self._connect() as c:
                    c.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))
        except Exception as e:
            print("[DISPATCHER META ERR]", e)

    def get_stream_state(self, default_state):
        raw = self._meta_get("stream_state")
        if not raw:
            return dict(default_state)
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                return {**default_state, **loaded}
        except Exception:
            pass
        return dict(default_state)

    def save_stream_state(self, state):
        with self.lock:
            self._meta_set("stream_state", json.dumps(state))

    def _sync_db(self, conn=None):
        def _write(c):
            c.execute("DELETE FROM incidents")
            c.executemany(
                "INSERT INTO incidents (id, type, category, severity, priority, status, lat, lng, detected_at, resolved_at, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        i["id"], i.get("type", "pothole"), i.get("category", "pothole"),
                        i.get("severity", "Medium"), i.get("priority", "P3"), i.get("status", "Dispatched"),
                        i.get("lat"), i.get("lng"), i.get("detected_at"), i.get("resolved_at"),
                        json.dumps(i),
                    )
                    for i in self.incidents
                ],
            )
            self._meta_set("version", str(self.version), conn=c)

        try:
            if conn is not None:
                _write(conn)
            else:
                with self._connect() as c:
                    _write(c)
        except Exception as e:
            print("[DISPATCHER SQLITE SYNC ERR]", e)

    def _save(self, bump_version=True):
        if bump_version:
            self.version += 1
        self._sync_db()
        tmp = self.data_file + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.incidents, f, indent=2)
            os.replace(tmp, self.data_file)
        except Exception as e:
            print("[DISPATCHER SAVE ERR]", e)

    def _load_cameras(self):
        try:
            with open(self.cameras_file, "r", encoding="utf-8") as f:
                return json.load(f).get("cameras", [])
        except Exception as e:
            print("[DISPATCHER] cameras.json not loaded:", e)
            return []

    def _normalize_loaded_record(self, inc):
        """Backfill standardized fields onto older persisted incidents cleanly."""
        inc.setdefault("incident_id", inc.get("id"))
        if inc.get("lat") is None or inc.get("lng") is None:
            gps = inc.get("gps") or []
            if len(gps) >= 2:
                inc["lat"], inc["lng"] = float(gps[0]), float(gps[1])
        if inc.get("lat") is not None and inc.get("lng") is not None:
            inc["gps"] = [round(float(inc["lat"]), 6), round(float(inc["lng"]), 6)]
        if inc.get("image_url"):
            inc.setdefault("evidence_url", inc["image_url"])
            inc.setdefault("has_evidence", True)
        else:
            inc.setdefault("evidence_url", None)
            inc.setdefault("has_evidence", False)
        inc.setdefault("origin", _derive_origin({"kind": inc.get("source"), "name": inc.get("source_name")}, inc.get("camera_id")))
        inc.setdefault("description", inc.get("judge_reason") or inc.get("title") or "")
        inc.setdefault("updated_at", inc.get("last_seen") or inc.get("detected_at"))
        self._apply_repair_estimate(inc)
        return inc

    def _load(self, seed_demo):
        stored_ver = self._meta_get("version")
        try:
            self.version = max(0, int(stored_ver)) if stored_ver is not None else 0
        except (TypeError, ValueError):
            self.version = 0

        data = []
        # Authoritative source: SQLite first
        if os.path.exists(self.db_file):
            try:
                with self._connect() as conn:
                    rows = conn.execute("SELECT payload_json FROM incidents ORDER BY detected_at DESC").fetchall()
                    data = [json.loads(r[0]) for r in rows]
            except Exception as e:
                print("[DISPATCHER SQLITE LOAD ERR]", e)
                data = []

        # One-time migration from JSON cache only when SQLite is empty
        migrated_from_json = False
        if not data and os.path.exists(self.data_file):
            try:
                with open(self.data_file, "r", encoding="utf-8") as f:
                    json_data = json.load(f) or []
                if json_data:
                    data = json_data
                    migrated_from_json = True
            except Exception:
                data = []

        if data and not all("priority" in i for i in data):
            data = []

        # Preserve citizen/manual/SOS incidents on reload; only drop demo seeds when seed_demo is False
        filtered = data if seed_demo else [i for i in data if i.get("source") != "seed"]
        dropped = len(filtered) != len(data)
        self.incidents = [self._normalize_loaded_record(i) for i in filtered]

        if not self.incidents and seed_demo:
            self.incidents = self._seed()
            self._save(bump_version=True)
        elif migrated_from_json or dropped:
            self._save(bump_version=False)
        elif self.incidents and self.version == 0:
            self.version = 1
            self._meta_set("version", "1")
        return self.incidents

    # ------------------------------------------------------------------ idempotency & notifications
    def get_idempotent(self, key):
        if not key:
            return None
        with self.lock:
            try:
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT incident_id, response_json FROM idempotency_keys WHERE key=?",
                        (str(key),),
                    ).fetchone()
                    if not row:
                        return None
                    inc = self.get_incident(row[0])
                    if inc is None:
                        return None
                    return {"incident_id": row[0], "incident": inc, "response": json.loads(row[1])}
            except Exception:
                return None

    def save_idempotent(self, key, incident_id, response_obj):
        if not key or not incident_id:
            return
        with self.lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO idempotency_keys (key, incident_id, response_json, created_at) VALUES (?, ?, ?, ?)",
                        (str(key), incident_id, json.dumps(response_obj), datetime.now().isoformat(timespec="seconds")),
                    )
            except Exception as e:
                print("[DISPATCHER IDEMPOTENCY SAVE ERR]", e)

    def _save_notifications(self, records):
        if not records:
            return
        try:
            with self._connect() as conn:
                conn.executemany(
                    """INSERT OR REPLACE INTO notifications
                       (id, incident_id, authority, channel, target, status, error, acked_at, created_at, payload_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [
                        (
                            r["id"], r["incident_id"], r["authority"], r["channel"], r.get("target"),
                            r["status"], r.get("error"), r.get("acked_at"), r["created_at"],
                            json.dumps(r["payload"]),
                        )
                        for r in records
                    ],
                )
        except Exception as e:
            print("[DISPATCHER NOTIF SAVE ERR]", e)

    def get_notifications(self, authority=None, incident_id=None, channel=None, unread_only=False, limit=100):
        clauses = []
        args = []
        if authority:
            auth_low = authority.lower()
            if auth_low == "pwd":
                clauses.append("authority IN ('pwd', 'nhai')")
            elif auth_low in ("hosp", "hospital"):
                clauses.append("authority = 'hosp'")
            elif auth_low in ("pol", "police"):
                clauses.append("authority = 'pol'")
            else:
                clauses.append("authority = ?")
                args.append(auth_low)
        if incident_id:
            clauses.append("incident_id = ?")
            args.append(incident_id)
        if channel:
            clauses.append("channel = ?")
            args.append(channel)
        if unread_only:
            clauses.append("acked_at IS NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT id, incident_id, authority, channel, target, status, error, acked_at, created_at, payload_json FROM notifications {where} ORDER BY created_at DESC LIMIT ?"
        args.append(int(limit))
        try:
            with self._connect() as conn:
                rows = conn.execute(sql, tuple(args)).fetchall()
            out = []
            for r in rows:
                out.append({
                    "id": r[0],
                    "incident_id": r[1],
                    "authority": r[2],
                    "channel": r[3],
                    "target": r[4],
                    "status": r[5],
                    "error": r[6],
                    "acked_at": r[7],
                    "created_at": r[8],
                    "payload": json.loads(r[9]),
                })
            return out
        except Exception as e:
            print("[DISPATCHER NOTIF QUERY ERR]", e)
            return []

    def acknowledge_notification(self, notif_id):
        now_iso = datetime.now().isoformat(timespec="seconds")
        with self.lock:
            try:
                with self._connect() as conn:
                    cur = conn.execute(
                        "UPDATE notifications SET acked_at = COALESCE(acked_at, ?) WHERE id = ?",
                        (now_iso, notif_id),
                    )
                    return cur.rowcount > 0
            except Exception as e:
                print("[DISPATCHER NOTIF ACK ERR]", e)
                return False

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _apply_repair_estimate(inc):
        est = estimate_repair(inc)
        if est:
            inc["repair_cost_est"] = est["total"]
            inc["asphalt_tons"] = est["tons"]

    @staticmethod
    def _stamp(inc, authority, old, new, when):
        """Records when each authority reached each step."""
        times = inc.setdefault("authority_times", {}).setdefault(authority, {})
        for s in range(old + 1, new + 1):
            times.setdefault(str(s), when.isoformat(timespec="seconds"))

    def get_camera(self, camera_id):
        for c in self.cameras:
            if c["id"] == camera_id:
                return c
        return None

    def resolve_location(self, ctx, require_explicit_coords=False):
        """Normalize camera/GPS location context without silently defaulting mobile reports to a wrong camera."""
        ctx = ctx or {}
        cam_id_raw = ctx.get("camera_id")
        cam = self.get_camera(cam_id_raw) if cam_id_raw else None
        raw_lat = ctx.get("lat")
        raw_lng = ctx.get("lng")

        has_lat = raw_lat not in (None, "")
        has_lng = raw_lng not in (None, "")
        if has_lat != has_lng:
            raise ValueError("Both GPS latitude and longitude must be provided together")

        if has_lat and has_lng:
            lat, lng = parse_valid_coords(raw_lat, raw_lng)
        elif require_explicit_coords or str(cam_id_raw or "").upper() in ("MOBILE", "GPS", "CUSTOM"):
            raise ValueError("Valid GPS coordinates (lat, lng) are required for mobile or custom hazard reports")
        elif cam:
            lat, lng = float(cam["lat"]), float(cam["lng"])
        else:
            fallback = self.cameras[0] if self.cameras else None
            if not fallback:
                raise ValueError("No camera or GPS coordinates available")
            cam = fallback
            lat, lng = float(cam["lat"]), float(cam["lng"])

        road_type = str(ctx.get("road_type") or (cam["road_type"] if cam else "city")).strip().lower()
        if road_type not in ("city", "state", "national"):
            road_type = "national" if "national" in road_type or "highway" in road_type else ("state" if "state" in road_type else "city")

        loc = {
            "camera_id": cam_id_raw or (cam["id"] if cam else "MOBILE"),
            "road": ctx.get("road") or (cam["road"] if cam else ""),
            "km": ctx.get("km") or (cam["km"] if cam else ""),
            "road_type": road_type,
            "place": ctx.get("place") or (cam["name"] if cam else f"GPS ({lat:.4f}, {lng:.4f})"),
            "lat": lat,
            "lng": lng,
        }
        parts = [loc["place"]]
        if loc["road"]:
            parts.append(loc["road"] + (f" KM {loc['km']}" if loc["km"] else ""))
        loc["location_name"] = ", ".join(p for p in parts if p)
        return loc

    def _next_id(self, when):
        seq = 0
        for inc in self.incidents:
            try:
                seq = max(seq, int(inc["id"].rsplit("-", 1)[1]))
            except (ValueError, IndexError, KeyError):
                pass
        return f"IR-{when:%Y}-{when:%m%d}-{seq + 1:04d}"

    @staticmethod
    def route(defect_type, road_type):
        t = canonical_type(defect_type)
        if t == "severe_accident":
            keys = ["hosp", "pol"] + (["nhai"] if road_type == "national" else [])
            agency = "108 Emergency & Hospital Trauma · Traffic Police" + (" · NHAI" if road_type == "national" else "")
            return keys, agency
        if road_type == "national":
            keys, agency = ["nhai", "pwd", "pol"], "NHAI · PWD Highway Division · Traffic Police"
        elif road_type == "state":
            keys, agency = ["pwd", "pol"], "State PWD · Traffic Police"
        else:
            keys, agency = ["pwd", "pol"], "Municipality & PWD · Traffic Police"
        return keys, agency

    @staticmethod
    def score_severity(defect_type, conf, area_frac, road_type):
        t = canonical_type(defect_type)
        highway = 10 if road_type == "national" else 0
        if t == "severe_accident":
            score = 90 + conf * 10
        elif t == "pothole":
            score = 35 + conf * 30 + min(20.0, area_frac * 800) + highway
        elif t == "damaged_divider":
            score = 55 + conf * 25 + highway
        elif t == "damaged_sign":
            score = 35 + conf * 25 + highway / 2
        else:  # faded zebra crossing
            score = 30 + conf * 25 + (10 if road_type == "city" else 0)
        score = round(min(100.0 if t == "severe_accident" else 89.0, score), 1)
        if score >= 90:
            sev = "Critical"
        elif score >= 68:
            sev = "High"
        elif score >= 45:
            sev = "Medium"
        else:
            sev = "Low"
        return sev, score

    def _save_evidence(self, inc_id, frame, box_px, label, color):
        """
        Save raw uploaded frame, bounding-box annotated frame, and tight crop to shared evidence storage.
        Returns (frame_url, crop_url, raw_url).
        """
        if frame is None:
            return None, None, None
        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            raise ValueError("Cannot save empty evidence frame")

        raw_name = f"{inc_id}_raw.jpg"
        frame_name = f"{inc_id}_frame.jpg"
        raw_path = os.path.join(self.evidence_dir, raw_name)
        frame_path = os.path.join(self.evidence_dir, frame_name)

        if not cv2.imwrite(raw_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
            raise OSError(f"Failed writing raw evidence image {raw_path}")

        crop_url = None
        annotated = frame.copy()
        if box_px is not None:
            x1, y1, x2, y2 = [int(v) for v in box_px]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                pad_x, pad_y = int((x2 - x1) * 0.15), int((y2 - y1) * 0.15)
                crop = frame[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)]
                crop_name = f"{inc_id}_crop.jpg"
                crop_path = os.path.join(self.evidence_dir, crop_name)
                if cv2.imwrite(crop_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88]):
                    crop_url = f"/static/evidence/{crop_name}"
                thick = max(2, int(round(min(w, h) / 220)))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thick)
                scale = max(0.5, min(w, h) / 900)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick - 1))
                ty = y1 - 8 if y1 - th - 12 > 0 else y2 + th + 12
                cv2.rectangle(annotated, (x1, ty - th - 8), (x1 + tw + 10, ty + 6), color, -1)
                cv2.putText(annotated, label, (x1 + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(1, thick - 1), cv2.LINE_AA)

        if not cv2.imwrite(frame_path, annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 86]):
            raise OSError(f"Failed writing annotated evidence image {frame_path}")

        return f"/static/evidence/{frame_name}", crop_url or f"/static/evidence/{frame_name}", f"/static/evidence/{raw_name}"

    def _find_duplicate(self, t, loc, source, bbox, video_time, stream_id, now):
        src_name = str(source.get("name") or "")
        is_mobile_geo = src_name.startswith("mobile_") or loc.get("camera_id") in ("MOBILE", "GPS", "CUSTOM")
        win = self.merge_window_accident if t == "severe_accident" else self.merge_window_infra

        for inc in self.incidents:
            if inc.get("status") in TERMINAL_STATUSES or inc.get("type") != t:
                continue
            try:
                age = now - datetime.fromisoformat(inc.get("last_seen") or inc["detected_at"])
            except Exception:
                continue
            if age > win:
                continue

            # Within a single uploaded video session, deduplicate spatially by box/timestamp so distinct hazards don't collapse
            if stream_id and inc.get("stream_id") == stream_id:
                same_spot = _iou(inc.get("bbox"), bbox) >= 0.2
                if video_time is not None and inc.get("video_time_s") is not None:
                    if abs(float(inc["video_time_s"]) - float(video_time)) <= 2.0 and same_spot:
                        return inc
                elif same_spot:
                    return inc
                continue

            # Mobile/custom/GPS reports (images, videos, SOS) must match within 50m GPS proximity — never collapse distinct locations!
            if is_mobile_geo or str(inc.get("source_name") or "").startswith("mobile_") or inc.get("camera_id") in ("MOBILE", "GPS", "CUSTOM"):
                if (
                    inc.get("lat") is not None and inc.get("lng") is not None
                    and loc.get("lat") is not None and loc.get("lng") is not None
                ):
                    if _haversine_km(float(inc["lat"]), float(inc["lng"]), float(loc["lat"]), float(loc["lng"])) <= 0.05:
                        return inc
                continue

            # Fixed CCTV camera feeds match per camera_id + source_name
            if inc.get("camera_id") != loc["camera_id"] or inc.get("source_name") != source.get("name"):
                continue
            if t == "severe_accident":
                return inc
            same_spot = _iou(inc.get("bbox"), bbox) >= 0.2
            if source.get("kind") == "video" and video_time is not None and inc.get("video_time_s") is not None:
                if abs(float(inc["video_time_s"]) - float(video_time)) <= 2.0 and same_spot:
                    return inc
            elif same_spot:
                return inc
        return None

    # ------------------------------------------------------------------ public API
    def create_incident(self, defect_type, conf, frame=None, box_px=None, location=None, source=None,
                        frames_confirmed=1, judge_reason="", video_time=None, stream_id=None,
                        description=None, idempotency_key=None):
        """Creates (or merges into) an incident, persists it, sends notifications, and broadcasts events."""
        if idempotency_key:
            cached = self.get_idempotent(idempotency_key)
            if cached:
                return cached["incident"], False

        t = canonical_type(defect_type)
        meta = TYPE_META[t]
        loc = location if location and "location_name" in location else self.resolve_location(location)
        source = source or {"kind": "live", "name": f"live:{loc['camera_id']}"}
        now = datetime.now()
        now_iso = now.isoformat(timespec="seconds")

        bbox, area_frac = None, 0.0
        if frame is not None and box_px is not None:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = box_px
            bbox = [round(max(0.0, x1 / w), 4), round(max(0.0, y1 / h), 4),
                    round(min(1.0, (x2 - x1) / w), 4), round(min(1.0, (y2 - y1) / h), 4)]
            area_frac = bbox[2] * bbox[3]

        with self.lock:
            dup = self._find_duplicate(t, loc, source, bbox, video_time, stream_id, now)
            if dup is not None:
                dup["merged_count"] = dup.get("merged_count", 0) + 1
                dup["last_seen"] = now_iso
                dup["updated_at"] = now_iso
                dup["frames_confirmed"] = max(dup.get("frames_confirmed", 1), frames_confirmed)
                if conf > dup.get("confidence", 0):
                    dup["confidence"] = round(float(conf), 3)
                    dup["confidence_pct"] = round(float(conf) * 100, 1)
                # Upgrade missing or lower-confidence visual evidence when a new frame arrives
                if frame is not None and (not dup.get("has_evidence") or conf >= dup.get("confidence", 0)):
                    label = f"{meta['label'].upper()} {conf*100:.0f}%"
                    frame_url, crop_url, raw_url = self._save_evidence(dup["id"], frame, box_px, label, BOX_COLORS.get(t, (0, 200, 255)))
                    dup["image_url"] = frame_url
                    dup["evidence_url"] = frame_url
                    dup["raw_image_url"] = raw_url
                    dup["crop_url"] = crop_url
                    dup["has_evidence"] = True
                dup["action_history"].append({
                    "time": now.strftime("%I:%M %p"),
                    "action": f"Duplicate detection merged (seen again at {conf*100:.1f}% confidence)"
                })
                self._save()
                self.emit_event("incident.merged", self.public_hazard_view(dup))
                if idempotency_key:
                    self.save_idempotent(idempotency_key, dup["id"], {"incident": dup, "merged": True})
                return dup, True

            inc_id = self._next_id(now)
            sev, score = self.score_severity(t, conf, area_frac, loc["road_type"])
            keys, agency = self.route(t, loc["road_type"])
            label = f"{meta['label'].upper()} {conf*100:.0f}%"
            frame_url, crop_url, raw_url = self._save_evidence(inc_id, frame, box_px, label, BOX_COLORS.get(t, (0, 200, 255)))

            now_str = now.strftime("%I:%M %p")
            sla_h = SLA_HOURS[sev]
            src_kind = source.get("kind", "live")
            src_label = {"video": "uploaded video", "image": "mobile/uploaded image", "live": "live camera", "manual": "manual report"}.get(src_kind, "camera")
            origin = _derive_origin(source, loc["camera_id"])
            reason = judge_reason or "Verified by Stage-2 Judge"
            desc = description or f"{meta['label']} detected via {src_label} at {loc['location_name']} ({conf*100:.1f}% confidence). {reason}."

            incident = {
                "id": inc_id,
                "incident_id": inc_id,
                "type": t,
                "category": meta["category"],
                "model": meta["model"],
                "title": f"{meta['label']} · {loc['place']}",
                "description": desc,
                "severity": sev,
                "priority": PRIORITY[sev],
                "severity_score": score,
                "confidence": round(float(conf), 3),
                "confidence_pct": round(float(conf) * 100, 1),
                "frames_confirmed": int(frames_confirmed),
                "location_name": loc["location_name"],
                "place": loc["place"],
                "road": loc["road"],
                "km": loc["km"],
                "road_type": loc["road_type"],
                "camera_id": loc["camera_id"],
                "gps": [loc["lat"], loc["lng"]],
                "lat": loc["lat"],
                "lng": loc["lng"],
                "source": src_kind,
                "source_name": source.get("name"),
                "origin": origin,
                "stream_id": stream_id,
                "video_time_s": round(float(video_time), 2) if video_time is not None else None,
                "bbox": bbox,
                "detected_at": now_iso,
                "last_seen": now_iso,
                "updated_at": now_iso,
                "timestamp": f"Today, {now_str}",
                "assigned_agency": agency,
                "authorities": keys,
                "authority_status": {k: 0 for k in keys},
                "status": "Dispatched",
                "sla_hours": sla_h,
                "sla_due": (now + timedelta(hours=sla_h)).isoformat(timespec="seconds"),
                "verified_by_judge": True,
                "judge_reason": reason,
                "image_url": frame_url,
                "evidence_url": frame_url,
                "raw_image_url": raw_url,
                "crop_url": crop_url,
                "has_evidence": bool(frame_url),
                "merged_count": 0,
                "notifications": [],
                "notification_summary": {},
                "action_history": [
                    {"time": now_str, "action": f"{meta['model']} detected {meta['label'].lower()} on {src_label} "
                                                f"({conf*100:.1f}% confidence, {frames_confirmed} frame(s))"},
                    {"time": now_str, "action": f"Judge: {reason}"},
                    {"time": now_str, "action": f"{PRIORITY[sev]} {sev} · routed to {agency} · SLA {sla_h} h"},
                ],
            }
            if t == "severe_accident":
                incident["ambulance_eta_mins"] = None
            else:
                self._apply_repair_estimate(incident)

            # 1. Persist incident BEFORE external delivery/broadcast
            self.incidents.insert(0, incident)
            self._save(bump_version=False)

            # 2. Dispatch real notifications (skip fake alerts only during demo seeding)
            if src_kind != "seed":
                notif_records, notif_summary = notifications.dispatch_notifications(incident, "incident.created")
                self._save_notifications(notif_records)
                incident["notifications"] = [
                    {
                        "id": r["id"],
                        "authority": r["authority"],
                        "channel": r["channel"],
                        "status": r["status"],
                        "error": r["error"],
                        "created_at": r["created_at"],
                    }
                    for r in notif_records
                ]
                incident["notification_summary"] = notif_summary
                incident["action_history"].append({
                    "time": now_str,
                    "action": (
                        f"Authority notifications: {notif_summary['in_app_delivered']} portal inbox delivered"
                        + (f", {notif_summary['external_delivered']} external delivered" if notif_summary["external_delivered"] else "")
                        + (f", {notif_summary['external_failed']} external failed" if notif_summary["external_failed"] else "")
                    ),
                })

            # 3. Final persisted commit (bumps version) BEFORE SSE broadcasts
            self._save(bump_version=True)
            if idempotency_key:
                self.save_idempotent(idempotency_key, incident["id"], {"incident": incident, "merged": False})

            if src_kind != "seed":
                self.emit_event("incident.created", self.public_hazard_view(incident))
            return incident, False

    def add_live_detection(self, defect_type, conf, crop_rgb=None, location_name=None, gps=None, judge_reason="",
                           camera_id=None, road_type=None, source_name="manual", description=None, idempotency_key=None):
        ctx = {"camera_id": camera_id}
        if gps is not None:
            ctx.update({"lat": gps[0], "lng": gps[1]})
        if location_name:
            ctx["place"] = location_name
        if road_type:
            ctx["road_type"] = road_type
        frame = None
        if crop_rgb is not None:
            try:
                frame = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
            except Exception:
                frame = crop_rgb
        inc, _ = self.create_incident(
            defect_type, float(conf), frame=frame, location=ctx,
            source={"kind": "manual", "name": source_name or "manual"},
            judge_reason=judge_reason, description=description, idempotency_key=idempotency_key,
        )
        return inc

    def clear_all(self, seed_demo=False):
        """Reset all incidents, SQLite store, notifications, and generated evidence."""
        with self.lock:
            self.incidents = self._seed() if seed_demo else []
            if os.path.isdir(self.evidence_dir):
                for fname in os.listdir(self.evidence_dir):
                    if fname.startswith("IR-"):
                        try:
                            os.remove(os.path.join(self.evidence_dir, fname))
                        except OSError:
                            pass
            try:
                with self._connect() as conn:
                    conn.execute("DELETE FROM notifications")
                    conn.execute("DELETE FROM idempotency_keys")
                    conn.execute("DELETE FROM meta WHERE key = 'stream_state'")
            except Exception as e:
                print("[DISPATCHER CLEAR ERR]", e)
            self._save(bump_version=True)
            self.emit_event("incidents.reset", {"version": self.version, "count": len(self.incidents)})
            return len(self.incidents)

    def get_all_incidents(self):
        with self.lock:
            return list(self.incidents)

    def get_incident(self, incident_id):
        with self.lock:
            for inc in self.incidents:
                if inc["id"] == incident_id:
                    return inc
            return None

    def get_incidents_by_agency(self, agency_prefix):
        with self.lock:
            return [inc for inc in self.incidents if agency_prefix.lower() in inc.get("assigned_agency", "").lower()]

    def _overall_status(self, inc):
        if inc.get("status") == "Rejected":
            return "Rejected"
        steps = list(inc.get("authority_status", {}).values())
        if steps and all(s >= 3 for s in steps):
            return "Resolved"
        if any(s >= 2 for s in steps):
            return "Crew En Route"
        if any(s >= 1 for s in steps):
            return "Acknowledged"
        return "Dispatched"

    def advance_authority(self, incident_id, authority, step=None, note=""):
        with self.lock:
            inc = self.get_incident(incident_id)
            if not inc or authority not in inc.get("authority_status", {}):
                return None
            cur = inc["authority_status"][authority]
            new = min(3, max(0, int(step) if step is not None else cur + 1))
            now = datetime.now()
            now_iso = now.isoformat(timespec="seconds")
            self._stamp(inc, authority, cur, new, now)
            inc["authority_status"][authority] = new

            # For physical infrastructure defects, repair completion by road maintenance resolves the hazard for citizens & police too
            if inc.get("category") != "accident":
                maint_keys = [k for k in ("pwd", "nhai") if k in inc["authority_status"]]
                if maint_keys and all(inc["authority_status"][k] >= 3 for k in maint_keys) and "pol" in inc["authority_status"]:
                    pol_cur = inc["authority_status"]["pol"]
                    if pol_cur < 3:
                        self._stamp(inc, "pol", pol_cur, 3, now)
                        inc["authority_status"]["pol"] = 3
                        inc["action_history"].append({
                            "time": now.strftime("%I:%M %p"),
                            "action": "Traffic Police: Resolved (auto-cleared after PWD/NHAI repair completion)"
                        })

            inc["status"] = self._overall_status(inc)
            inc["updated_at"] = now_iso
            inc["action_history"].append({
                "time": now.strftime("%I:%M %p"),
                "action": f"{AUTHORITY_NAMES.get(authority, authority)}: {AUTHORITY_STEPS[new]}" + (f" ({note})" if note else "")
            })
            if inc["status"] == "Resolved":
                inc["resolved_at"] = now_iso
            self._save(bump_version=True)
            evt = "incident.resolved" if inc["status"] == "Resolved" else "incident.updated"
            self.emit_event(evt, self.public_hazard_view(inc))
            return inc

    def update_incident_status(self, incident_id, new_status, note="", authorities=None):
        """Status update supporting full unified lifecycle across portals, laptop & mobile."""
        with self.lock:
            inc = self.get_incident(incident_id)
            if not inc:
                return False
            low = str(new_status or "").strip().lower()
            now = datetime.now()
            now_iso = now.isoformat(timespec="seconds")

            if "reject" in low or "false alarm" in low or "revok" in low:
                inc["status"] = "Rejected"
                inc["rejected_at"] = now_iso
                inc["resolved_at"] = now_iso
                inc["updated_at"] = now_iso
                for k, v in list(inc.get("authority_status", {}).items()):
                    self._stamp(inc, k, v, 3, now)
                    inc["authority_status"][k] = 3
                inc["action_history"].append({
                    "time": now.strftime("%I:%M %p"),
                    "action": f"Status updated to Rejected" + (f" ({note})" if note else ""),
                })
                self._save(bump_version=True)
                self.emit_event("incident.resolved", self.public_hazard_view(inc))
                return True

            if "resolv" in low or "closed" in low or "fixed" in low or "complet" in low:
                target = 3
                canonical_label = "Closed" if "closed" in low else "Resolved"
            elif "progress" in low or "route" in low or "repair" in low or "crew" in low:
                target = 2
                canonical_label = "In Progress" if "progress" in low else new_status
            elif "assign" in low or "ack" in low or "verif" in low or "dispatch" in low:
                target = 1 if ("assign" in low or "ack" in low or "dispatch" in low or low == "verified") else 0
                canonical_label = "Assigned" if "assign" in low else new_status
            elif "report" in low:
                target = 0
                canonical_label = "Reported"
            else:
                target = 1
                canonical_label = new_status

            steps = inc.setdefault("authority_status", {})
            keys = [k for k in (authorities or steps.keys()) if k in steps] or list(steps.keys())
            for k in keys:
                if target >= steps[k]:
                    self._stamp(inc, k, steps[k], target, now)
                    steps[k] = target

            if inc.get("category") != "accident":
                maint_keys = [k for k in ("pwd", "nhai") if k in steps]
                if maint_keys and all(steps[k] >= 3 for k in maint_keys) and "pol" in steps and steps["pol"] < 3:
                    self._stamp(inc, "pol", steps["pol"], 3, now)
                    steps["pol"] = 3

            overall = self._overall_status(inc)
            if target >= 3 and overall == "Resolved":
                inc["status"] = canonical_label
                inc["resolved_at"] = now_iso
            elif target < 3:
                inc["status"] = canonical_label
            else:
                inc["status"] = overall
            inc["updated_at"] = now_iso
            who = ", ".join(AUTHORITY_NAMES.get(k, k) for k in keys)
            action_text = f"{who}: status '{inc['status']}'" + (f" ({note})" if note else "")
            inc["action_history"].append({"time": now.strftime("%I:%M %p"), "action": action_text})
            self._save(bump_version=True)
            evt = "incident.resolved" if inc["status"] in TERMINAL_STATUSES else "incident.updated"
            self.emit_event(evt, self.public_hazard_view(inc))
            return True

    @staticmethod
    def public_hazard_view(inc, user_lat=None, user_lng=None):
        """Sanitized public payload for mobile maps & SSE (no internal PII/fleet unit details)."""
        lat, lng = inc.get("lat"), inc.get("lng")
        dist = None
        if user_lat is not None and user_lng is not None and lat is not None and lng is not None:
            dist = round(_haversine_km(float(user_lat), float(user_lng), float(lat), float(lng)), 2)
        conf_pct = inc.get("confidence_pct", 0)
        img = inc.get("image_url")
        return {
            "id": inc["id"],
            "incident_id": inc["id"],
            "type": inc.get("type", "pothole"),
            "category": inc.get("category", "pothole"),
            "title": str(inc.get("title", "")).replace("[Sample] ", ""),
            "description": inc.get("description", ""),
            "severity": inc.get("severity", "Medium"),
            "priority": inc.get("priority", "P3"),
            "severity_score": inc.get("severity_score", 0),
            "confidence": inc.get("confidence", round(float(conf_pct) / 100.0, 3)),
            "confidence_pct": conf_pct,
            "frames_confirmed": inc.get("frames_confirmed", 1),
            "status": inc.get("status", "Dispatched"),
            "lat": lat,
            "lng": lng,
            "gps": [lat, lng] if lat is not None and lng is not None else None,
            "location_name": inc.get("location_name", ""),
            "road": inc.get("road", ""),
            "road_type": inc.get("road_type", "city"),
            "place": inc.get("place", ""),
            "camera_id": inc.get("camera_id", ""),
            "sla_hours": inc.get("sla_hours", 72),
            "assigned_agency": inc.get("assigned_agency", ""),
            "authorities": inc.get("authorities", []),
            "verified_by_judge": bool(inc.get("verified_by_judge", True)),
            "judge_reason": inc.get("judge_reason", ""),
            "image_url": img,
            "evidence_url": img,
            "raw_image_url": inc.get("raw_image_url"),
            "crop_url": inc.get("crop_url"),
            "has_evidence": bool(inc.get("has_evidence", bool(img))),
            "source": inc.get("source", "live"),
            "origin": inc.get("origin") or _derive_origin({"kind": inc.get("source"), "name": inc.get("source_name")}, inc.get("camera_id")),
            "notification_summary": inc.get("notification_summary") or {},
            "detected_at": inc.get("detected_at"),
            "last_seen": inc.get("last_seen"),
            "updated_at": inc.get("updated_at"),
            "resolved_at": inc.get("resolved_at"),
            "rejected_at": inc.get("rejected_at"),
            "timestamp": inc.get("timestamp", ""),
            "distance_km": dist,
        }

    def get_public_hazards(self, user_lat=None, user_lng=None, radius_km=None, itype=None, include_resolved=False):
        with self.lock:
            items = list(self.incidents)
        out = []
        for i in items:
            if i.get("status") == "Rejected":
                continue
            if not include_resolved and i.get("status") in TERMINAL_STATUSES:
                continue
            if itype and itype != "all" and i.get("type") != itype and i.get("category") != itype:
                continue
            view = self.public_hazard_view(i, user_lat, user_lng)
            if radius_km is not None and view["distance_km"] is not None and view["distance_km"] > float(radius_km):
                continue
            out.append(view)
        if user_lat is not None and user_lng is not None:
            out.sort(key=lambda x: (x["distance_km"] is None, x["distance_km"] or 0))
        return out

    def get_summary_metrics(self):
        with self.lock:
            inc = list(self.incidents)
        agency = lambda i: i.get("assigned_agency", "").lower()
        now = datetime.now()
        overdue = 0
        for i in inc:
            try:
                if i.get("status") not in TERMINAL_STATUSES and datetime.fromisoformat(i["sla_due"]) < now:
                    overdue += 1
            except Exception:
                pass
        return {
            "total_incidents": len(inc),
            "critical_incidents": sum(1 for i in inc if i.get("severity") == "Critical"),
            "active_interventions": sum(1 for i in inc if i.get("status") in ("Acknowledged", "Assigned", "Crew En Route", "In Progress", "Under Repair")),
            "resolved_incidents": sum(1 for i in inc if i.get("status") in ("Resolved", "Closed")),
            "new_incidents": sum(1 for i in inc if i.get("status") in ("Dispatched", "Reported", "Verified")),
            "overdue_incidents": overdue,
            "accidents": sum(1 for i in inc if i.get("type") == "severe_accident"),
            "potholes": sum(1 for i in inc if i.get("type") == "pothole"),
            "road_damage": sum(1 for i in inc if i.get("category") == "damage"),
            "pwd_tickets": sum(1 for i in inc if "pwd" in agency(i) or "nhai" in agency(i) or "municipality" in agency(i)),
            "hospital_tickets": sum(1 for i in inc if "hospital" in agency(i)),
            "police_tickets": sum(1 for i in inc if "police" in agency(i)),
        }

    # ------------------------------------------------------------------ demo seed
    def _seed(self):
        samples = [
            ("severe_accident", 0.94, "CAM-084", "accident_1.jpg", "Verified: multi-vehicle collision with lane blockage", 25),
            ("pothole", 0.88, "CAM-071", "pothole_1.jpg", "Verified: road surface asphalt cavity & depression", 70),
            ("damaged_divider", 0.84, "CAM-112", "guardrail_1.jpg", "Verified: median guardrail structural deflection", 110),
            ("damaged_sign", 0.91, "CAM-130", "sign_1.jpg", "Verified: vertical signage bent at 45 degrees", 150),
            ("faded_zebra_crossing", 0.79, "CAM-130", "zebra_1.jpg", "Verified: crosswalk paint degradation in high-footfall zone", 200),
        ]
        self.incidents = []
        base_time = datetime.now()
        for t, conf, cam_id, img, why, mins_ago in samples:
            inc, _ = self.create_incident(t, conf, location={"camera_id": cam_id},
                                          source={"kind": "seed", "name": f"seed:{t}"}, judge_reason=why)
            when = base_time - timedelta(minutes=mins_ago)
            inc["detected_at"] = inc["last_seen"] = inc["updated_at"] = when.isoformat(timespec="seconds")
            inc["timestamp"] = f"Today, {when:%I:%M %p}"
            inc["sla_due"] = (when + timedelta(hours=inc["sla_hours"])).isoformat(timespec="seconds")
            inc["image_url"] = inc["evidence_url"] = inc["crop_url"] = inc["raw_image_url"] = f"/static/evidence/{img}"
            inc["has_evidence"] = True
            inc["title"] = "[Sample] " + inc["title"]
            for h in inc["action_history"]:
                h["time"] = f"{when:%I:%M %p}"
        self.incidents.sort(key=lambda i: i["detected_at"], reverse=True)
        return self.incidents
