import base64
import os
import json
import queue
import tempfile
import time
import shutil
import subprocess
from datetime import datetime

import cv2
from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

import config
import operations
from dispatcher import MultiAgencyDispatcher, AUTHORITY_NAMES, AUTHORITY_STEPS, parse_valid_coords
from pipelines import ModelHub, DetectionService, decode_frame, decode_image_bytes

BASE_DIR = config.BASE_DIR
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MOBILE_DIR = os.path.join(BASE_DIR, "mobile")

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024  # 1 GB uploads

dispatcher = MultiAgencyDispatcher(seed_demo=config.SEED_DEMO_INCIDENTS,
                                   merge_window_infra_min=config.MERGE_WINDOW_INFRA_MIN,
                                   merge_window_accident_min=config.MERGE_WINDOW_ACCIDENT_MIN)
hub = ModelHub()
service = DetectionService(hub, dispatcher)

DEFAULT_STREAM_STATE = {
    "vms_text": "CAUTION: ROAD HAZARD AHEAD - REDUCE SPEED TO 30 KM/H",
    "green_wave_active": False,
}
# Shared operator state (VMS board, green wave) persisted in SQLite meta
stream_state = dispatcher.get_stream_state(DEFAULT_STREAM_STATE)


@app.before_request
def handle_api_preflight():
    if request.method == "OPTIONS" and (request.path.startswith("/api/") or request.path.startswith("/static/")):
        return Response(status=204)


@app.after_request
def add_cache_headers(response):
    if request.path.startswith("/api/") or request.path in ("/config.js",) or response.mimetype == "text/html":
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    if request.path.startswith("/api/") or request.path.startswith("/static/"):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Idempotency-Key"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


def _html(name):
    return send_from_directory(BASE_DIR, name, mimetype="text/html")


# -------------------------------------------------------------
# Pages
# -------------------------------------------------------------
@app.route("/")
def index():
    return _html("RoadNetra AI.html")


@app.route("/pwd")
def pwd_dashboard():
    return _html("RoadNetra_PWD.html")


@app.route("/hospital")
def hospital_dashboard():
    return _html("RoadNetra_Hospital.html")


@app.route("/police")
def police_dashboard():
    return _html("RoadNetra_Police.html")


@app.route("/frontend")
def frontend_redirect():
    return Response(status=302, headers={"Location": "/frontend/"})


@app.route("/frontend/")
@app.route("/frontend/<path:filename>")
def serve_frontend(filename="index.html"):
    if os.path.basename(filename).startswith(".env"):
        return Response(status=404)
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/mobile")
def mobile_redirect():
    return Response(status=302, headers={"Location": "/mobile/"})


@app.route("/citizen")
def citizen_portal():
    return _html("RoadNetra_Citizen.html")


@app.route("/mobile/")
@app.route("/mobile/<path:filename>")
def serve_mobile(filename="index.html"):
    return send_from_directory(MOBILE_DIR, filename)


# -------------------------------------------------------------
# Config shared with every page (live map provider + key from frontend/.env)
# -------------------------------------------------------------
def _public_config():
    cfg = config.frontend_config()
    cfg["cameras"] = dispatcher.cameras
    cfg["authorities"] = AUTHORITY_NAMES
    cfg["authoritySteps"] = AUTHORITY_STEPS
    cfg["modelA"] = MODEL_A_CARD
    cfg["modelB"] = MODEL_B_CARD
    return cfg


@app.route("/api/config")
def api_config():
    return jsonify(_public_config())


@app.route("/config.js")
def config_js():
    body = "window.RN_CONFIG = " + json.dumps(_public_config()) + ";"
    return Response(body, mimetype="application/javascript")


@app.route("/api/health")
def api_health():
    return jsonify({
        "ok": True,
        "time": datetime.now().isoformat(timespec="seconds"),
        "version": dispatcher.version,
        "boot_id": dispatcher.boot_id,
        "incidents": len(dispatcher.incidents),
        **hub.info(),
    })


@app.route("/api/cameras")
def api_cameras():
    return jsonify(dispatcher.cameras)


# -------------------------------------------------------------
# Detection: Model B (accident, every frame) and Model A (infrastructure, ~1 FPS)
# -------------------------------------------------------------
@app.route("/api/stream/start", methods=["POST"])
def api_stream_start():
    data = request.json or {}
    try:
        s = service.start_session(data.get("mode", "video"), data.get("source_name"), data.get("location"))
        return jsonify({"stream_id": s.id, "mode": s.mode, "location": s.location})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/stream/<stream_id>/summary")
def api_stream_summary(stream_id):
    out = service.summary(stream_id)
    return (jsonify(out), 200) if out else (jsonify({"error": "unknown stream"}), 404)


@app.route("/api/detect/accident", methods=["POST"])
def api_detect_accident():
    try:
        return jsonify(service.detect("accident", request.json or {}))
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/detect/infra", methods=["POST"])
def api_detect_infra():
    try:
        return jsonify(service.detect("infra", request.json or {}))
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/detect", methods=["POST"])
def api_detect():
    """Runs all models on one frame (used for single images and older clients)."""
    data = request.json or {}
    data.setdefault("mode", "image")
    try:
        out = service.detect("both", data)
        out["candidates"] = out["detections"]  # legacy key
        return jsonify(out)
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/tracker/reset", methods=["POST"])
def api_tracker_reset():
    return jsonify({"success": True, "message": "Streams are isolated; start a new one with /api/stream/start"})


@app.route("/api/upload_video", methods=["POST"])
def api_upload_video():
    if "video" not in request.files:
        return jsonify({"success": False, "error": "No video file provided"}), 400
    file = request.files["video"]
    if file.filename == "":
        return jsonify({"success": False, "error": "Empty filename"}), 400
    upload_dir = os.path.join(app.static_folder, "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    stamp = int(time.time())
    ext = os.path.splitext(file.filename)[1].lower() or ".mp4"
    raw_path = os.path.join(upload_dir, f"uploaded_{stamp}{ext}")
    file.save(raw_path)
    filename = os.path.basename(raw_path)
    # Browsers only decode H.264/VP8/VP9/AV1. Transcode anything else with ffmpeg when it is installed.
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        out_path = os.path.join(upload_dir, f"uploaded_{stamp}_h264.mp4")
        try:
            subprocess.run([ffmpeg, "-v", "error", "-y", "-i", raw_path, "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "23", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                            "-movflags", "+faststart", "-an", out_path], check=True, timeout=900)
            os.remove(raw_path)
            filename = os.path.basename(out_path)
        except Exception as e:
            print("[UPLOAD] ffmpeg transcode failed, serving original:", e)
    return jsonify({"success": True, "video_url": f"/static/uploads/{filename}", "filename": file.filename,
                    "transcoded": filename.endswith("_h264.mp4")})


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(os.path.join(FRONTEND_DIR, "assets", "img"), "logo-mark.svg", mimetype="image/svg+xml")


# -------------------------------------------------------------
# Incidents (shared by the main dashboard, the design-system frontend and the 3 portals)
# -------------------------------------------------------------
@app.route("/api/incidents", methods=["GET"])
def api_incidents():
    agency = request.args.get("agency")
    status = request.args.get("status")
    itype = request.args.get("type")
    incidents = dispatcher.get_all_incidents()
    if agency and agency != "all":
        key = {"pwd": "pwd", "nhai": "nhai", "hospital": "hospital", "hosp": "hospital", "police": "police", "pol": "police"}.get(agency.lower(), agency.lower())
        incidents = [i for i in incidents if key in i.get("assigned_agency", "").lower()]
    if status and status != "all":
        incidents = [i for i in incidents if i.get("status", "").lower() == status.lower()]
    if itype and itype != "all":
        incidents = [i for i in incidents if i.get("type") == itype or i.get("category") == itype]
    return jsonify(incidents)


@app.route("/api/incidents/<incident_id>", methods=["GET"])
def api_incident_get(incident_id):
    inc = dispatcher.get_incident(incident_id)
    if not inc:
        return jsonify({"error": "not found"}), 404
    out = dict(inc)
    out["notifications"] = dispatcher.get_notifications(incident_id=incident_id)
    return jsonify(out), 200


@app.route("/api/incidents/<incident_id>/action", methods=["POST"])
def api_incident_action(incident_id):
    data = request.json or {}
    authorities = [a.strip() for a in str(data.get("authority") or "").split(",") if a.strip()]
    if authorities and not data.get("status"):
        # Advance every listed authority that this incident is routed to (e.g. "pwd,nhai")
        inc = None
        for a in authorities:
            inc = dispatcher.advance_authority(incident_id, a, data.get("step"), data.get("note", "")) or inc
        code = 200 if inc is not None else 404
        return jsonify({"success": inc is not None, "id": incident_id, "incident": inc,
                        "status": inc["status"] if inc else None}), code
    new_status = data.get("status", "Under Repair")
    note = data.get("note", "Action executed via Command Portal")
    success = dispatcher.update_incident_status(incident_id, new_status, note, authorities or None)
    inc = dispatcher.get_incident(incident_id)
    return jsonify({"success": success, "id": incident_id, "status": inc["status"] if inc else new_status, "incident": inc}), (200 if success else 404)


@app.route("/api/incidents/create", methods=["POST"])
def api_incident_create():
    data = request.json or {}
    idem_key = request.headers.get("X-Idempotency-Key") or data.get("idempotency_key")
    if idem_key:
        cached = dispatcher.get_idempotent(idem_key)
        if cached:
            return jsonify({"success": True, "incident": cached["incident"], "duplicate_prevented": True})

    gps = data.get("gps")
    lat = lng = None
    if isinstance(gps, (list, tuple)) and len(gps) >= 2:
        lat, lng = gps[0], gps[1]
    elif isinstance(data.get("coords"), dict):
        c = data["coords"]
        lat, lng = c.get("latitude"), c.get("longitude")
    elif data.get("lat") is not None or data.get("lng") is not None:
        lat, lng = data.get("lat"), data.get("lng")

    try:
        if lat is not None or lng is not None:
            gps = list(parse_valid_coords(lat, lng))
        elif not dispatcher.get_camera(data.get("camera_id")):
            return jsonify({"success": False, "error": "Valid GPS latitude and longitude are required"}), 400
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400

    frame_bgr = decode_frame(data.get("frame")) if data.get("frame") else None
    inc = dispatcher.add_live_detection(
        defect_type=data.get("type", "pothole"),
        conf=float(data.get("conf", 0.85)),
        crop_rgb=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) if frame_bgr is not None else None,
        location_name=data.get("location_name") or data.get("place"),
        gps=gps,
        judge_reason=data.get("judge_reason", "Manually reported by operator"),
        camera_id=data.get("camera_id") or ("MOBILE" if gps else None),
        road_type=_normalize_road_type(data.get("road_type")) if data.get("road_type") else None,
        source_name=data.get("source_name") or ("mobile_sos" if "sos" in str(data.get("judge_reason", "")).lower() else "manual"),
        description=data.get("description"),
        idempotency_key=idem_key,
    )
    return jsonify({"success": True, "incident": inc})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    """Clear all incidents, tracking sessions, and live state across all portals & mobile clients."""
    data = request.json or {}
    seed_demo = bool(data.get("seed_demo", False))
    service.clear_sessions()
    stream_state.update(DEFAULT_STREAM_STATE)
    remaining = dispatcher.clear_all(seed_demo=seed_demo)
    dispatcher.save_stream_state(stream_state)
    return jsonify({"ok": True, "version": dispatcher.version, "boot_id": dispatcher.boot_id, "incidents": remaining})


@app.route("/api/summary")
def api_summary():
    metrics = dispatcher.get_summary_metrics()
    metrics["vms_text"] = stream_state["vms_text"]
    metrics["green_wave_active"] = stream_state["green_wave_active"]
    meters = hub.info()["models"]
    metrics["active_fps"] = meters["accident"]["fps"]
    metrics["models"] = {k: {"avg_ms": v.get("avg_ms"), "fps": v.get("fps")} for k, v in meters.items() if k != "judge"}
    return jsonify(metrics)


@app.route("/api/action/vms", methods=["POST"])
def api_action_vms():
    data = request.json or {}
    stream_state["vms_text"] = data.get("text", stream_state["vms_text"]).upper()
    dispatcher.save_stream_state(stream_state)
    dispatcher.emit_event("vms.updated", {"vms_text": stream_state["vms_text"]})
    return jsonify({"success": True, "vms_text": stream_state["vms_text"]})


@app.route("/api/action/ambulance", methods=["POST"])
def api_action_ambulance():
    data = request.json or {}
    inc = dispatcher.get_incident(data.get("incident_id") or "")
    if not inc or "hosp" not in inc.get("authority_status", {}):
        return jsonify({"success": False, "error": "Unknown accident incident"}), 404
    stream_state["green_wave_active"] = True
    dispatcher.save_stream_state(stream_state)
    with dispatcher.lock:
        if inc.get("ambulance_unit") and inc["authority_status"]["hosp"] >= 2:
            return jsonify({"success": True, "ambulance": inc["ambulance_unit"], "eta_mins": inc.get("ambulance_eta_mins"),
                            "green_wave": True, "already": True})
        view = operations.build("hospital", dispatcher.get_all_incidents(), dispatcher.cameras, stream_state)
        free = next((u["id"] for u in view["units"] if not u["incident_id"]), None)
        if not free:
            return jsonify({"success": False, "error": "No ambulance available"}), 409
        km, eta = operations.ambulance_eta(inc, True)
        inc["ambulance_unit"], inc["ambulance_eta_mins"], inc["ambulance_distance_km"] = free, eta, km
        dispatcher.advance_authority(inc["id"], "hosp", 2, f"{free} dispatched with siren · {km} km · ETA {eta} min")
    return jsonify({"success": True, "ambulance": free, "eta_mins": eta, "distance_km": km, "green_wave": True})


@app.route("/api/action/green_wave", methods=["POST"])
def api_action_green_wave():
    data = request.json or {}
    stream_state["green_wave_active"] = bool(data.get("active", not stream_state["green_wave_active"]))
    dispatcher.save_stream_state(stream_state)
    dispatcher.emit_event("green_wave.updated", {"green_wave_active": stream_state["green_wave_active"]})
    return jsonify({"success": True, "green_wave_active": stream_state["green_wave_active"]})


# -------------------------------------------------------------
# Real-time SSE Event Stream + Authority Notifications + Public Mobile API
# -------------------------------------------------------------
@app.route("/api/events")
def api_events():
    """Server-Sent Events stream pushing real-time detections, notifications, and authority status changes."""
    def gen():
        q = dispatcher.subscribe()
        try:
            hello = json.dumps({
                "event": "connected",
                "version": dispatcher.version,
                "boot_id": dispatcher.boot_id,
                "time": datetime.now().isoformat(timespec="seconds"),
            })
            yield f"id: {dispatcher.version}\nevent: connected\ndata: {hello}\n\n"
            while True:
                try:
                    msg = q.get(timeout=15)
                    ev_id = msg.get("version", dispatcher.version)
                    yield f"id: {ev_id}\nevent: {msg['event']}\ndata: {json.dumps(msg)}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            dispatcher.unsubscribe(q)

    return Response(
        stream_with_context(gen()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/notifications", methods=["GET"])
def api_notifications():
    authority = request.args.get("authority")
    incident_id = request.args.get("incident_id")
    channel = request.args.get("channel")
    unread_only = request.args.get("unread_only", "0") in ("1", "true", "yes")
    items = dispatcher.get_notifications(
        authority=authority, incident_id=incident_id, channel=channel, unread_only=unread_only
    )
    return jsonify({"ok": True, "count": len(items), "notifications": items})


@app.route("/api/notifications/<notif_id>/ack", methods=["POST"])
def api_notification_ack(notif_id):
    ok = dispatcher.acknowledge_notification(notif_id)
    if not ok:
        return jsonify({"ok": False, "error": "Notification not found"}), 404
    dispatcher.emit_event("notification.acked", {"notification_id": notif_id})
    return jsonify({"ok": True, "notification_id": notif_id})


@app.route("/api/public/hazards", methods=["GET"])
def api_public_hazards():
    lat = request.args.get("lat", type=float)
    lng = request.args.get("lng", type=float)
    radius_km = request.args.get("radius_km", type=float)
    itype = request.args.get("type", "all")
    include_resolved = request.args.get("include_resolved", "0") in ("1", "true", "yes")
    hazards = dispatcher.get_public_hazards(
        user_lat=lat, user_lng=lng, radius_km=radius_km, itype=itype, include_resolved=include_resolved
    )
    return jsonify({
        "ok": True,
        "version": dispatcher.version,
        "boot_id": dispatcher.boot_id,
        "count": len(hazards),
        "hazards": hazards,
    })


@app.route("/api/public/hazards/<incident_id>", methods=["GET"])
def api_public_hazard_detail(incident_id):
    inc = dispatcher.get_incident(incident_id)
    if not inc or inc.get("status") == "Rejected":
        return jsonify({"ok": False, "error": "Hazard not found"}), 404
    return jsonify({"ok": True, "hazard": dispatcher.public_hazard_view(inc)})


def _normalize_road_type(raw):
    val = str(raw or "city").strip().lower()
    if "national" in val or val in ("nh", "highway", "expressway"):
        return "national"
    if "state" in val:
        return "state"
    return "city"


def _analyze_mobile_video(video_path, location):
    """Run frame-sampled video verification through ModelHub + Judge before creating public hazards."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not decode uploaded video")
    sess = service.start_session("video", "mobile_citizen_video", location)
    confirmed_incidents = []
    confirmed_ids = set()
    all_detections = []
    rejected_reasons = []
    frames_analyzed = 0

    def process_frame(frame, idx, fps):
        nonlocal frames_analyzed
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok_enc:
            return
        frames_analyzed += 1
        b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        out = service.detect(
            "both",
            {
                "frame": b64,
                "mode": "video",
                "stream_id": sess.id,
                "source_name": "mobile_citizen_video",
                "video_time": round(idx / fps, 2),
                "location": location,
            },
        )
        for inc in out.get("new_incidents", []):
            if inc["id"] not in confirmed_ids:
                confirmed_ids.add(inc["id"])
                confirmed_incidents.append(inc)
        for det in out.get("detections", []):
            all_detections.append(det)
            judge = det.get("judge") or {}
            if judge.get("decision") == "rejected" and judge.get("reason"):
                rejected_reasons.append(judge["reason"])

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 24.0
        max_samples = 24
        if total_frames > 0:
            step = max(1, total_frames // max_samples, int(round(fps * 0.18)))
            for idx in list(range(0, total_frames, step))[:max_samples]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    process_frame(frame, idx, fps)
        else:
            step = max(1, int(round(fps * 0.2)))
            idx = 0
            while frames_analyzed < max_samples:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if idx % step == 0:
                    process_frame(frame, idx, fps)
                idx += 1
    finally:
        cap.release()
        service.close_session(sess.id)
    return confirmed_incidents, all_detections, list(dict.fromkeys(rejected_reasons)), frames_analyzed


@app.route("/api/public/wait", methods=["GET"])
def api_public_wait():
    """HTTP long-poll endpoint for mobile apps so map/authority updates arrive immediately."""
    since = request.args.get("since", default=-1, type=int)
    client_boot = request.args.get("boot_id", default="", type=str)
    timeout = request.args.get("timeout", default=20.0, type=float)
    timeout = max(1.0, min(25.0, timeout))
    lat = request.args.get("lat", type=float)
    lng = request.args.get("lng", type=float)
    radius_km = request.args.get("radius_km", type=float)
    itype = request.args.get("type", "all")
    include_resolved = request.args.get("include_resolved", "0") in ("1", "true", "yes")

    stale = (dispatcher.version != since) or (bool(client_boot) and client_boot != dispatcher.boot_id)
    if stale:
        hazards = dispatcher.get_public_hazards(
            user_lat=lat, user_lng=lng, radius_km=radius_km, itype=itype, include_resolved=include_resolved
        )
        return jsonify({
            "ok": True,
            "changed": True,
            "version": dispatcher.version,
            "boot_id": dispatcher.boot_id,
            "count": len(hazards),
            "hazards": hazards,
        })

    q = dispatcher.subscribe()
    try:
        if dispatcher.version == since:
            try:
                q.get(timeout=timeout)
            except queue.Empty:
                pass
    finally:
        dispatcher.unsubscribe(q)

    changed = (dispatcher.version != since) or (bool(client_boot) and client_boot != dispatcher.boot_id)
    hazards = (
        dispatcher.get_public_hazards(
            user_lat=lat, user_lng=lng, radius_km=radius_km, itype=itype, include_resolved=include_resolved
        )
        if changed
        else None
    )
    return jsonify({
        "ok": True,
        "changed": changed,
        "version": dispatcher.version,
        "boot_id": dispatcher.boot_id,
        "count": len(hazards) if hazards is not None else None,
        "hazards": hazards,
    })


@app.route("/api/public/report", methods=["POST"])
def api_public_report():
    """Accepts a citizen photo or video + GPS, verifies it through ModelHub + Judge, persists, notifies & broadcasts."""
    media_type = "image"
    temp_video_path = None
    idem_key = request.headers.get("X-Idempotency-Key")
    try:
        if request.content_type and "multipart/form-data" in request.content_type:
            idem_key = idem_key or request.form.get("idempotency_key")
            if idem_key:
                cached = dispatcher.get_idempotent(idem_key)
                if cached:
                    payload = dict(cached["response"])
                    payload["duplicate_prevented"] = True
                    return jsonify(payload)

            lat = request.form.get("lat", type=float)
            lng = request.form.get("lng", type=float)
            lat, lng = parse_valid_coords(lat, lng)
            place = request.form.get("place") or request.form.get("location") or f"Citizen Mobile Report ({lat:.4f}, {lng:.4f})"
            description = (request.form.get("description") or request.form.get("notes") or "").strip()
            road_type = _normalize_road_type(request.form.get("road_type"))
            video_file = request.files.get("video")
            image_file = request.files.get("image")
            media_file = request.files.get("media")
            if not video_file and media_file and (media_file.mimetype or "").startswith("video/"):
                video_file = media_file
            elif not image_file and media_file:
                image_file = media_file

            if video_file:
                media_type = "video"
                suffix = os.path.splitext(video_file.filename or "")[1] or ".mp4"
                fd, temp_video_path = tempfile.mkstemp(prefix="rn_mobile_", suffix=suffix)
                os.close(fd)
                video_file.save(temp_video_path)
            elif image_file:
                raw_bytes = image_file.read()
                decoded = decode_image_bytes(raw_bytes)
                if decoded is None:
                    return jsonify({"ok": False, "error": "Unreadable or corrupted image upload"}), 400
                ok_enc, buf = cv2.imencode(".jpg", decoded, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if not ok_enc:
                    return jsonify({"ok": False, "error": "Could not normalize uploaded image"}), 400
                frame_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            else:
                return jsonify({"ok": False, "error": "Missing image or video file"}), 400
        else:
            data = request.json or {}
            idem_key = idem_key or data.get("idempotency_key")
            if idem_key:
                cached = dispatcher.get_idempotent(idem_key)
                if cached:
                    payload = dict(cached["response"])
                    payload["duplicate_prevented"] = True
                    return jsonify(payload)

            lat = data.get("lat")
            lng = data.get("lng")
            lat, lng = parse_valid_coords(lat, lng)
            place = data.get("place") or data.get("location") or f"Citizen Mobile Report ({lat:.4f}, {lng:.4f})"
            description = (data.get("description") or data.get("notes") or "").strip()
            road_type = _normalize_road_type(data.get("road_type"))
            video_b64 = data.get("video")
            frame_b64 = data.get("frame")
            if video_b64:
                media_type = "video"
                raw = video_b64.split(",", 1)[1] if "," in video_b64 else video_b64
                fd, temp_video_path = tempfile.mkstemp(prefix="rn_mobile_", suffix=".mp4")
                os.close(fd)
                with open(temp_video_path, "wb") as f:
                    f.write(base64.b64decode(raw))
            elif not frame_b64:
                return jsonify({"ok": False, "error": "Missing frame or video"}), 400

        location = {"camera_id": "MOBILE", "lat": lat, "lng": lng, "place": place, "road_type": road_type, "description": description}
        if media_type == "video":
            incidents, detections, rejected_reasons, frames_analyzed = _analyze_mobile_video(temp_video_path, location)
        else:
            out = service.detect(
                "both", {"frame": frame_b64, "mode": "image", "source_name": "mobile_citizen", "location": location}
            )
            incidents = out.get("new_incidents", [])
            detections = out.get("detections", [])
            rejected_reasons = list(
                dict.fromkeys(
                    (d.get("judge") or {}).get("reason")
                    for d in detections
                    if (d.get("judge") or {}).get("decision") == "rejected" and (d.get("judge") or {}).get("reason")
                )
            )
            frames_analyzed = 1

        persisted_incidents = [dispatcher.get_incident(i["id"]) or i for i in incidents]
        hazards = [dispatcher.public_hazard_view(i) for i in persisted_incidents]
        confirmed = len(incidents) > 0
        if confirmed:
            lead = persisted_incidents[0]
            msg = (
                f"AI Verified {lead.get('type', 'hazard').replace('_', ' ').title()} "
                f"({lead.get('confidence_pct', 0)}%) — mapped live & routed to {lead.get('assigned_agency', 'Authorities')}."
            )
        elif rejected_reasons:
            msg = f"Stage-2 Judge rejected upload: {rejected_reasons[0]}"
        else:
            msg = "No confirmed road damage or severe accident detected in uploaded media."

        resp_payload = {
            "ok": True,
            "media_type": media_type,
            "frames_analyzed": frames_analyzed,
            "confirmed": confirmed,
            "incidents": incidents,
            "hazards": hazards,
            "detections": detections,
            "rejected_reasons": rejected_reasons,
            "version": dispatcher.version,
            "boot_id": dispatcher.boot_id,
            "message": msg,
        }
        if confirmed and idem_key:
            dispatcher.save_idempotent(idem_key, incidents[0]["id"], resp_payload)
        return jsonify(resp_payload)
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.remove(temp_video_path)
            except OSError:
                pass


@app.route("/api/operations")
def api_operations():
    """One poll per portal: its incidents, notifications, and every operational figure computed from them."""
    portal = (request.args.get("portal") or "").lower()
    portal = {"hosp": "hospital", "pol": "police", "nhai": "pwd"}.get(portal, portal)
    if portal not in ("pwd", "hospital", "police"):
        return jsonify({"error": "portal must be pwd, hospital or police"}), 400
    with dispatcher.lock:
        view = operations.build(portal, dispatcher.get_all_incidents(), dispatcher.cameras, stream_state)
        version = dispatcher.version
    notifs = dispatcher.get_notifications(authority=portal, limit=30)
    in_app_unread = sum(1 for n in notifs if n.get("channel") == "in_app" and not n.get("acked_at"))
    return jsonify({
        "portal": portal,
        "version": version,
        "boot_id": dispatcher.boot_id,
        "time": datetime.now().isoformat(timespec="seconds"),
        "live": dict(stream_state),
        "notifications": notifs,
        "unread_notifications": in_app_unread,
        **view,
    })


# -------------------------------------------------------------
# Live data for the design-system frontend (/frontend/), same schema as its demo-data.js
# -------------------------------------------------------------
MODEL_A_CARD = {
    "name": "Model A · Road Infrastructure", "arch": "YOLO11s + Structures Hybrid", "imgsz": 960,
    "pipelineConf": config.POTHOLE_CONF, "temporalFrames": config.INFRA_CONFIRM_FRAMES,
    "classes": ["pothole", "damaged_sign", "damaged_divider", "faded_zebra_crossing"],
    "dataset": {"potholeUnique": 1365, "potholeTrainNegatives": 485, "structureClasses": 3},
    "test": {"mAP50": 0.765, "mAP5095": 0.432, "precision": 0.792, "recall": 0.705},
    "latency": {"t4GpuMs": 11.4, "laptopCpuMs": 145},
}
MODEL_B_CARD = {
    "name": "Model B · Severe Accident", "arch": "YOLO11s", "imgsz": 640, "epochs": 55, "bestEpoch": 53,
    "bestConf": 0.496, "pipelineConf": config.ACCIDENT_CONF, "temporalFrames": config.ACCIDENT_CONFIRM_FRAMES,
    "dataset": {"total": 1777, "train": 1244, "val": 267, "test": 266, "accident": 1347, "negative": 430,
                "trainAugmented": 2278},
    "test": {"mAP50": 0.735, "mAP5095": 0.421, "precision": 0.982, "recall": 0.782, "specificity": 0.946,
             "accuracy": 0.816, "f1": 0.871, "falseAlarm": 0.054, "TP": 165, "FP": 3, "FN": 46, "TN": 52},
    "latency": {"t4GpuMs": 9.7, "laptopCpuMs": 161.2},
}
SEVERITY_CARD = {
    "P1": {"label": "P1 Critical", "cls": "rn-p1", "color": "#EF4444"},
    "P2": {"label": "P2 High", "cls": "rn-p2", "color": "#F59E0B"},
    "P3": {"label": "P3 Medium", "cls": "rn-p3", "color": "#0EA5E9"},
    "P4": {"label": "P4 Low", "cls": "rn-p4", "color": "#94A3B8"},
}


def _ago(iso):
    try:
        secs = int((datetime.now() - datetime.fromisoformat(iso)).total_seconds())
    except Exception:
        return ""
    if secs < 60:
        return "just now"
    if secs < 3600:
        return f"{secs // 60} min"
    if secs < 86400:
        return f"{secs // 3600} h {secs % 3600 // 60} m"
    return f"{secs // 86400} d"


def _frontend_incident(i):
    status_unit = {"hosp": "AMB-108", "pol": "PCR-12", "nhai": "NHAI PIU", "pwd": "PWD Gang-4"}
    first = (i.get("authorities") or ["pwd"])[0]
    acting = i.get("authority_status", {}).get(first, 0) >= 2
    eta = (f"{i.get('ambulance_eta_mins')} min" if i.get("ambulance_eta_mins") else
           ("Awaiting" if i["type"] == "severe_accident" else f"{i.get('sla_hours', 72)} h SLA"))
    try:
        detected = datetime.fromisoformat(i["detected_at"]).strftime("%H:%M:%S")
    except Exception:
        detected = i.get("timestamp", "")
    return {
        "id": i["id"], "sev": i.get("priority", "P3"), "type": i.get("category", "damage"),
        "kind": i["type"], "title": i.get("title", "").replace("[Sample] ", ""),
        "description": i.get("description", ""), "origin": i.get("origin", i.get("source", "live")),
        "road": i.get("road") or "—", "km": i.get("km") or "—", "place": i.get("place") or i.get("location_name", ""),
        "lat": i.get("lat") if i.get("lat") is not None else i["gps"][0],
        "lng": i.get("lng") if i.get("lng") is not None else i["gps"][1],
        "conf": i.get("confidence", 0), "frames": i.get("frames_confirmed", 1), "cam": i.get("camera_id", "—"),
        "authority": i.get("assigned_agency", ""), "unit": status_unit.get(first, "Queued") if acting else "Awaiting",
        "eta": eta, "status": i.get("status", "Dispatched"), "detected": detected, "ago": _ago(i.get("detected_at", "")),
        "img": i.get("image_url"), "rawImg": i.get("raw_image_url"), "crop": i.get("crop_url"),
        "hasEvidence": bool(i.get("has_evidence", bool(i.get("image_url")))),
        "why": i.get("judge_reason", ""), "history": i.get("action_history", []), "sample": i.get("source") == "seed",
        "severity": i.get("severity"), "score": i.get("severity_score"), "slaDue": i.get("sla_due"),
        "notifications": i.get("notification_summary", {}),
    }


@app.route("/api/rn-data.js")
def api_rn_data_js():
    incidents = [_frontend_incident(i) for i in dispatcher.get_all_incidents()]
    open_by_cam = {}
    for inc in incidents:
        if inc["status"] != "Resolved":
            open_by_cam.setdefault(inc["cam"], inc["id"])
    cameras = [{**c, "img": f"../assets/img/{['model-traffic-clear.jpg', 'field-officer-2.jpg', 'cameras-3.jpg', 'cameras-4.jpg', 'index-1.jpg', 'cameras-2.jpg'][n % 6]}",
                "res": c.get("res", "1920x1080").replace("x", "×"), "incident": open_by_cam.get(c["id"])}
               for n, c in enumerate(dispatcher.cameras)]
    data = {"MODEL": MODEL_B_CARD, "SEVERITY": SEVERITY_CARD, "INCIDENTS": incidents, "CAMERAS": cameras,
            "IMG": "../assets/img/", "LIVE": True, "CONFIG": _public_config()}
    return Response("window.RN_DATA = " + json.dumps(data) + ";", mimetype="application/javascript")


# -------------------------------------------------------------
# Entrypoint
# -------------------------------------------------------------
if __name__ == "__main__":
    print("\n=======================================================")
    print("ROADNETRA AI Unified Platform Server Running!")
    print(f"Command center : http://localhost:{config.PORT}/")
    print(f"Design frontend: http://localhost:{config.PORT}/frontend/")
    print(f"Public mobile  : http://localhost:{config.PORT}/mobile/")
    print(f"Portals        : /pwd  /hospital  /police")
    print("=======================================================\n")
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)
