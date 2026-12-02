"""End-to-end verification tests for RoadNetra AI Judge, Tracker, SQLite, SSE, and Public Mobile API.

Run with:
    python3 tests/test_realtime_pipeline.py
"""
import base64
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "FINAL PROJECT"
sys.path.insert(0, str(APP_DIR))

from dispatcher import MultiAgencyDispatcher  # noqa: E402
from judge import RoadNetraJudge  # noqa: E402
from pipelines import ModelHub, DetectionService  # noqa: E402
import server  # noqa: E402


def _b64(img):
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


class TestJudgeAndRealtimePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hub = ModelHub()

    def test_judge_adjacent_car_does_not_veto_divider(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Divider box at [200, 200, 340, 240]; car sits beside it in the 25% outer margin
        coco = [("car", 0.90, [155, 160, 195, 250])]
        v = self.hub.judge.evaluate_candidate(frame, [200, 200, 340, 240], "damaged_divider", 0.55, frame_coco=coco)
        self.assertEqual(v["status"], "ACCEPTED", v)

    def test_judge_direct_vehicle_overlap_vetoes_divider(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        coco = [("car", 0.90, [200, 200, 340, 240])]
        v = self.hub.judge.evaluate_candidate(frame, [200, 200, 340, 240], "damaged_divider", 0.55, frame_coco=coco)
        self.assertEqual(v["status"], "REJECTED", v)

    def test_judge_rejects_normal_separated_traffic_accident(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Two separated cars with 0 overlap and moderate 0.62 accident score
        coco = [("car", 0.85, [40, 200, 140, 280]), ("car", 0.82, [300, 200, 410, 280])]
        v = self.hub.judge.evaluate_candidate(frame, [30, 180, 420, 300], "severe_accident", 0.62, frame_coco=coco)
        self.assertEqual(v["status"], "REJECTED", v)
        self.assertIn("normal traffic", v["reason"].lower())

    def test_judge_deduplicates_car_and_truck_on_same_vehicle(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # COCO emits both 'car' and 'truck' on the exact same pickup truck; must not count as 2 colliding vehicles
        coco = [("car", 0.56, [120, 40, 320, 260]), ("truck", 0.53, [122, 42, 322, 262])]
        v = self.hub.judge.evaluate_candidate(frame, [110, 30, 330, 270], "severe_accident", 0.61, frame_coco=coco)
        self.assertEqual(v["status"], "REJECTED", v)
        self.assertIn("single intact vehicle", v["reason"].lower())

    def test_no_false_accidents_on_sample_road_day(self):
        with tempfile.TemporaryDirectory() as td:
            disp = MultiAgencyDispatcher(data_file=os.path.join(td, "inc.json"), seed_demo=False)
            svc = DetectionService(self.hub, disp)
            cap = cv2.VideoCapture(str(APP_DIR / "static" / "sample_road_day.mp4"))
            sid = svc.start_session("video", "sample_road_day.mp4").id
            acc_incidents = []
            idx = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                if idx % 5 == 0:
                    out = svc.detect("accident", {"frame": _b64(f), "stream_id": sid, "mode": "video"})
                    acc_incidents.extend(out["new_incidents"])
                idx += 1
            cap.release()
            self.assertEqual(len(acc_incidents), 0, f"False accidents on sample_road_day: {acc_incidents}")

    def test_sample_accidents_and_clear_traffic(self):
        with tempfile.TemporaryDirectory() as td:
            disp = MultiAgencyDispatcher(data_file=os.path.join(td, "inc.json"), seed_demo=False)
            svc = DetectionService(self.hub, disp)

            for name in ("accident_1.jpg", "accident_2.jpg", "accident_3.jpg"):
                img = cv2.imread(str(APP_DIR / "static" / "samples" / name))
                out = svc.detect("accident", {"frame": _b64(img), "mode": "image", "source_name": name})
                self.assertTrue(any(d["ok"] and d["is_confirmed"] for d in out["detections"]), f"{name}: {out}")

            for name in ("model-night-rollover.jpg", "model-junction-crash.jpg"):
                img = cv2.imread(str(APP_DIR / "frontend" / "assets" / "img" / name))
                out = svc.detect("accident", {"frame": _b64(img), "mode": "image", "source_name": name})
                self.assertTrue(any(d["ok"] and d["is_confirmed"] for d in out["detections"]), f"{name}: {out}")

            clear = cv2.imread(str(APP_DIR / "frontend" / "assets" / "img" / "model-traffic-clear.jpg"))
            out_clr = svc.detect("both", {"frame": _b64(clear), "mode": "image", "source_name": "clear.jpg"})
            self.assertEqual(len(out_clr["new_incidents"]), 0, f"False incident on clear traffic: {out_clr}")

    def test_moving_camera_potholes_confirmed_at_350ms(self):
        with tempfile.TemporaryDirectory() as td:
            disp = MultiAgencyDispatcher(data_file=os.path.join(td, "inc.json"), seed_demo=False)
            svc = DetectionService(self.hub, disp)
            cap = cv2.VideoCapture(str(APP_DIR / "static" / "sample_road_day.mp4"))
            sid = svc.start_session("video", "sample_road_day.mp4").id
            confirmed = []
            for ms in range(0, 3500, 350):
                cap.set(cv2.CAP_PROP_POS_MSEC, ms)
                ok, f = cap.read()
                if not ok:
                    break
                out = svc.detect("infra", {"frame": _b64(f), "stream_id": sid, "mode": "video", "video_time": ms / 1000.0})
                confirmed.extend(out["new_incidents"])
            cap.release()
            self.assertGreaterEqual(len(confirmed), 2, f"Expected >=2 confirmed potholes, got {confirmed}")


class TestRealtimeAPIAndMobileSync(unittest.TestCase):
    def test_public_report_sqlite_sse_and_resolution_flow(self):
        with tempfile.TemporaryDirectory() as td:
            disp = MultiAgencyDispatcher(
                data_file=os.path.join(td, "inc.json"),
                db_file=os.path.join(td, "roadnetra.db"),
                evidence_dir=os.path.join(td, "evidence"),
                seed_demo=False,
            )
            orig_disp, orig_svc = server.dispatcher, server.service
            server.dispatcher = disp
            server.service = DetectionService(ModelHub() if not hasattr(TestJudgeAndRealtimePipeline, "hub") else TestJudgeAndRealtimePipeline.hub, disp)
            q = disp.subscribe()
            try:
                client = server.app.test_client()

                # 1. Mobile PWA page loads
                r_mob = client.get("/mobile/")
                self.assertEqual(r_mob.status_code, 200)
                self.assertIn(b"Road Rakshak AI", r_mob.data)

                # 2. Citizen uploads an accident photo -> AI confirms -> SQLite + SSE + Public API update
                img = cv2.imread(str(APP_DIR / "static" / "samples" / "accident_1.jpg"))
                r_rep = client.post("/api/public/report", json={
                    "frame": _b64(img), "lat": 28.3589, "lng": 76.9387, "place": "NH-48 Test Spot"
                })
                self.assertEqual(r_rep.status_code, 200)
                rep = r_rep.get_json()
                self.assertTrue(rep["confirmed"], rep)
                inc_id = rep["incidents"][0]["id"]

                # SSE event received
                evt = q.get(timeout=2)
                self.assertEqual(evt["event"], "incident.created")
                self.assertEqual(evt["data"]["id"], inc_id)

                # SQLite persisted
                with sqlite3.connect(disp.db_file) as conn:
                    cnt = conn.execute("SELECT COUNT(*) FROM incidents WHERE id=?", (inc_id,)).fetchone()[0]
                self.assertEqual(cnt, 1)

                # Public hazard list shows it with distance & enriched mobile contract fields
                r_pub = client.get("/api/public/hazards?lat=28.3589&lng=76.9387&radius_km=5")
                haz = r_pub.get_json()["hazards"]
                self.assertEqual(len(haz), 1)
                self.assertEqual(haz[0]["id"], inc_id)
                self.assertEqual(haz[0]["distance_km"], 0.0)
                self.assertIn("evidence_url", haz[0])
                self.assertIn("judge_reason", haz[0])
                self.assertIn("authorities", haz[0])
                self.assertGreater(haz[0]["confidence"], 0.5)

                # Long-poll /api/public/wait detects stale version immediately
                r_wait = client.get("/api/public/wait?since=0&timeout=1")
                wait_data = r_wait.get_json()
                self.assertTrue(wait_data["changed"])
                self.assertEqual(len(wait_data["hazards"]), 1)

                # 3. Authority resolves incident -> SSE emits incident.resolved -> hidden from active mobile hazards
                r_act = client.post(f"/api/incidents/{inc_id}/action", json={"status": "Resolved", "note": "Cleared"})
                self.assertTrue(r_act.get_json()["success"])
                evt2 = q.get(timeout=2)
                self.assertEqual(evt2["event"], "incident.resolved")

                active = client.get("/api/public/hazards").get_json()["hazards"]
                self.assertEqual(len(active), 0)
                all_inc = client.get("/api/public/hazards?include_resolved=1").get_json()["hazards"]
                self.assertEqual(all_inc[0]["status"], "Resolved")
            finally:
                disp.unsubscribe(q)
                server.dispatcher = orig_disp
                server.service = orig_svc

    def test_mobile_video_and_cors_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            disp = MultiAgencyDispatcher(
                data_file=os.path.join(tmp, "inc.json"),
                db_file=os.path.join(tmp, "roadnetra.db"),
                evidence_dir=os.path.join(tmp, "evidence"),
                seed_demo=False,
            )
            svc = DetectionService(
                TestJudgeAndRealtimePipeline.hub if hasattr(TestJudgeAndRealtimePipeline, "hub") else ModelHub(),
                disp,
            )
            orig_disp, orig_svc = server.dispatcher, server.service
            server.dispatcher, server.service = disp, svc
            client = server.app.test_client()
            try:
                # 1. Config & CORS preflight on /api/public/report and /api/health
                r_cfg = client.get("/api/config")
                cfg = r_cfg.get_json()
                self.assertEqual(cfg["modelB"]["arch"], "YOLO11s")
                self.assertEqual(cfg["modelB"]["dataset"]["test"], 266)
                self.assertIn("modelA", cfg)
                self.assertEqual(r_cfg.headers.get("Access-Control-Allow-Origin"), "*")

                r_opt = client.options("/api/public/report")
                self.assertEqual(r_opt.status_code, 204)
                self.assertEqual(r_opt.headers.get("Access-Control-Allow-Origin"), "*")

                # 2. Clear traffic image rejected by AI without creating incident or alerting authorities
                clear_img = APP_DIR / "frontend" / "assets" / "img" / "model-traffic-clear.jpg"
                with open(clear_img, "rb") as f:
                    r_clean = client.post(
                        "/api/public/report",
                        data={
                            "image": (io.BytesIO(f.read()), "clear.jpg"),
                            "lat": "28.5355",
                            "lng": "77.3910",
                            "place": "Clear Corridor",
                            "road_type": "city",
                        },
                        content_type="multipart/form-data",
                    )
                self.assertEqual(r_clean.status_code, 200)
                clean_res = r_clean.get_json()
                self.assertFalse(clean_res["confirmed"], clean_res)
                self.assertEqual(clean_res["media_type"], "image")
                self.assertEqual(len(disp.get_all_incidents()), 0)

                # 2b. Sample road video confirms potholes with zero false accidents
                road_vid = APP_DIR / "static" / "sample_road_day.mp4"
                with open(road_vid, "rb") as f:
                    r_road = client.post(
                        "/api/public/report",
                        data={
                            "video": (io.BytesIO(f.read()), "sample_road_day.mp4"),
                            "lat": "28.5355",
                            "lng": "77.3910",
                            "place": "Sector 18 Road",
                            "road_type": "city",
                        },
                        content_type="multipart/form-data",
                    )
                self.assertEqual(r_road.status_code, 200)
                road_res = r_road.get_json()
                self.assertEqual(road_res["media_type"], "video")
                self.assertGreater(road_res["frames_analyzed"], 0)
                self.assertTrue(road_res["confirmed"], road_res)
                self.assertFalse(any(i["type"] == "severe_accident" for i in road_res["incidents"]), road_res)

                # 3. Multipart photo of damaged sign -> AI confirms & notifies PWD + updates mobile map
                sign_img = Path(
                    "/Users/bhaweshkumargautam/.gemini/antigravity/brain/dbe666b7-eb3b-43de-81ec-27bd468d0c60/.user_uploaded/media_1795905969229_f638ba09.jpg"
                )
                if sign_img.exists():
                    with open(sign_img, "rb") as f:
                        r_sign = client.post(
                            "/api/public/report",
                            data={
                                "image": (io.BytesIO(f.read()), "sign.jpg"),
                                "lat": "28.5400",
                                "lng": "77.3980",
                                "place": "NH-48 Signpost",
                                "road_type": "national",
                            },
                            content_type="multipart/form-data",
                        )
                    self.assertEqual(r_sign.status_code, 200)
                    sign_res = r_sign.get_json()
                    self.assertTrue(sign_res["confirmed"], sign_res)
                    self.assertEqual(sign_res["incidents"][0]["type"], "damaged_sign")
                    self.assertIn("nhai", sign_res["hazards"][0]["authorities"])

                # 4. Multipart pothole video -> AI samples frames & confirms pothole on live map
                pothole_vid = Path(
                    "/Users/bhaweshkumargautam/.gemini/antigravity/brain/dbe666b7-eb3b-43de-81ec-27bd468d0c60/.user_uploaded/media_1795905167664_977a80ad.mp4"
                )
                if pothole_vid.exists():
                    with open(pothole_vid, "rb") as f:
                        r_pot = client.post(
                            "/api/public/report",
                            data={
                                "video": (io.BytesIO(f.read()), "pothole_clip.mp4"),
                                "lat": "28.5320",
                                "lng": "77.3900",
                                "place": "Sector 18 Link",
                                "road_type": "city",
                            },
                            content_type="multipart/form-data",
                        )
                    self.assertEqual(r_pot.status_code, 200)
                    pot_res = r_pot.get_json()
                    self.assertTrue(pot_res["confirmed"], pot_res)
                    self.assertEqual(pot_res["media_type"], "video")
                    pot_id = pot_res["incidents"][0]["id"]
                    self.assertEqual(pot_res["incidents"][0]["type"], "pothole")

                    # Pothole is routed to BOTH PWD (/pwd) and Traffic Police (/police)
                    self.assertIn("pwd", pot_res["hazards"][0]["authorities"])
                    self.assertIn("pol", pot_res["hazards"][0]["authorities"])
                    pwd_ids = [i["id"] for i in client.get("/api/operations?portal=pwd").get_json()["incidents"]]
                    pol_ids = [i["id"] for i in client.get("/api/operations?portal=police").get_json()["incidents"]]
                    self.assertIn(pot_id, pwd_ids)
                    self.assertIn(pot_id, pol_ids)

                # 5. Distinct mobile pothole photos at different GPS coordinates do not collapse into one incident
                pothole_img = APP_DIR / "static" / "evidence" / "pothole_2.jpg"
                if pothole_img.exists():
                    with open(pothole_img, "rb") as f:
                        blob = f.read()
                    for idx, (la, ln) in enumerate([(28.5100, 77.3100), (28.5900, 77.4500)]):
                        r_p = client.post(
                            "/api/public/report",
                            data={"image": (io.BytesIO(blob), f"p{idx}.jpg"), "lat": str(la), "lng": str(ln), "place": f"Spot {idx}"},
                            content_type="multipart/form-data",
                        )
                        self.assertEqual(r_p.status_code, 200)
                        if r_p.get_json()["confirmed"]:
                            self.assertGreaterEqual(len(client.get("/api/public/hazards").get_json()["hazards"]), idx + 1)

                # 6. Main-site Reset All clears incidents across main site, portals, mobile hazards, SQLite, and bumps version
                pre_ver = disp.version
                r_rst = client.post("/api/reset", json={"seed_demo": False})
                self.assertEqual(r_rst.status_code, 200)
                rst = r_rst.get_json()
                self.assertTrue(rst["ok"])
                self.assertEqual(rst["incidents"], 0)
                self.assertGreater(rst["version"], pre_ver)
                self.assertEqual(len(client.get("/api/incidents").get_json()), 0)
                self.assertEqual(len(client.get("/api/public/hazards").get_json()["hazards"]), 0)
                self.assertEqual(len(client.get("/api/operations?portal=pwd").get_json()["incidents"]), 0)
                self.assertEqual(len(client.get("/api/operations?portal=police").get_json()["incidents"]), 0)
                self.assertEqual(len(client.get("/api/operations?portal=hospital").get_json()["incidents"]), 0)
                r_w = client.get(f"/api/public/wait?since={pre_ver}&timeout=1")
                self.assertTrue(r_w.get_json()["changed"])
                self.assertEqual(r_w.get_json()["hazards"], [])
            finally:
                server.dispatcher = orig_disp
                server.service = orig_svc


class TestEndToEndBidirectionalSync(unittest.TestCase):
    """Comprehensive E2E verification for Mobile <-> Laptop <-> Authority sync."""

    @staticmethod
    def _pothole_jpeg_bytes(exif_rotate_cw90=False):
        import io
        import cv2
        from PIL import Image

        video_path = os.path.join(APP_DIR, "static", "sample_highway_drive.mp4")
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 27)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError("Could not read frame 27 from sample_highway_drive.mp4")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        buf = io.BytesIO()
        if exif_rotate_cw90:
            # Rotate counter-clockwise 90 deg and tag Orientation=6 (rotate 90 deg CW to view)
            rot = img.transpose(Image.Transpose.ROTATE_90)
            exif = Image.Exif()
            exif[0x0112] = 6
            rot.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
        else:
            img.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    @staticmethod
    def _setup_isolated_server(tmp_dir):
        ev_dir = os.path.join(tmp_dir, "static", "evidence")
        os.makedirs(ev_dir, exist_ok=True)
        disp = MultiAgencyDispatcher(
            data_file=os.path.join(tmp_dir, "incidents_cache.json"),
            evidence_dir=ev_dir,
            cameras_file=os.path.join(APP_DIR, "data", "cameras.json"),
            seed_demo=False,
            db_file=os.path.join(tmp_dir, "roadnetra.db"),
        )
        svc = DetectionService(server.hub, disp)
        orig_disp = server.dispatcher
        orig_svc = server.service
        orig_static = server.app.static_folder
        server.dispatcher = disp
        server.service = svc
        server.app.static_folder = os.path.join(tmp_dir, "static")
        return disp, svc, server.app.test_client(), (orig_disp, orig_svc, orig_static)

    @staticmethod
    def _restore_server(orig_tuple):
        orig_disp, orig_svc, orig_static = orig_tuple
        server.dispatcher = orig_disp
        server.service = orig_svc
        server.app.static_folder = orig_static

    def test_e2e_mobile_pothole_exif_gps_validation_webhook_and_portals(self):
        import io
        import json
        import tempfile
        from unittest import mock

        received_hooks = []

        class _FakeResp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=3.0):
            received_hooks.append(json.loads(req.data.decode("utf-8", errors="ignore")))
            return _FakeResp()

        prev_hook_env = os.environ.get("AUTHORITY_WEBHOOK_PWD")
        os.environ["AUTHORITY_WEBHOOK_PWD"] = "https://pwd.example.local/road-rakshak-hook"

        try:
            with mock.patch("notifications.urllib.request.urlopen", side_effect=fake_urlopen), tempfile.TemporaryDirectory() as td:
                disp, svc, client, orig = self._setup_isolated_server(td)
                try:
                    jpeg_bytes = self._pothole_jpeg_bytes(exif_rotate_cw90=True)

                    # 1. Missing or invalid GPS must be rejected with HTTP 400 (no silent CAM-084 fallback)
                    r_no_gps = client.post(
                        "/api/public/report",
                        data={"type": "pothole", "image": (io.BytesIO(jpeg_bytes), "mob.jpg")},
                        content_type="multipart/form-data",
                    )
                    self.assertEqual(r_no_gps.status_code, 400)

                    r_zero_gps = client.post(
                        "/api/public/report",
                        data={
                            "type": "pothole",
                            "lat": "0",
                            "lng": "0",
                            "image": (io.BytesIO(jpeg_bytes), "mob.jpg"),
                        },
                        content_type="multipart/form-data",
                    )
                    self.assertEqual(r_zero_gps.status_code, 400)

                    # 2. Valid EXIF-rotated mobile pothole report reaches AI, SQLite, portals, mobile & webhook
                    r_ok = client.post(
                        "/api/public/report",
                        data={
                            "type": "pothole",
                            "lat": "28.535512",
                            "lng": "77.391025",
                            "place": "Sector 18 Noida",
                            "road_type": "urban_road",
                            "description": "Deep pothole near Metro Gate 2",
                            "image": (io.BytesIO(jpeg_bytes), "mob_portrait.jpg"),
                        },
                        headers={"X-Idempotency-Key": "e2e-mob-pot-1"},
                        content_type="multipart/form-data",
                    )
                    self.assertIn(r_ok.status_code, (200, 201))
                    body = r_ok.get_json()
                    self.assertTrue(body.get("confirmed"))
                    inc = (body.get("incidents") or [{}])[0]
                    inc_id = inc.get("id")
                    self.assertTrue(inc_id)
                    self.assertAlmostEqual(inc["lat"], 28.535512, places=5)
                    self.assertAlmostEqual(inc["lng"], 77.391025, places=5)
                    self.assertIn("pwd", inc.get("authorities", []))
                    self.assertTrue(inc.get("has_evidence"))
                    self.assertEqual(inc.get("description"), "Deep pothole near Metro Gate 2")

                    # Raw & annotated images must be accessible over HTTP with CORS headers
                    raw_url = inc.get("raw_image_url") or inc.get("image_url")
                    ann_url = inc.get("image_url")
                    self.assertTrue(raw_url and raw_url.startswith("/static/evidence/"))
                    r_raw = client.get(raw_url)
                    self.assertEqual(r_raw.status_code, 200)
                    self.assertEqual(r_raw.headers.get("Access-Control-Allow-Origin"), "*")
                    self.assertTrue(r_raw.data.startswith(b"\xff\xd8\xff"))
                    r_raw.close()
                    if ann_url and ann_url != raw_url:
                        r_ann = client.get(ann_url)
                        self.assertEqual(r_ann.status_code, 200)
                        r_ann.close()

                    # Verify Laptop control room API & Detail API
                    laptop_incs = client.get("/api/incidents").get_json()
                    self.assertIsInstance(laptop_incs, list)
                    self.assertTrue(any(i["id"] == inc_id for i in laptop_incs))
                    detail = client.get(f"/api/incidents/{inc_id}").get_json()
                    self.assertEqual(detail["id"], inc_id)
                    self.assertGreaterEqual(len(detail.get("notifications", [])), 1)

                    # Verify Public Mobile Map API
                    hazards = client.get("/api/public/hazards").get_json()["hazards"]
                    hz = next((h for h in hazards if h["id"] == inc_id), None)
                    self.assertIsNotNone(hz)
                    self.assertAlmostEqual(hz["lat"], 28.535512, places=5)
                    self.assertAlmostEqual(hz["lng"], 77.391025, places=5)
                    self.assertTrue(hz.get("raw_image_url") or hz.get("image_url"))
                    self.assertEqual(hz.get("description"), "Deep pothole near Metro Gate 2")

                    # Verify PWD Authority Portal View + honest notification outcomes + real webhook
                    ops_pwd = client.get("/api/operations?portal=pwd").get_json()
                    pwd_items = ops_pwd.get("incidents") or []
                    self.assertTrue(any(it.get("id") == inc_id for it in pwd_items))
                    self.assertGreaterEqual(len(received_hooks), 1)
                    self.assertEqual(received_hooks[0]["incident_id"], inc_id)

                    notifs = client.get(f"/api/notifications?incident_id={inc_id}").get_json()["notifications"]
                    pwd_in_app = [n for n in notifs if n["authority"] == "pwd" and n["channel"] == "in_app"]
                    pwd_wh = [n for n in notifs if n["authority"] == "pwd" and n["channel"] == "webhook"]
                    unconf_sms = [n for n in notifs if n["channel"] == "sms"]
                    self.assertTrue(pwd_in_app and pwd_in_app[0]["status"] == "delivered")
                    self.assertTrue(pwd_wh and pwd_wh[0]["status"] == "delivered")
                    if unconf_sms:
                        self.assertEqual(unconf_sms[0]["status"], "skipped_unconfigured")

                    # Acknowledge in-app notification & verify persisted ack
                    r_ack = client.post(f"/api/notifications/{pwd_in_app[0]['id']}/ack")
                    self.assertEqual(r_ack.status_code, 200)
                    self.assertTrue(r_ack.get_json()["ok"])
                    notifs_after = client.get(f"/api/notifications?incident_id={inc_id}").get_json()["notifications"]
                    acked = [n for n in notifs_after if n["id"] == pwd_in_app[0]["id"]]
                    self.assertTrue(acked and acked[0].get("acked_at"))
                finally:
                    self._restore_server(orig)
        finally:
            if prev_hook_env is None:
                os.environ.pop("AUTHORITY_WEBHOOK_PWD", None)
            else:
                os.environ["AUTHORITY_WEBHOOK_PWD"] = prev_hook_env

    def test_e2e_mobile_accident_and_laptop_to_mobile_bidirectional_sync(self):
        import base64
        import io
        import tempfile

        acc_path = os.path.join(APP_DIR, "static", "samples", "accident_1.jpg")
        with open(acc_path, "rb") as f:
            acc_bytes = f.read()
        pot_bytes = self._pothole_jpeg_bytes(exif_rotate_cw90=False)

        with tempfile.TemporaryDirectory() as td:
            disp, svc, client, orig = self._setup_isolated_server(td)
            try:
                # 1. Mobile accident report -> Hospital + Police + Laptop + Mobile Map
                r_mob_acc = client.post(
                    "/api/public/report",
                    data={
                        "type": "accident",
                        "lat": "28.613900",
                        "lng": "77.209000",
                        "place": "Connaught Place Outer Circle",
                        "description": "Two vehicle collision",
                        "image": (io.BytesIO(acc_bytes), "crash.jpg"),
                    },
                    headers={"X-Idempotency-Key": "e2e-mob-acc-1"},
                    content_type="multipart/form-data",
                )
                self.assertIn(r_mob_acc.status_code, (200, 201))
                mob_acc_body = r_mob_acc.get_json()
                self.assertTrue(mob_acc_body.get("confirmed"))
                mob_acc_id = mob_acc_body["incidents"][0]["id"]

                hosp_ops = client.get("/api/operations?portal=hospital").get_json()
                pol_ops = client.get("/api/operations?portal=police").get_json()
                self.assertTrue(any(c.get("id") == mob_acc_id for c in (hosp_ops.get("incidents") or [])))
                self.assertTrue(any(c.get("id") == mob_acc_id for c in (pol_ops.get("incidents") or [])))

                pre_ver = client.get("/api/public/hazards").get_json()["version"]

                # 2. Laptop AI detects pothole at CAM-084 -> appears on Mobile Map & /api/public/wait & PWD
                pot_b64 = base64.b64encode(pot_bytes).decode()
                r_lap_pot = client.post(
                    "/api/detect/infra",
                    json={
                        "frame": pot_b64,
                        "mode": "image",
                        "location": {"camera_id": "CAM-084"},
                        "stream_id": "laptop-cam-084",
                    },
                )
                self.assertEqual(r_lap_pot.status_code, 200)
                lap_pot_data = r_lap_pot.get_json()
                self.assertGreaterEqual(len(lap_pot_data.get("new_incidents", [])), 1)
                lap_pot_id = lap_pot_data["new_incidents"][0]["id"]

                # 3. Laptop AI detects severe accident at CAM-101 -> Hospital + Police + Mobile Map
                acc_b64 = base64.b64encode(acc_bytes).decode()
                r_lap_acc = client.post(
                    "/api/detect/accident",
                    json={
                        "frame": acc_b64,
                        "mode": "image",
                        "location": {"camera_id": "CAM-101"},
                        "stream_id": "laptop-cam-101",
                    },
                )
                self.assertEqual(r_lap_acc.status_code, 200)
                lap_acc_data = r_lap_acc.get_json()
                self.assertGreaterEqual(len(lap_acc_data.get("new_incidents", [])), 1)
                lap_acc_id = lap_acc_data["new_incidents"][0]["id"]

                # 4. Operator Override WITH frame stores real frame; WITHOUT frame does NOT fabricate placeholder
                r_ov_with = client.post(
                    "/api/incidents/create",
                    json={
                        "type": "damaged_sign",
                        "camera_id": "CAM-092",
                        "lat": 28.4595,
                        "lng": 77.0266,
                        "frame": pot_b64,
                        "source_name": "laptop_override",
                        "description": "Manual verification with CCTV frame",
                    },
                )
                self.assertEqual(r_ov_with.status_code, 200)
                ov_with_inc = r_ov_with.get_json()["incident"]
                self.assertTrue(ov_with_inc.get("has_evidence"))

                r_ov_no = client.post(
                    "/api/incidents/create",
                    json={
                        "type": "faded_crossing",
                        "lat": 28.4950,
                        "lng": 77.0890,
                        "location_name": "CyberHub Crossing",
                        "source_name": "manual",
                        "description": "Field report without photo",
                    },
                )
                self.assertEqual(r_ov_no.status_code, 200)
                ov_no_inc = r_ov_no.get_json()["incident"]
                self.assertFalse(ov_no_inc.get("has_evidence"))
                self.assertFalse(ov_no_inc.get("image_url") or ov_no_inc.get("evidence_url"))

                # Public Mobile Map must have ALL 5 incidents + wait must wake immediately with changed=True
                wait_res = client.get(f"/api/public/wait?since={pre_ver}&timeout=1").get_json()
                self.assertTrue(wait_res["changed"])
                hazard_ids = {h["id"] for h in wait_res["hazards"]}
                for expected_id in (mob_acc_id, lap_pot_id, lap_acc_id, ov_with_inc["id"], ov_no_inc["id"]):
                    self.assertIn(expected_id, hazard_ids)
            finally:
                self._restore_server(orig)

    def test_e2e_lifecycle_dedup_sse_recovery_and_sqlite_restart_persistence(self):
        import io
        import tempfile

        pot_bytes = self._pothole_jpeg_bytes(exif_rotate_cw90=False)
        acc_path = os.path.join(APP_DIR, "static", "samples", "accident_1.jpg")
        with open(acc_path, "rb") as f:
            acc_bytes = f.read()

        with tempfile.TemporaryDirectory() as td:
            disp, svc, client, orig = self._setup_isolated_server(td)
            try:
                # 1. Unified status lifecycle + PWD auto-clearing Police on infrastructure repair
                r1 = client.post(
                    "/api/public/report",
                    data={
                        "type": "pothole",
                        "lat": "28.540000",
                        "lng": "77.380000",
                        "place": "Sector 37 Crossing",
                        "road_type": "urban_road",
                        "image": (io.BytesIO(pot_bytes), "pot.jpg"),
                    },
                    headers={"X-Idempotency-Key": "e2e-life-1"},
                    content_type="multipart/form-data",
                )
                inc_id = r1.get_json()["incidents"][0]["id"]

                for st in ("Assigned", "In Progress", "Resolved"):
                    r_st = client.post(f"/api/incidents/{inc_id}/action", json={"status": st, "note": f"Stage {st}"})
                    self.assertEqual(r_st.status_code, 200)
                    detail = client.get(f"/api/incidents/{inc_id}").get_json()
                    self.assertEqual(detail["status"], st)
                    hzs = client.get("/api/public/hazards?include_resolved=1").get_json()["hazards"]
                    hz = next(h for h in hzs if h["id"] == inc_id)
                    self.assertEqual(hz["status"], st)

                # Separate pothole where PWD steps 0->1->2->3 must auto-clear Police & mark overall Resolved
                r2 = client.post(
                    "/api/public/report",
                    data={
                        "type": "pothole",
                        "lat": "28.560000",
                        "lng": "77.360000",
                        "place": "Sector 50 Noida",
                        "road_type": "urban_road",
                        "image": (io.BytesIO(pot_bytes), "pot2.jpg"),
                    },
                    headers={"X-Idempotency-Key": "e2e-life-2"},
                    content_type="multipart/form-data",
                )
                inc2_id = r2.get_json()["incidents"][0]["id"]
                client.post(f"/api/incidents/{inc2_id}/action", json={"authority": "pwd", "step": 3, "note": "Resurfaced"})
                inc2_detail = client.get(f"/api/incidents/{inc2_id}").get_json()
                self.assertEqual(inc2_detail["status"], "Resolved")

                # Rejected incident must be excluded from public mobile map & authority queues
                r3 = client.post(
                    "/api/incidents/create",
                    json={"type": "pothole", "lat": 28.58, "lng": 77.34, "location_name": "False Test", "source_name": "manual"},
                )
                rej_id = r3.get_json()["incident"]["id"]
                client.post(f"/api/incidents/{rej_id}/action", json={"status": "Rejected", "note": "False report"})
                self.assertNotIn(rej_id, {h["id"] for h in client.get("/api/public/hazards?include_resolved=1").get_json()["hazards"]})
                pwd_ids = {x.get("id") for x in (client.get("/api/operations?portal=pwd").get_json().get("incidents") or [])}
                self.assertNotIn(rej_id, pwd_ids)

                # 2. Idempotency + GPS spatial deduplication
                r_dup_key = client.post(
                    "/api/public/report",
                    data={
                        "type": "pothole",
                        "lat": "28.540000",
                        "lng": "77.380000",
                        "place": "Sector 37 Crossing",
                        "image": (io.BytesIO(pot_bytes), "pot.jpg"),
                    },
                    headers={"X-Idempotency-Key": "e2e-life-1"},
                    content_type="multipart/form-data",
                )
                dup_body = r_dup_key.get_json()
                self.assertTrue(dup_body.get("duplicate_prevented"))
                self.assertEqual(dup_body["incidents"][0]["id"], inc_id)

                r_acc_a = client.post(
                    "/api/public/report",
                    data={"type": "accident", "lat": "28.4100", "lng": "77.1100", "image": (io.BytesIO(acc_bytes), "a1.jpg")},
                    content_type="multipart/form-data",
                ).get_json()["incidents"][0]["id"]
                r_acc_b = client.post(
                    "/api/public/report",
                    data={"type": "accident", "lat": "28.7200", "lng": "77.4500", "image": (io.BytesIO(acc_bytes), "a2.jpg")},
                    content_type="multipart/form-data",
                ).get_json()["incidents"][0]["id"]
                self.assertNotEqual(r_acc_a, r_acc_b)  # Distinct GPS -> distinct accident incidents

                r_acc_same = client.post(
                    "/api/public/report",
                    data={"type": "accident", "lat": "28.41002", "lng": "77.11002", "image": (io.BytesIO(acc_bytes), "a3.jpg")},
                    content_type="multipart/form-data",
                ).get_json()["incidents"][0]["id"]
                self.assertEqual(r_acc_same, r_acc_a)  # Within 50m -> merged instead of duplicated

                # 3. SSE connected boot_id + wait boot_id mismatch recovery + mobile SOS persistence
                r_sos = client.post(
                    "/api/incidents/create",
                    json={"type": "severe_accident", "lat": 28.625, "lng": 77.215, "location_name": "112 Mobile SOS", "source_name": "mobile_sos"},
                )
                sos_id = r_sos.get_json()["incident"]["id"]

                r_wait_boot = client.get("/api/public/wait?since=999999&boot_id=stale_boot_id&timeout=1")
                wb = r_wait_boot.get_json()
                self.assertTrue(wb["changed"])
                self.assertEqual(wb["boot_id"], disp.boot_id)

                r_sse = client.get("/api/events", buffered=False)
                first_chunk = next(r_sse.response).decode("utf-8", errors="ignore")
                r_sse.close()
                self.assertIn("event: connected", first_chunk)
                self.assertIn("boot_id", first_chunk)

                # 4. Restart recovery from the same SQLite DB (including manual / mobile_sos records)
                prev_ver = disp.version
                prev_boot = disp.boot_id
                disp2 = MultiAgencyDispatcher(
                    data_file=os.path.join(td, "incidents_cache.json"),
                    evidence_dir=os.path.join(td, "static", "evidence"),
                    cameras_file=os.path.join(APP_DIR, "data", "cameras.json"),
                    seed_demo=False,
                    db_file=os.path.join(td, "roadnetra.db"),
                )
                self.assertNotEqual(disp2.boot_id, prev_boot)
                self.assertGreaterEqual(disp2.version, prev_ver)
                loaded_ids = {i["id"] for i in disp2.get_all_incidents()}
                for must_exist in (inc_id, inc2_id, r_acc_a, r_acc_b, sos_id):
                    self.assertIn(must_exist, loaded_ids)
                self.assertGreaterEqual(len(disp2.get_notifications(incident_id=inc_id)), 1)
            finally:
                self._restore_server(orig)


if __name__ == "__main__":
    unittest.main(verbosity=2)
