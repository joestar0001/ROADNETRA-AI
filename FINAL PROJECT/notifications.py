"""
Authority Notification Engine for Road Rakshak AI.

Routes verified incidents to each assigned authority across:
  1. In-app portal inbox (always active, persisted to SQLite & pushed via SSE)
  2. Configured HTTP Webhooks / 112 CAD endpoint (only when URL is set in .env)
  3. Configured SMTP Email alerts (only when SMTP_HOST + recipient email are set in .env)
  4. Configured SMS gateway via Twilio REST API (only when TWILIO_* + phone are set in .env)

Delivery outcomes are recorded honestly: external channels without credentials are logged as
`skipped_unconfigured` and are never fabricated as sent.
"""
import base64
import json
import smtplib
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from email.message import EmailMessage

import config


AUTHORITY_DASHBOARDS = {
    "pwd": "/pwd",
    "nhai": "/pwd",
    "pol": "/police",
    "hosp": "/hospital",
}

AUTHORITY_LABELS = {
    "pwd": "Municipal / State PWD",
    "nhai": "NHAI",
    "hosp": "108 Emergency & Hospital",
    "pol": "Traffic Police",
}


def _env(key, default=""):
    return config.settings.str(key, default)


def _webhook_target(auth_key, inc):
    specific = _env(f"AUTHORITY_WEBHOOK_{auth_key.upper()}", "")
    if specific:
        return specific
    if auth_key in ("hosp", "pol") and inc.get("severity") == "Critical":
        cad = _env("CAD_WEBHOOK_URL", "")
        if cad:
            return cad
    return _env("AUTHORITY_WEBHOOK_URL", "")


def _email_target(auth_key):
    return _env(f"NOTIFY_EMAIL_{auth_key.upper()}", "") or _env("NOTIFY_EMAIL_ALL", "")


def _sms_target(auth_key):
    return _env(f"NOTIFY_SMS_{auth_key.upper()}", "")


def _build_body(inc, auth_key, event_type):
    kind = str(inc.get("type", "hazard")).replace("_", " ").title()
    lat, lng = inc.get("lat"), inc.get("lng")
    coord = f"{lat:.6f}, {lng:.6f}" if lat is not None and lng is not None else "Unknown"
    return {
        "incident_id": inc["id"],
        "authority": auth_key,
        "authority_name": AUTHORITY_LABELS.get(auth_key, auth_key),
        "event_type": event_type,
        "hazard_type": inc.get("type"),
        "title": inc.get("title"),
        "description": inc.get("description") or inc.get("judge_reason") or kind,
        "severity": inc.get("severity"),
        "priority": inc.get("priority"),
        "confidence_pct": inc.get("confidence_pct"),
        "lat": lat,
        "lng": lng,
        "location_name": inc.get("location_name") or inc.get("place"),
        "coordinates": coord,
        "timestamp": inc.get("detected_at"),
        "source": inc.get("origin") or inc.get("source"),
        "status": inc.get("status"),
        "evidence_url": inc.get("image_url"),
        "raw_image_url": inc.get("raw_image_url"),
        "crop_url": inc.get("crop_url"),
        "dashboard_link": AUTHORITY_DASHBOARDS.get(auth_key, "/"),
        "detail_link": f"/frontend/screens/incident-detail.html?id={urllib.parse.quote(inc['id'])}",
    }


def _send_webhook(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "RoadRakshakAI/1.0"},
        method="POST",
    )
    timeout = config.settings.float("NOTIFY_WEBHOOK_TIMEOUT_S", 3.0)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = getattr(resp, "status", 200)
            if 200 <= code < 300:
                return "delivered", f"HTTP {code}"
            return "failed", f"HTTP {code}"
    except urllib.error.HTTPError as e:
        return "failed", f"HTTP {e.code}: {e.reason}"
    except Exception as e:
        return "failed", str(e)


def _send_email(recipients, payload):
    host = _env("SMTP_HOST", "")
    port = config.settings.int("SMTP_PORT", 587)
    user = _env("SMTP_USER", "")
    password = _env("SMTP_PASS", "")
    sender = _env("SMTP_FROM", "") or user
    if not host or not sender:
        return "skipped_unconfigured", "Missing SMTP_HOST / SMTP_FROM credentials in .env"
    msg = EmailMessage()
    msg["Subject"] = f"[{payload['priority']} {payload['severity']}] {payload['hazard_type']} · {payload['incident_id']}"
    msg["From"] = sender
    msg["To"] = recipients
    msg.set_content(
        f"Road Rakshak AI Incident Alert\n"
        f"Incident ID: {payload['incident_id']}\n"
        f"Hazard: {payload['title']}\n"
        f"Severity: {payload['priority']} {payload['severity']}\n"
        f"Location: {payload['location_name']} ({payload['coordinates']})\n"
        f"Timestamp: {payload['timestamp']}\n"
        f"Source: {payload['source']}\n"
        f"Status: {payload['status']}\n"
        f"Evidence: {payload['evidence_url'] or 'None'}\n"
        f"Dashboard: {payload['dashboard_link']}\n"
    )
    try:
        with smtplib.SMTP(host, port, timeout=5) as smtp:
            if config.settings.bool("SMTP_TLS", True):
                smtp.starttls()
            if user and password:
                smtp.login(user, password)
            smtp.send_message(msg)
        return "delivered", f"Sent via {host}:{port}"
    except Exception as e:
        return "failed", str(e)


def _send_sms(to_number, payload):
    sid = _env("TWILIO_ACCOUNT_SID", "")
    token = _env("TWILIO_AUTH_TOKEN", "")
    from_num = _env("TWILIO_FROM", "")
    if not (sid and token and from_num):
        return "skipped_unconfigured", "Missing TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN / TWILIO_FROM in .env"
    body = (
        f"[Road Rakshak {payload['priority']}] {payload['hazard_type']} "
        f"at {payload['location_name']} ({payload['coordinates']}) ID {payload['incident_id']}"
    )[:155]
    data = urllib.parse.urlencode({"To": to_number, "From": from_num, "Body": body}).encode("utf-8")
    url = f"https://api.twilio.com/2010-04-01/Accounts/{urllib.parse.quote(sid)}/Messages.json"
    auth = base64.b64encode(f"{sid}:{token}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Basic {auth}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=4) as resp:
            code = getattr(resp, "status", 200)
            return ("delivered", f"Twilio HTTP {code}") if 200 <= code < 300 else ("failed", f"Twilio HTTP {code}")
    except Exception as e:
        return "failed", str(e)


def dispatch_notifications(inc, event_type="incident.created"):
    """
    Create persistent in-app notifications for every assigned authority and
    attempt configured webhook / email / SMS deliveries without inventing successes.
    """
    now = datetime.now()
    now_iso = now.isoformat(timespec="seconds")
    records = []
    authorities = list(inc.get("authorities") or [])

    for idx, auth_key in enumerate(authorities):
        payload = _build_body(inc, auth_key, event_type)

        # 1. Internal persisted authority portal inbox (real delivery channel inside Road Rakshak AI)
        records.append({
            "id": f"NTF-{inc['id']}-{auth_key}-inapp-{int(now.timestamp())}-{idx}",
            "incident_id": inc["id"],
            "authority": auth_key,
            "channel": "in_app",
            "target": AUTHORITY_DASHBOARDS.get(auth_key, "/"),
            "status": "delivered",
            "error": None,
            "acked_at": None,
            "created_at": now_iso,
            "payload": payload,
        })

        # 2. Webhook / CAD Gateway (only delivered if URL configured in .env)
        wh_url = _webhook_target(auth_key, inc)
        if wh_url:
            st, detail = _send_webhook(wh_url, payload)
        else:
            st, detail = "skipped_unconfigured", "No AUTHORITY_WEBHOOK / CAD_WEBHOOK_URL configured in .env"
        records.append({
            "id": f"NTF-{inc['id']}-{auth_key}-webhook-{int(now.timestamp())}-{idx}",
            "incident_id": inc["id"],
            "authority": auth_key,
            "channel": "webhook",
            "target": wh_url or None,
            "status": st,
            "error": None if st == "delivered" else detail,
            "acked_at": None,
            "created_at": now_iso,
            "payload": payload,
        })

        # 3. Email (only if SMTP + target configured)
        email_to = _email_target(auth_key)
        if email_to:
            st, detail = _send_email(email_to, payload)
        else:
            st, detail = "skipped_unconfigured", f"No NOTIFY_EMAIL_{auth_key.upper()} or SMTP configured in .env"
        records.append({
            "id": f"NTF-{inc['id']}-{auth_key}-email-{int(now.timestamp())}-{idx}",
            "incident_id": inc["id"],
            "authority": auth_key,
            "channel": "email",
            "target": email_to or None,
            "status": st,
            "error": None if st == "delivered" else detail,
            "acked_at": None,
            "created_at": now_iso,
            "payload": payload,
        })

        # 4. SMS (only if Twilio creds + target configured)
        sms_to = _sms_target(auth_key)
        if sms_to:
            st, detail = _send_sms(sms_to, payload)
        else:
            st, detail = "skipped_unconfigured", f"No NOTIFY_SMS_{auth_key.upper()} or Twilio creds configured in .env"
        records.append({
            "id": f"NTF-{inc['id']}-{auth_key}-sms-{int(now.timestamp())}-{idx}",
            "incident_id": inc["id"],
            "authority": auth_key,
            "channel": "sms",
            "target": sms_to or None,
            "status": st,
            "error": None if st == "delivered" else detail,
            "acked_at": None,
            "created_at": now_iso,
            "payload": payload,
        })

    return records, summarize_notifications(records)


def summarize_notifications(records):
    in_app = [r for r in records if r.get("channel") == "in_app"]
    ext = [r for r in records if r.get("channel") != "in_app"]
    return {
        "in_app_delivered": sum(1 for r in in_app if r.get("status") == "delivered"),
        "in_app_acked": sum(1 for r in in_app if r.get("acked_at")),
        "external_delivered": sum(1 for r in ext if r.get("status") == "delivered"),
        "external_failed": sum(1 for r in ext if r.get("status") == "failed"),
        "external_unconfigured": sum(1 for r in ext if r.get("status") == "skipped_unconfigured"),
        "total_records": len(records),
    }
