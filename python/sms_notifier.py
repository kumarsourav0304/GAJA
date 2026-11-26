"""
GajaAlert - SMS Notification Module
Sends SMS alerts on confirmed elephant detections via Twilio, Fast2SMS, or a custom Webhook.
Uses Python standard library only (urllib). Never fakes delivery when unconfigured.
"""
 
import base64
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
 
 
class SmsNotifier:
    """Handles SMS alert dispatch and configuration."""
 
    PROVIDERS = ("twilio", "fast2sms", "webhook")
 
    def __init__(self, config=None):
        self._lock = threading.Lock()
        self.enabled = False
        self.provider = "twilio"  # twilio | fast2sms | webhook
        self.to_number = ""
        # Twilio credentials
        self.twilio_sid = ""
        self.twilio_token = ""
        self.twilio_from = ""
        # Fast2SMS credentials
        self.fast2sms_api_key = ""
        # Generic webhook URL (e.g. Android SMS gateway / IFTTT / server)
        self.webhook_url = ""
 
        self.last_status = "not_configured"
        self.last_error = None
        self.last_sent_time = None
        self.sent_count = 0
 
        if config:
            self.update_config(config)
 
    def update_config(self, cfg):
        with self._lock:
            if "enabled" in cfg:
                self.enabled = bool(cfg["enabled"])
            if "provider" in cfg and cfg["provider"] in self.PROVIDERS:
                self.provider = str(cfg["provider"])
            if "to_number" in cfg:
                self.to_number = str(cfg["to_number"]).strip()
            if "twilio_sid" in cfg:
                self.twilio_sid = str(cfg["twilio_sid"]).strip()
            if "twilio_token" in cfg and cfg["twilio_token"] != "********":
                self.twilio_token = str(cfg["twilio_token"]).strip()
            if "twilio_from" in cfg:
                self.twilio_from = str(cfg["twilio_from"]).strip()
            if "fast2sms_api_key" in cfg and cfg["fast2sms_api_key"] != "********":
                self.fast2sms_api_key = str(cfg["fast2sms_api_key"]).strip()
            if "webhook_url" in cfg:
                self.webhook_url = str(cfg["webhook_url"]).strip()
 
            self.last_status = "ready" if self.is_configured_locked() else "not_configured"
 
    def is_configured_locked(self):
        if self.provider == "twilio":
            return bool(self.twilio_sid and self.twilio_token and self.twilio_from and self.to_number)
        if self.provider == "fast2sms":
            return bool(self.fast2sms_api_key and self.to_number)
        if self.provider == "webhook":
            return bool(self.webhook_url)
        return False
 
    def is_configured(self):
        with self._lock:
            return self.is_configured_locked()
 
    def get_public_status(self):
        """Return safe status & masked configuration for dashboard display."""
        with self._lock:
            return {
                "enabled": self.enabled,
                "configured": self.is_configured_locked(),
                "provider": self.provider,
                "to_number": self.to_number,
                "twilio_sid": self.twilio_sid,
                "twilio_from": self.twilio_from,
                "has_twilio_token": bool(self.twilio_token),
                "has_fast2sms_key": bool(self.fast2sms_api_key),
                "webhook_url": self.webhook_url,
                "last_status": self.last_status,
                "last_error": self.last_error,
                "last_sent_time": self.last_sent_time,
                "sent_count": self.sent_count,
            }
 
    def export_config(self):
        """Return raw config dictionary for persistence in settings.json."""
        with self._lock:
            return {
                "enabled": self.enabled,
                "provider": self.provider,
                "to_number": self.to_number,
                "twilio_sid": self.twilio_sid,
                "twilio_token": self.twilio_token,
                "twilio_from": self.twilio_from,
                "fast2sms_api_key": self.fast2sms_api_key,
                "webhook_url": self.webhook_url,
            }
 
    @staticmethod
    def format_alert_message(event_id, confidence, distance_cm=-1.0, zone="no_echo",
                             gps_valid=False, lat=0.0, lon=0.0, gps_source="none"):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dist_txt = f"{distance_cm:.1f} cm ({zone})" if distance_cm and distance_cm > 0 else "No ultrasonic echo"
        if gps_valid or gps_source in ("live_gps", "saved_station"):
            src_tag = "Live GPS" if gps_source == "live_gps" else ("Saved Station" if gps_source == "saved_station" else "GPS")
            gps_txt = f"{lat:.6f}, {lon:.6f} ({src_tag}) https://maps.google.com/?q={lat:.6f},{lon:.6f}"
        else:
            gps_txt = "No GPS fix"
        return (
            f"GAJAALERT WARNING (Event #{event_id})\n"
            f"Elephant confirmed ({confidence * 100:.0f}% conf)\n"
            f"Nearby object: {dist_txt}\n"
            f"Station GPS: {gps_txt}\n"
            f"Time: {ts}"
        )
 
    def send_sms(self, message_text, event_payload=None, force=False):
        """Dispatch SMS synchronously. Use force=True for manual Test SMS."""
        with self._lock:
            enabled = self.enabled or force
            configured = self.is_configured_locked()
            provider = self.provider
            to_number = self.to_number
            sid = self.twilio_sid
            token = self.twilio_token
            from_num = self.twilio_from
            f2s_key = self.fast2sms_api_key
            webhook = self.webhook_url
 
        if not enabled:
            return {"sent": False, "status": "disabled", "error": "SMS alerts are disabled."}
        if not configured:
            with self._lock:
                self.last_status = "not_configured"
                self.last_error = "Missing SMS provider credentials or target phone number."
            return {"sent": False, "status": "not_configured", "error": self.last_error}
 
        try:
            if provider == "twilio":
                self._send_twilio(sid, token, from_num, to_number, message_text)
            elif provider == "fast2sms":
                self._send_fast2sms(f2s_key, to_number, message_text)
            elif provider == "webhook":
                self._send_webhook(webhook, to_number, message_text, event_payload)
 
            with self._lock:
                self.last_status = "sent"
                self.last_error = None
                self.last_sent_time = datetime.now().strftime("%H:%M:%S")
                self.sent_count += 1
            return {"sent": True, "status": "sent", "to": to_number, "provider": provider}
 
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            err = f"HTTP {e.code}: {body or e.reason}"
            with self._lock:
                self.last_status = "failed"
                self.last_error = err
            return {"sent": False, "status": "failed", "error": err}
        except Exception as e:
            err = str(e)
            with self._lock:
                self.last_status = "failed"
                self.last_error = err
            return {"sent": False, "status": "failed", "error": err}
 
    def _send_twilio(self, sid, token, from_num, to_num, text):
        url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
        data = urllib.parse.urlencode({
            "To": to_num,
            "From": from_num,
            "Body": text,
        }).encode("utf-8")
        auth = base64.b64encode(f"{sid}:{token}".encode("utf-8")).decode("ascii")
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Authorization", f"Basic {auth}")
        req.add_header("Content-Type", "application/x-www-form-urlencoded")
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status >= 300:
                raise RuntimeError(f"Twilio returned status {resp.status}")
 
    def _send_fast2sms(self, api_key, to_num, text):
        # Fast2SMS expects 10-digit Indian numbers or comma-separated digits
        cleaned = "".join(ch for ch in to_num if ch.isdigit())
        if len(cleaned) > 10 and cleaned.startswith("91"):
            cleaned = cleaned[2:]
        url = "https://www.fast2sms.com/dev/bulkV2"
        payload = json.dumps({
            "route": "q",
            "message": text,
            "numbers": cleaned,
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST")
        req.add_header("authorization", api_key)
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            if parsed.get("return") is not True:
                raise RuntimeError(parsed.get("message", "Fast2SMS rejected request"))
 
    def _send_webhook(self, url, to_num, text, event_payload):
        payload = json.dumps({
            "to": to_num,
            "message": text,
            "event": event_payload or {},
            "timestamp": datetime.now().isoformat(),
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status >= 300:
                raise RuntimeError(f"Webhook returned status {resp.status}")
