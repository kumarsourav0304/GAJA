"""
GajaAlert - Command Center Dashboard Server
Web-based real-time monitoring, sensor telemetry, and PIR-triggered AI pipeline.
 
Architecture (per GajaAlert Handbook):
  - Path 1: Arduino UNO R4 WiFi -> USB Serial -> Laptop (PIR, HC-SR04, GPS)
  - Path 2: Android Phone (DroidCam) -> OpenCV -> Laptop (Live video frames)
  - Path 3: Laptop -> USB Serial -> Arduino (ALERT / SILENCE commands)
 
Usage:
    python dashboard.py                  # Full system (PIR-triggered mode)
    python dashboard.py --no-arduino     # Without Arduino (PIR-triggered + Simulator/Continuous toggle)
    python dashboard.py --continuous     # Start directly in Continuous AI mode
    python dashboard.py --port 5000      # Custom HTTP port
"""
 
import argparse
import json
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
 
import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, Response, send_from_directory
from flask_socketio import SocketIO
 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
 
from camera_stream import CameraStream
from elephant_detector import ElephantDetector
from event_manager import EventManager
from serial_reader import SerialReader, SensorData, list_serial_ports
from sms_notifier import SmsNotifier
 
 
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["SECRET_KEY"] = os.urandom(32)
socketio = SocketIO(app, async_mode="threading")
 
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
 
# Shared runtime locks & references
state_lock = threading.Lock()
frame_lock = threading.Lock()
serial_lock = threading.Lock()
 
camera = None
detector = None
serial_reader = None
event_mgr = None
sms_notifier = SmsNotifier()
latest_display_frame = None
system_logs = deque(maxlen=60)
 
# Live pipeline & telemetry state
state = {
    "status": "INITIALIZING",
    "stage": "BOOT",  # BOOT | IDLE | PIR_WARMUP | SCANNING | CONFIRMING | ALERT_ACTIVE | COOLDOWN | CAMERA_ERROR
    "trigger_mode": "pir_triggered",  # pir_triggered | continuous
    "uptime_start": time.time(),
    "camera": {
        "connected": False,
        "index": 1,
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "dropped_frames": 0,
        "error": None,
    },
    "arduino": {
        "connected": False,
        "port": "COM3",
        "baud_rate": 9600,
        "warmup_done": None,
        "rx_count": 0,
        "parse_errors": 0,
        "last_msg_age_ms": None,
        "last_ack": None,
        "error": None,
    },
    "ai": {
        "loaded": False,
        "model_name": "yolo11m.pt",
        "image_size": 640,
        "use_tta": False,
        "cuda_available": False,
        "device_name": "Initializing...",
        "inference_ms": 0.0,
        "confidence": 0.0,
        "confidence_threshold": 0.35,
        "consecutive": 0,
        "confirmation_needed": 3,
        "confirmation_window": 5,
        "confirmed": False,
        "other_detections": [],
    },
    "image_quality": {
        "brightness": 0.0,
        "sharpness": 0.0,
        "is_dark": False,
        "is_blurry": False,
        "preprocessing_enabled": True,
        "enhancements": [],
    },
    "pipeline": {
        "current_event_id": 0,
        "trigger_source": None,
        "is_scanning": False,
        "scan_window": 12,
        "scan_remaining": 0.0,
        "ultrasonic_active": False,
        "ultrasonic_window": 15,
        "ultrasonic_remaining": 0.0,
        "require_ultrasonic_confirm": False,
        "ultrasonic_confirm_max_cm": 200.0,
        "buzzer_active": False,
        "buzzer_remaining": 0.0,
        "cooldown_active": False,
        "cooldown_remaining": 0.0,
        "last_motion_to_confirm_ms": None,
    },
    "sensor": {
        "pir_active": False,
        "pir_event_count": 0,
        "distance_cm": -1.0,
        "zone": "no_echo",
        "gps_valid": False,
        "gps_live_fix": False,
        "gps_source": "none",
        "gps_sats": 0,
        "gps_hdop": 99.9,
        "gps_chars": 0,
        "gps_age_ms": -1,
        "latitude": 0.0,
        "longitude": 0.0,
        "raw_line": "",
        "simulated": False,
    },
    "station_gps": {
        "enabled": False,
        "auto_save_last_fix": True,
        "latitude": 0.0,
        "longitude": 0.0,
        "saved_at": None,
    },
    "leds": {
        "safe": True,
        "near": False,
        "warning": False,
        "critical": False,
        "buzzer": False,
    },
    "stats": {
        "session_events": 0,
        "session_confirmed": 0,
        "session_unconfirmed": 0,
        "total_logged": 0,
        "last_alert_time": None,
    },
}
 
# Active trigger timers & simulation context
runtime = {
    "scan_start_time": 0.0,
    "is_scanning": False,
    "ultrasonic_until": 0.0,
    "buzzer_until": 0.0,
    "alert_banner_until": 0.0,
    "current_event_id": 0,
    "trigger_source": "pir",
    "best_frame_info": None,
    "best_annotated_frame": None,
    "sim_pir_until": 0.0,
    "sim_distance_cm": None,
    "sim_event_counter": 0,
    "pending_detector_reset": False,
    "serial_auto_retry": False,
    "serial_retry_in_progress": False,
    "last_gps_autosave": 0.0,
    "settings": {},
}
 
 
def add_log(source, message):
    entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "source": source,
        "message": message,
    }
    with state_lock:
        system_logs.append(entry)
 
 
def load_settings():
    config_path = os.path.join(PROJECT_ROOT, "config", "settings.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}
 
 
def save_settings_file():
    """Persist runtime settings and SMS config back to config/settings.json."""
    config_path = os.path.join(PROJECT_ROOT, "config", "settings.json")
    merged = load_settings()
    with state_lock:
        merged["camera_index"] = state["camera"]["index"]
        merged["serial_port"] = state["arduino"]["port"]
        merged["baud_rate"] = state["arduino"]["baud_rate"]
        merged["model_path"] = state["ai"]["model_name"]
        merged["image_size"] = state["ai"]["image_size"]
        merged["use_tta"] = state["ai"]["use_tta"]
        merged["confidence_threshold"] = state["ai"]["confidence_threshold"]
        merged["confirmation_frames"] = state["ai"]["confirmation_needed"]
        merged["confirmation_window"] = state["ai"]["confirmation_window"]
        merged["enable_preprocessing"] = state["image_quality"]["preprocessing_enabled"]
        merged["scan_window_seconds"] = state["pipeline"]["scan_window"]
        merged["ultrasonic_scan_seconds"] = state["pipeline"]["ultrasonic_window"]
        merged["require_ultrasonic_confirm"] = state["pipeline"]["require_ultrasonic_confirm"]
        merged["ultrasonic_confirm_max_cm"] = state["pipeline"]["ultrasonic_confirm_max_cm"]
        merged["station_gps"] = dict(state["station_gps"])
    merged["sms"] = sms_notifier.export_config()
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=4)
 
 
def apply_station_gps_config(cfg):
    """Apply saved station GPS fallback settings into shared state cleanly."""
    if not isinstance(cfg, dict):
        return
    with state_lock:
        sg = state["station_gps"]
        if "enabled" in cfg:
            sg["enabled"] = bool(cfg["enabled"])
        if "auto_save_last_fix" in cfg:
            sg["auto_save_last_fix"] = bool(cfg["auto_save_last_fix"])
        if "latitude" in cfg and cfg["latitude"] is not None:
            sg["latitude"] = float(cfg["latitude"])
        if "longitude" in cfg and cfg["longitude"] is not None:
            sg["longitude"] = float(cfg["longitude"])
        if "saved_at" in cfg:
            sg["saved_at"] = cfg["saved_at"]
 
        if not state["sensor"].get("gps_live_fix"):
            has_coords = abs(sg["latitude"]) > 1e-6 or abs(sg["longitude"]) > 1e-6
            if sg["enabled"] and has_coords:
                state["sensor"]["gps_valid"] = True
                state["sensor"]["gps_source"] = "saved_station"
                state["sensor"]["latitude"] = round(sg["latitude"], 6)
                state["sensor"]["longitude"] = round(sg["longitude"], 6)
            else:
                state["sensor"]["gps_valid"] = False
                state["sensor"]["gps_source"] = "none"
                state["sensor"]["latitude"] = 0.0
                state["sensor"]["longitude"] = 0.0
 
 
def resolve_gps_state(sensor_data):
    """Resolve effective station GPS coords & NMEA diagnostics (live vs fallback)."""
    now = time.time()
    gps_sats = int(sensor_data.gps_sats) if sensor_data else 0
    gps_hdop = float(sensor_data.gps_hdop) if sensor_data else 99.9
    gps_chars = int(sensor_data.gps_chars) if sensor_data else 0
    gps_age_ms = int(sensor_data.gps_age_ms) if sensor_data else -1
 
    raw_live = bool(
        sensor_data
        and sensor_data.gps_valid
        and (abs(sensor_data.latitude) > 1e-6 or abs(sensor_data.longitude) > 1e-6)
    )
 
    if raw_live:
        lat = round(float(sensor_data.latitude), 6)
        lon = round(float(sensor_data.longitude), 6)
        should_persist = False
        with state_lock:
            sg = state["station_gps"]
            if sg.get("auto_save_last_fix", True):
                moved = abs(sg["latitude"] - lat) > 0.0001 or abs(sg["longitude"] - lon) > 0.0001
                stale_cache = (now - runtime["last_gps_autosave"]) >= 300.0
                if (not sg["enabled"]) or moved or stale_cache:
                    sg["enabled"] = True
                    sg["latitude"] = lat
                    sg["longitude"] = lon
                    sg["saved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    runtime["last_gps_autosave"] = now
                    should_persist = True
        if should_persist:
            save_settings_file()
            add_log("GPS", f"Auto-saved live station fix ({lat:.6f}, {lon:.6f})")
        return {
            "gps_valid": True,
            "gps_live_fix": True,
            "gps_source": "live_gps",
            "latitude": lat,
            "longitude": lon,
            "gps_sats": gps_sats,
            "gps_hdop": gps_hdop,
            "gps_chars": gps_chars,
            "gps_age_ms": gps_age_ms,
        }
 
    with state_lock:
        sg = dict(state["station_gps"])
    has_saved = abs(sg["latitude"]) > 1e-6 or abs(sg["longitude"]) > 1e-6
    if sg.get("enabled") and has_saved:
        return {
            "gps_valid": True,
            "gps_live_fix": False,
            "gps_source": "saved_station",
            "latitude": round(float(sg["latitude"]), 6),
            "longitude": round(float(sg["longitude"]), 6),
            "gps_sats": gps_sats,
            "gps_hdop": gps_hdop,
            "gps_chars": gps_chars,
            "gps_age_ms": gps_age_ms,
        }
 
    return {
        "gps_valid": False,
        "gps_live_fix": False,
        "gps_source": "none",
        "latitude": 0.0,
        "longitude": 0.0,
        "gps_sats": gps_sats,
        "gps_hdop": gps_hdop,
        "gps_chars": gps_chars,
        "gps_age_ms": gps_age_ms,
    }
 
 
# Initialize SMS notifier & station GPS config from disk at import time
_boot_settings = load_settings()
sms_notifier.update_config(_boot_settings.get("sms", {}))
apply_station_gps_config(_boot_settings.get("station_gps", {}))
 
 
def normalize_event(ev):
    """Attach a safe web-accessible image_url to an event dictionary."""
    item = dict(ev)
    img_path = item.get("image_path")
    if img_path:
        basename = os.path.basename(img_path)
        item["image_filename"] = basename
        item["image_url"] = f"/api/evidence/{basename}"
    else:
        item["image_filename"] = None
        item["image_url"] = None
    return item
 
 
def load_events_history(limit=100):
    """Load recent events from JSONL log."""
    rel_log = runtime["settings"].get("event_log_file", "output/events.jsonl")
    log_file = os.path.join(PROJECT_ROOT, rel_log)
    events = []
    if os.path.exists(log_file):
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(normalize_event(json.loads(line)))
                except json.JSONDecodeError:
                    pass
    return events[-limit:]
 
 
def compute_zone(dist_cm):
    if dist_cm is None or dist_cm <= 0:
        return "no_echo"
    if dist_cm <= 25.0:
        return "critical"
    if dist_cm <= 50.0:
        return "warning"
    if dist_cm <= 100.0:
        return "near"
    return "safe"
 
 
def build_placeholder_frame(title, subtitle):
    """Generate a clean diagnostic standby image when camera is unavailable."""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[:] = (16, 13, 10)  # BGR dark obsidian
    cv2.putText(img, title, (70, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (148, 163, 184), 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (70, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 116, 139), 1, cv2.LINE_AA)
    cv2.putText(img, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (70, 430),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (71, 85, 105), 1, cv2.LINE_AA)
    return img
 
 
def trigger_pir_investigation(event_id, source="pir", sim_distance_cm=None):
    """Start or extend a PIR-triggered AI & ultrasonic investigation window."""
    now = time.time()
    scan_window = runtime["settings"].get("scan_window_seconds", 12)
    ultra_window = runtime["settings"].get("ultrasonic_scan_seconds", 15)
 
    with state_lock:
        already_scanning = runtime["is_scanning"]
        runtime["current_event_id"] = int(event_id)
        runtime["trigger_source"] = source
        runtime["scan_start_time"] = now
        runtime["is_scanning"] = True
        runtime["ultrasonic_until"] = now + ultra_window
        if not already_scanning:
            runtime["best_frame_info"] = None
            runtime["best_annotated_frame"] = None
            runtime["pending_detector_reset"] = True
        if source == "simulated_pir":
            runtime["sim_pir_until"] = now + 3.0
            runtime["sim_distance_cm"] = sim_distance_cm
            state["sensor"]["pir_event_count"] += 1
            state["sensor"]["pir_active"] = True
            state["sensor"]["simulated"] = True
            if sim_distance_cm is not None:
                state["sensor"]["distance_cm"] = round(float(sim_distance_cm), 1)
                state["sensor"]["zone"] = compute_zone(sim_distance_cm)
        else:
            state["sensor"]["pir_event_count"] = max(state["sensor"]["pir_event_count"], int(event_id))
            state["sensor"]["pir_active"] = True
 
        state["pipeline"]["current_event_id"] = int(event_id)
        state["pipeline"]["trigger_source"] = source
        state["pipeline"]["is_scanning"] = True
        state["pipeline"]["scan_window"] = scan_window
        state["pipeline"]["scan_remaining"] = float(scan_window)
        state["pipeline"]["ultrasonic_active"] = True
        state["pipeline"]["ultrasonic_window"] = ultra_window
        state["pipeline"]["ultrasonic_remaining"] = float(ultra_window)
 
    verb = "extended" if already_scanning else "triggered"
    add_log("PIR", f"Event #{event_id} ({source}) -> Camera AI ({scan_window}s) & Ultrasonic ({ultra_window}s) {verb}")
 
 
def build_snapshot_payload():
    """Create a thread-safe snapshot of state + logs for REST & WebSocket."""
    uptime = int(time.time() - state["uptime_start"])
    hours, rem = divmod(uptime, 3600)
    minutes, seconds = divmod(rem, 60)
 
    with state_lock:
        payload = json.loads(json.dumps(state))
        payload["uptime"] = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        payload["logs"] = list(system_logs)[-25:]
 
    payload["sms"] = sms_notifier.get_public_status()
 
    if serial_reader:
        diag = serial_reader.get_diagnostics()
        payload["arduino"].update({
            "connected": diag["connected"],
            "port": diag["port"],
            "baud_rate": diag["baud_rate"],
            "warmup_done": diag["warmup_done"],
            "rx_count": diag["rx_count"],
            "parse_errors": diag["parse_errors"],
            "last_msg_age_ms": diag["last_msg_age_ms"],
            "last_ack": diag["last_ack"],
            "error": diag["last_error"],
        })
        payload["serial_logs"] = diag["logs"][-20:]
    else:
        payload["serial_logs"] = []
 
    return payload
 
 
# ── HTTP Routes ──
 
@app.route("/")
def index():
    return render_template("dashboard.html")
 
 
@app.route("/api/status")
def api_status():
    return jsonify(build_snapshot_payload())
 
 
@app.route("/api/events")
def api_events():
    return jsonify(load_events_history(limit=100))
 
 
@app.route("/api/evidence/<path:filename>")
def api_evidence(filename):
    rel_dir = runtime["settings"].get("event_images_dir", "output/event_images")
    images_dir = os.path.join(PROJECT_ROOT, rel_dir)
    safe_name = os.path.basename(filename)
    return send_from_directory(images_dir, safe_name)
 
 
@app.route("/api/ports")
def api_ports():
    return jsonify({"ports": list_serial_ports()})
 
 
@app.route("/api/control/mode", methods=["POST"])
def api_control_mode():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode")
    if mode not in ("pir_triggered", "continuous"):
        return jsonify({"ok": False, "error": "Invalid mode"}), 400
 
    with state_lock:
        state["trigger_mode"] = mode
        if mode == "continuous":
            runtime["is_scanning"] = False
            state["pipeline"]["is_scanning"] = False
        if detector:
            detector.reset()
 
    add_log("SYS", f"Switched operating mode to {mode.upper()}")
    return jsonify({"ok": True, "mode": mode})
 
 
@app.route("/api/control/simulate_pir", methods=["POST"])
def api_simulate_pir():
    data = request.get_json(silent=True) or {}
    dist = data.get("distance_cm")
    if dist is not None:
        try:
            dist = float(dist)
        except (ValueError, TypeError):
            dist = None
 
    with state_lock:
        runtime["sim_event_counter"] += 1
        next_id = max(runtime["current_event_id"], state["sensor"]["pir_event_count"], 100) + 1
 
    trigger_pir_investigation(next_id, source="simulated_pir", sim_distance_cm=dist)
    return jsonify({"ok": True, "event_id": next_id})
 
 
@app.route("/api/control/silence", methods=["POST"])
def api_silence():
    sent = False
    if serial_reader and serial_reader.is_connected:
        sent = serial_reader.send_command("SILENCE")
 
    with state_lock:
        runtime["buzzer_until"] = 0.0
        runtime["alert_banner_until"] = 0.0
        state["pipeline"]["buzzer_active"] = False
        state["pipeline"]["buzzer_remaining"] = 0.0
        state["leds"]["buzzer"] = False
 
    add_log("ACT", f"Alert silenced (Arduino TX: {'sent' if sent else 'offline'})")
    return jsonify({"ok": True, "serial_sent": sent})
 
 
@app.route("/api/control/test_buzzer", methods=["POST"])
def api_test_buzzer():
    sent = False
    if serial_reader and serial_reader.is_connected:
        sent = serial_reader.send_command("ALERT")
 
    dur = runtime["settings"].get("buzzer_duration_seconds", 4)
    with state_lock:
        runtime["buzzer_until"] = time.time() + dur
 
    add_log("ACT", f"Buzzer test triggered ({dur}s, Arduino TX: {'sent' if sent else 'offline'})")
    return jsonify({"ok": True, "serial_sent": sent})
 
 
@app.route("/api/control/settings", methods=["POST"])
def api_update_settings():
    data = request.get_json(silent=True) or {}
    updated = {}
 
    if "confidence_threshold" in data and detector:
        val = max(0.10, min(0.95, float(data["confidence_threshold"])))
        detector.confidence = val
        with state_lock:
            state["ai"]["confidence_threshold"] = val
        updated["confidence_threshold"] = val
 
    if "confirmation_frames" in data and detector:
        val = max(1, min(10, int(data["confirmation_frames"])))
        detector.update_confirmation_rules(confirmation_frames=val)
        with state_lock:
            state["ai"]["confirmation_needed"] = detector.confirmation_frames
            state["ai"]["confirmation_window"] = detector.confirmation_window
        updated["confirmation_frames"] = val
 
    if "confirmation_window" in data and detector:
        val = max(1, min(12, int(data["confirmation_window"])))
        detector.update_confirmation_rules(confirmation_window=val)
        with state_lock:
            state["ai"]["confirmation_window"] = detector.confirmation_window
        updated["confirmation_window"] = val
 
    if "image_size" in data and detector:
        val = int(data["image_size"])
        if val in (480, 640, 800, 960, 1280):
            detector.image_size = val
            with state_lock:
                state["ai"]["image_size"] = val
            updated["image_size"] = val
 
    if "use_tta" in data and detector:
        val = bool(data["use_tta"])
        detector.use_tta = val
        with state_lock:
            state["ai"]["use_tta"] = val
        updated["use_tta"] = val
 
    if "model_path" in data and detector:
        allowed_models = {"yolo11l.pt", "yolo11m.pt", "yolov8s.pt"}
        m_name = os.path.basename(str(data["model_path"]))
        if m_name in allowed_models and m_name != detector.model_path:
            detector.switch_model(m_name)
            with state_lock:
                state["ai"]["model_name"] = m_name
            updated["model_path"] = m_name
 
    if "scan_window_seconds" in data:
        val = max(3, min(60, int(data["scan_window_seconds"])))
        runtime["settings"]["scan_window_seconds"] = val
        with state_lock:
            state["pipeline"]["scan_window"] = val
        updated["scan_window_seconds"] = val
 
    if "enable_preprocessing" in data and detector:
        val = bool(data["enable_preprocessing"])
        detector.enable_preprocessing = val
        with state_lock:
            state["image_quality"]["preprocessing_enabled"] = val
        updated["enable_preprocessing"] = val
 
    if "require_ultrasonic_confirm" in data:
        val = bool(data["require_ultrasonic_confirm"])
        runtime["settings"]["require_ultrasonic_confirm"] = val
        with state_lock:
            state["pipeline"]["require_ultrasonic_confirm"] = val
        updated["require_ultrasonic_confirm"] = val
 
    if "ultrasonic_confirm_max_cm" in data:
        val = max(10.0, min(400.0, float(data["ultrasonic_confirm_max_cm"])))
        runtime["settings"]["ultrasonic_confirm_max_cm"] = val
        with state_lock:
            state["pipeline"]["ultrasonic_confirm_max_cm"] = val
        updated["ultrasonic_confirm_max_cm"] = val
 
    if updated:
        if data.get("save_to_disk", True):
            save_settings_file()
        add_log("CFG", f"Updated runtime config: {updated}")
    return jsonify({"ok": True, "updated": updated})
 
 
@app.route("/api/sms/config", methods=["GET", "POST"])
def api_sms_config():
    if request.method == "GET":
        return jsonify(sms_notifier.get_public_status())
 
    data = request.get_json(silent=True) or {}
    sms_notifier.update_config(data)
    save_settings_file()
    status = sms_notifier.get_public_status()
    add_log("SMS", f"SMS config saved (provider={status['provider']}, enabled={status['enabled']}, configured={status['configured']})")
    return jsonify({"ok": True, "sms": status})
 
 
@app.route("/api/gps/station", methods=["GET", "POST"])
def api_gps_station():
    if request.method == "GET":
        with state_lock:
            return jsonify({"ok": True, "station_gps": dict(state["station_gps"])})
 
    data = request.get_json(silent=True) or {}
    if data.get("action") == "clear":
        apply_station_gps_config({
            "enabled": False,
            "latitude": 0.0,
            "longitude": 0.0,
            "saved_at": None,
        })
        save_settings_file()
        add_log("GPS", "Cleared saved station GPS fallback")
        with state_lock:
            return jsonify({"ok": True, "station_gps": dict(state["station_gps"])})
 
    with state_lock:
        current = dict(state["station_gps"])
 
    auto_save = bool(data.get("auto_save_last_fix", current.get("auto_save_last_fix", True)))
    enabled = bool(data.get("enabled", True))
    try:
        lat = float(data["latitude"]) if "latitude" in data and data["latitude"] != "" else current["latitude"]
        lon = float(data["longitude"]) if "longitude" in data and data["longitude"] != "" else current["longitude"]
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Latitude and longitude must be valid numbers."}), 400
 
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        return jsonify({"ok": False, "error": "Latitude must be -90..90 and longitude -180..180."}), 400
 
    if enabled and (abs(lat) <= 1e-6 and abs(lon) <= 1e-6):
        return jsonify({"ok": False, "error": "Enter non-zero station latitude and longitude."}), 400
 
    coords_changed = abs(lat - current["latitude"]) > 1e-6 or abs(lon - current["longitude"]) > 1e-6
    has_coords = abs(lat) > 1e-6 or abs(lon) > 1e-6
    saved_at = (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if (coords_changed or not current.get("saved_at"))
        else current["saved_at"]
    )
 
    apply_station_gps_config({
        "enabled": enabled,
        "auto_save_last_fix": auto_save,
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "saved_at": saved_at if has_coords else None,
    })
    save_settings_file()
    add_log("GPS", f"Station GPS fallback {'enabled' if enabled else 'paused'} ({lat:.6f}, {lon:.6f})")
    with state_lock:
        return jsonify({"ok": True, "station_gps": dict(state["station_gps"])})
 
 
@app.route("/api/control/test_sms", methods=["POST"])
def api_test_sms():
    with state_lock:
        s = dict(state["sensor"])
    msg = sms_notifier.format_alert_message(
        event_id=0,
        confidence=1.0,
        distance_cm=s.get("distance_cm", -1.0),
        zone=s.get("zone", "no_echo"),
        gps_valid=s.get("gps_valid", False),
        lat=s.get("latitude", 0.0),
        lon=s.get("longitude", 0.0),
        gps_source=s.get("gps_source", "none"),
    )
    msg = "TEST - NO REAL DETECTION\n" + msg
    res = sms_notifier.send_sms(msg, event_payload={"test": True}, force=True)
    if res.get("sent"):
        add_log("SMS", f"Test SMS sent to {res.get('to')} via {res.get('provider')}")
        return jsonify({"ok": True, "result": res})
    add_log("WARN", f"Test SMS failed: {res.get('error')}")
    return jsonify({"ok": False, "result": res}), 400
 
 
def _dispatch_sms_async(eid, confidence, sensor_obj, gps_source=None):
    msg = sms_notifier.format_alert_message(
        event_id=eid,
        confidence=confidence,
        distance_cm=sensor_obj.distance_cm,
        zone=sensor_obj.zone,
        gps_valid=sensor_obj.gps_valid,
        lat=sensor_obj.latitude,
        lon=sensor_obj.longitude,
        gps_source=gps_source or getattr(sensor_obj, "gps_source", "none"),
    )
    res = sms_notifier.send_sms(msg, event_payload={"event_id": eid, "confidence": confidence})
    if res.get("sent"):
        add_log("SMS", f"Alert SMS sent to {res.get('to')} via {res.get('provider')} (Event #{eid})")
    elif res.get("status") != "disabled":
        add_log("WARN", f"SMS not sent for Event #{eid}: {res.get('error')}")
    socketio.emit("sms_result", res)
 
 
def attempt_serial_connect(port, baud, log_failure=True):
    """Connect or reconnect Arduino serial safely."""
    global serial_reader
    with serial_lock:
        if serial_reader:
            serial_reader.stop()
            serial_reader = None
 
        reader = SerialReader(port=port, baud_rate=baud)
        reader.on_new_event = lambda eid: trigger_pir_investigation(eid, source="pir")
        ok = reader.start()
        if ok:
            serial_reader = reader
            with state_lock:
                state["arduino"]["connected"] = True
                state["arduino"]["port"] = port
                state["arduino"]["baud_rate"] = baud
                state["arduino"]["error"] = None
            add_log("USB", f"Arduino UNO R4 WiFi linked on {port} @ {baud}")
            return True, None
        else:
            err = reader.last_error or f"Failed to open {port}"
            with state_lock:
                state["arduino"]["connected"] = False
                state["arduino"]["port"] = port
                state["arduino"]["error"] = err
            if log_failure:
                add_log("ERR", f"Arduino connect failed on {port}: {err}")
            return False, err
 
 
def _background_serial_retry(port, baud):
    try:
        attempt_serial_connect(port, baud, log_failure=False)
    finally:
        with state_lock:
            runtime["serial_retry_in_progress"] = False
 
 
@app.route("/api/serial/connect", methods=["POST"])
def api_serial_connect():
    global serial_reader
    data = request.get_json(silent=True) or {}
    action = data.get("action", "connect")
    port = data.get("port") or runtime["settings"].get("serial_port", "COM3")
    baud = int(data.get("baud_rate") or runtime["settings"].get("baud_rate", 9600))
 
    if action == "disconnect":
        with state_lock:
            runtime["serial_auto_retry"] = False
        with serial_lock:
            if serial_reader:
                serial_reader.stop()
                serial_reader = None
        with state_lock:
            state["arduino"]["connected"] = False
            state["arduino"]["error"] = None
        add_log("USB", "Arduino serial disconnected by operator")
        return jsonify({"ok": True, "connected": False})
 
    with state_lock:
        runtime["serial_auto_retry"] = True
        state["arduino"]["port"] = port
        state["arduino"]["baud_rate"] = baud
    ok, err = attempt_serial_connect(port, baud, log_failure=True)
    if ok:
        return jsonify({"ok": True, "connected": True, "port": port})
    return jsonify({"ok": False, "connected": False, "error": err}), 400
 
 
@app.route("/api/camera/reconnect", methods=["POST"])
def api_camera_reconnect():
    data = request.get_json(silent=True) or {}
    if "camera_index" in data and camera:
        camera.camera_index = int(data["camera_index"])
    if camera and camera.reconnect():
        with state_lock:
            state["camera"]["connected"] = True
            state["camera"]["width"] = camera.width
            state["camera"]["height"] = camera.height
            state["camera"]["error"] = None
        add_log("CAM", f"Camera reconnected ({camera.width}x{camera.height} idx {camera.camera_index})")
        return jsonify({"ok": True, "connected": True})
    err = camera.last_error if camera else "Camera not initialized"
    add_log("ERR", f"Camera reconnect failed: {err}")
    return jsonify({"ok": False, "connected": False, "error": err}), 400
 
 
@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
 
 
def generate_frames():
    while True:
        with frame_lock:
            frame = latest_display_frame
 
        if frame is None:
            frame = build_placeholder_frame(
                "GAJAALERT CAMERA LINK",
                "Waiting for DroidCam stream..."
            )
 
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        time.sleep(0.033)
 
 
# ── Main Detection & Telemetry Loop ──
 
def detection_loop(settings, use_arduino):
    global camera, detector, serial_reader, event_mgr, latest_display_frame
 
    runtime["settings"] = dict(settings)
    sms_notifier.update_config(settings.get("sms", {}))
    apply_station_gps_config(settings.get("station_gps", {}))
    with state_lock:
        state["camera"]["index"] = settings.get("camera_index", 1)
        state["arduino"]["port"] = settings.get("serial_port", "COM3")
        state["arduino"]["baud_rate"] = settings.get("baud_rate", 9600)
        state["ai"]["model_name"] = settings.get("model_path", "yolo11m.pt")
        state["ai"]["image_size"] = settings.get("image_size", 640)
        state["ai"]["use_tta"] = settings.get("use_tta", False)
        state["ai"]["confidence_threshold"] = settings.get("confidence_threshold", 0.35)
        state["ai"]["confirmation_needed"] = settings.get("confirmation_frames", 3)
        state["ai"]["confirmation_window"] = settings.get("confirmation_window", 5)
        state["image_quality"]["preprocessing_enabled"] = settings.get("enable_preprocessing", True)
        state["pipeline"]["scan_window"] = settings.get("scan_window_seconds", 12)
        state["pipeline"]["ultrasonic_window"] = settings.get("ultrasonic_scan_seconds", 15)
        state["pipeline"]["require_ultrasonic_confirm"] = settings.get("require_ultrasonic_confirm", False)
        state["pipeline"]["ultrasonic_confirm_max_cm"] = float(settings.get("ultrasonic_confirm_max_cm", 200.0))
 
        hist = load_events_history(limit=500)
        state["stats"]["total_logged"] = len(hist)
        if hist:
            max_eid = max((int(e.get("event_id", 0)) for e in hist), default=0)
            runtime["current_event_id"] = max_eid
 
    # 1. Initialize Camera
    camera = CameraStream(
        camera_index=settings.get("camera_index", 1),
        use_dshow=settings.get("use_dshow", False)
    )
    try:
        camera.start()
        with state_lock:
            state["camera"]["connected"] = True
            state["camera"]["width"] = camera.width
            state["camera"]["height"] = camera.height
            state["camera"]["error"] = None
        add_log("CAM", f"DroidCam connected ({camera.width}x{camera.height} @ index {camera.camera_index})")
    except ConnectionError as e:
        with state_lock:
            state["camera"]["connected"] = False
            state["camera"]["error"] = str(e)
            state["status"] = "CAMERA ERROR"
            state["stage"] = "CAMERA_ERROR"
        add_log("ERR", str(e))
 
    # 2. Initialize AI Detector
    detector = ElephantDetector(
        model_path=settings.get("model_path", "yolo11m.pt"),
        device=settings.get("device", 0),
        confidence=settings.get("confidence_threshold", 0.35),
        image_size=settings.get("image_size", 640),
        confirmation_frames=settings.get("confirmation_frames", 3),
        confirmation_window=settings.get("confirmation_window", 5),
        enable_preprocessing=settings.get("enable_preprocessing", True),
        use_tta=settings.get("use_tta", False)
    )
    detector.load_model()
    with state_lock:
        state["ai"]["loaded"] = True
        state["ai"]["cuda_available"] = detector.cuda_available
        state["ai"]["device_name"] = detector.device_name
    add_log("AI", f"{detector.model_path} ready on {detector.device_name}")
 
    # 3. Initialize Event Manager
    event_mgr = EventManager(
        output_dir=os.path.join(PROJECT_ROOT, settings.get("output_dir", "output")),
        event_images_dir=os.path.join(PROJECT_ROOT, settings.get("event_images_dir", "output/event_images")),
        event_log_file=os.path.join(PROJECT_ROOT, settings.get("event_log_file", "output/events.jsonl")),
        cooldown_seconds=settings.get("alert_cooldown_seconds", 20)
    )
 
    # 4. Initialize Serial (if enabled)
    if use_arduino:
        with state_lock:
            runtime["serial_auto_retry"] = True
        ok, err = attempt_serial_connect(
            settings.get("serial_port", "COM3"),
            settings.get("baud_rate", 9600),
            log_failure=False
        )
        if not ok:
            add_log("WARN", f"Arduino serial standby ({err}) — auto-retrying every 5s")
    else:
        add_log("SYS", "Started with --no-arduino (click Connect on COM port or use PIR Simulator)")
 
    frame_count = 0
    fps_count = 0
    fps_start = time.time()
    last_emit = 0.0
    last_reconnect_attempt = 0.0
    last_serial_retry = time.time()
 
    while True:
        now = time.time()
 
        # Read camera frame (with auto-recovery check if lost)
        frame = camera.read_frame() if camera else None
        if frame is None:
            with state_lock:
                state["camera"]["connected"] = False
                state["camera"]["dropped_frames"] = camera.dropped_frames if camera else 0
                state["camera"]["error"] = "Camera frame unavailable"
                state["status"] = "CAMERA ERROR"
                state["stage"] = "CAMERA_ERROR"
            with frame_lock:
                latest_display_frame = build_placeholder_frame(
                    "CAMERA STREAM INTERRUPTED",
                    "Check DroidCam client on Android & Windows. Auto-reconnecting..."
                )
            if camera and (now - last_reconnect_attempt) > 5.0:
                last_reconnect_attempt = now
                if camera.reconnect():
                    with state_lock:
                        state["camera"]["connected"] = True
                        state["camera"]["width"] = camera.width
                        state["camera"]["height"] = camera.height
                        state["camera"]["error"] = None
                    add_log("CAM", "Camera stream recovered")
            if (now - last_emit) >= 0.25:
                last_emit = now
                socketio.emit("status_update", build_snapshot_payload())
            time.sleep(0.1)
            continue
 
        frame_count += 1
        fps_count += 1
 
        # Read latest Arduino telemetry (if connected) or background-retry if enabled
        with serial_lock:
            active_serial = serial_reader
        if active_serial and active_serial.is_connected:
            sensor_data = active_serial.get_latest()
            if not sensor_data.received_epoch or now - sensor_data.received_epoch > 2.0:
                sensor_data = None
        else:
            sensor_data = None
            with state_lock:
                should_retry_serial = runtime["serial_auto_retry"] and not runtime["serial_retry_in_progress"]
                retry_port = state["arduino"]["port"]
                retry_baud = state["arduino"]["baud_rate"]
            if should_retry_serial and (now - last_serial_retry) >= 5.0:
                last_serial_retry = now
                if any(p["device"] == retry_port for p in list_serial_ports()):
                    with state_lock:
                        runtime["serial_retry_in_progress"] = True
                    threading.Thread(
                        target=_background_serial_retry,
                        args=(retry_port, retry_baud),
                        daemon=True
                    ).start()
 
        # Apply any pending detector reset cleanly on this thread
        with state_lock:
            if runtime["pending_detector_reset"] and detector:
                runtime["pending_detector_reset"] = False
                do_reset = True
            else:
                do_reset = False
        if do_reset:
            detector.reset()
 
        # Determine effective sensor snapshot (hardware vs simulated test)
        with state_lock:
            mode = state["trigger_mode"]
            is_scanning = runtime["is_scanning"]
            scan_start = runtime["scan_start_time"]
            scan_window = runtime["settings"].get("scan_window_seconds", 12)
            ultra_until = runtime["ultrasonic_until"]
            buzzer_until = runtime["buzzer_until"]
            alert_banner_until = runtime["alert_banner_until"]
            sim_pir_active = now < runtime["sim_pir_until"]
            sim_dist = runtime["sim_distance_cm"]
 
        ultrasonic_active = now < ultra_until
        buzzer_active = now < buzzer_until
        cooldown_rem = event_mgr.cooldown_remaining()
        cooldown_active = cooldown_rem > 0
 
        gps_info = resolve_gps_state(sensor_data)
        eff_gps_valid = gps_info["gps_valid"]
        eff_gps_live = gps_info["gps_live_fix"]
        eff_gps_source = gps_info["gps_source"]
        eff_lat = gps_info["latitude"]
        eff_lon = gps_info["longitude"]
 
        if sensor_data:
            eff_pir = sensor_data.pir_active
            eff_dist = sensor_data.distance_cm
            eff_zone = sensor_data.zone
            eff_raw = sensor_data.raw_line
            ultrasonic_active = ultrasonic_active or sensor_data.scan_active or sensor_data.pir_active
            is_simulated = False
        else:
            eff_pir = sim_pir_active
            eff_dist = sim_dist if (ultrasonic_active and sim_dist is not None) else -1.0
            eff_zone = compute_zone(eff_dist)
            eff_raw = ""
            is_simulated = sim_pir_active or (ultrasonic_active and sim_dist is not None)
 
        # Build SensorData for event recording
        eff_sensor_obj = SensorData()
        eff_sensor_obj.pir_active = eff_pir
        eff_sensor_obj.event_id = runtime["current_event_id"]
        eff_sensor_obj.scan_active = ultrasonic_active
        eff_sensor_obj.distance_cm = eff_dist
        eff_sensor_obj.zone = eff_zone
        eff_sensor_obj.gps_valid = eff_gps_valid
        eff_sensor_obj.gps_live_fix = eff_gps_live
        eff_sensor_obj.gps_source = eff_gps_source
        eff_sensor_obj.gps_sats = gps_info["gps_sats"]
        eff_sensor_obj.gps_hdop = gps_info["gps_hdop"]
        eff_sensor_obj.gps_chars = gps_info["gps_chars"]
        eff_sensor_obj.gps_age_ms = gps_info["gps_age_ms"]
        eff_sensor_obj.latitude = eff_lat
        eff_sensor_obj.longitude = eff_lon
 
        # Decide whether AI inference runs on this frame
        should_detect = (mode == "continuous") or is_scanning
 
        detection = None
        if should_detect:
            detection = detector.detect(frame)
            display_frame = detection["annotated_frame"]
            quality = detection["quality"]
            enhancements = detection["enhancements"]
 
            # Track best frame seen during a PIR scan window
            if is_scanning:
                with state_lock:
                    best = runtime["best_frame_info"]
                    if best is None or detection["confidence"] >= best["confidence"]:
                        runtime["best_frame_info"] = {
                            "found": detection["found"],
                            "confirmed": detection["confirmed"],
                            "confidence": detection["confidence"],
                            "consecutive": detection["consecutive"],
                            "confirmation_rule": detection.get("confirmation_rule"),
                        }
                        runtime["best_annotated_frame"] = display_frame.copy()
 
            # Check confirmed elephant detection (+ optional ultrasonic proximity gate)
            req_ultra = bool(runtime["settings"].get("require_ultrasonic_confirm", False))
            ultra_max = float(runtime["settings"].get("ultrasonic_confirm_max_cm", 200.0))
            ultra_gate_ok = (not req_ultra) or (0 < eff_dist <= ultra_max)
 
            if detection["confirmed"] and ultra_gate_ok and event_mgr.can_alert():
                eid = runtime["current_event_id"] if is_scanning else (
                    max(runtime["current_event_id"], state["stats"]["total_logged"]) + 1
                )
                runtime["current_event_id"] = eid
                m2c_ms = int((now - scan_start) * 1000) if is_scanning else None
                trig_src = runtime["trigger_source"] if is_scanning else "continuous"
 
                ack_ok = False
                command_sent = False
                if trig_src != "simulated_pir" and active_serial and active_serial.is_connected:
                    t_cmd = time.time()
                    command_sent = active_serial.send_command("ALERT")
                    if command_sent:
                        time.sleep(0.15)
                        ack_ok = active_serial.last_ack_time >= t_cmd
 
                sms_status_info = sms_notifier.get_public_status()
                sms_expected = (trig_src != "simulated_pir" and sms_status_info["enabled"]
                                and sms_status_info["configured"])
                sms_state_str = "queued" if sms_expected else (
                    "not_configured" if sms_status_info["enabled"] else "disabled"
                )
                if sms_notifier.enabled and trig_src != "simulated_pir":
                    threading.Thread(
                        target=_dispatch_sms_async,
                        args=(eid, detection["confidence"], eff_sensor_obj, eff_gps_source),
                        daemon=True,
                    ).start()
 
                dur = runtime["settings"].get("buzzer_duration_seconds", 4)
                record = event_mgr.save_event(
                    eid,
                    detection,
                    eff_sensor_obj,
                    display_frame,
                    alert_sent=command_sent,
                    alert_acknowledged=ack_ok,
                    sms_sent=False,
                    sms_status=sms_state_str,
                    sms_to=sms_status_info["to_number"] if sms_expected else None,
                    trigger_source=trig_src,
                    motion_to_confirm_ms=m2c_ms,
                    confirmation_frames=detector.confirmation_frames,
                    gps_source=eff_gps_source,
                    gps_live_fix=eff_gps_live,
                )
                event_mgr.record_alert()
 
                alert_ts = datetime.now().strftime("%H:%M:%S")
                with state_lock:
                    runtime["is_scanning"] = False
                    runtime["buzzer_until"] = now + dur if command_sent else 0.0
                    runtime["alert_banner_until"] = now + max(6.0, float(dur))
                    runtime["pipeline_last_m2c"] = m2c_ms
                    state["pipeline"]["last_motion_to_confirm_ms"] = m2c_ms
                    state["stats"]["session_events"] += 1
                    state["stats"]["session_confirmed"] += 1
                    state["stats"]["total_logged"] += 1
                    state["stats"]["last_alert_time"] = alert_ts
 
                buzzer_active = command_sent
                add_log("ALERT", f"ELEPHANT CONFIRMED (Event #{eid}, conf {detection['confidence']:.2f}, "
                                 f"trigger={trig_src}, buzzer {dur}s)")
                socketio.emit("alert", normalize_event(record.to_dict()))
                is_scanning = False
 
            # Check if PIR scan window expired without confirmation
            elif is_scanning and (now - scan_start) > scan_window:
                with state_lock:
                    best = runtime["best_frame_info"] or {
                        "found": False, "confirmed": False, "confidence": 0.0, "consecutive": 0
                    }
                    best_img = runtime["best_annotated_frame"] if runtime["best_annotated_frame"] is not None else frame
                    eid = runtime["current_event_id"]
                    trig_src = runtime["trigger_source"]
                    runtime["is_scanning"] = False
 
                record = event_mgr.save_event(
                    eid,
                    best,
                    eff_sensor_obj,
                    best_img,
                    alert_sent=False,
                    alert_acknowledged=False,
                    trigger_source=trig_src,
                    confirmation_frames=detector.confirmation_frames,
                    gps_source=eff_gps_source,
                    gps_live_fix=eff_gps_live,
                )
                with state_lock:
                    state["stats"]["session_events"] += 1
                    state["stats"]["session_unconfirmed"] += 1
                    state["stats"]["total_logged"] += 1
 
                add_log("SCAN", f"Event #{eid} scan window ended ({record.ai_result}, max conf {record.ai_confidence:.2f})")
                detector.reset()
                is_scanning = False
        else:
            # Standby mode: camera streams cleanly, lightweight quality check every 5th frame
            display_frame = frame.copy()
            if frame_count % 5 == 0:
                quality = detector.inspect_quality(frame)
            else:
                quality = dict(detector.preprocessor.last_metrics)
            enhancements = []
 
        # Compute pipeline stage & human-readable status
        warmup_done = active_serial.warmup_done if active_serial else None
        if warmup_done is False:
            stage = "PIR_WARMUP"
            status_text = "PIR WARM-UP"
        elif now < alert_banner_until or buzzer_active:
            stage = "ALERT_ACTIVE"
            status_text = "ELEPHANT CONFIRMED"
        elif detection and detection["found"]:
            stage = "CONFIRMING"
            status_text = f"CONFIRMING ({detection['consecutive']}/{detector.confirmation_frames})"
        elif is_scanning:
            stage = "SCANNING"
            status_text = "PIR-TRIGGERED SCAN"
        elif cooldown_active:
            stage = "COOLDOWN"
            status_text = f"COOLDOWN ({int(cooldown_rem)}s)"
        elif mode == "continuous":
            stage = "SCANNING"
            status_text = "CONTINUOUS AI"
        else:
            stage = "IDLE"
            status_text = "ARMED • STANDBY"
 
        # Minimal crisp HUD overlay on video stream (non-cluttered)
        hud_color = (68, 68, 239) if stage == "ALERT_ACTIVE" else \
                    (11, 158, 245) if stage in ("CONFIRMING", "SCANNING") else \
                    (129, 185, 16)
        cv2.rectangle(display_frame, (12, 12), (350, 44), (12, 15, 22), -1)
        cv2.rectangle(display_frame, (12, 12), (350, 44), hud_color, 1)
        cv2.putText(display_frame, f"GAJAALERT  |  {status_text}", (22, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (241, 245, 249), 1, cv2.LINE_AA)
 
        with frame_lock:
            latest_display_frame = display_frame
 
        # FPS calculation
        if now - fps_start >= 1.0:
            fps_val = round(fps_count / (now - fps_start), 1)
            fps_count = 0
            fps_start = now
            with state_lock:
                state["camera"]["fps"] = fps_val
 
        # Update shared state snapshot
        scan_rem = max(0.0, round(scan_window - (now - scan_start), 1)) if is_scanning else 0.0
        ultra_rem = max(0.0, round(ultra_until - now, 1)) if ultrasonic_active else 0.0
        buzz_rem = max(0.0, round(buzzer_until - now, 1)) if buzzer_active else 0.0
 
        with state_lock:
            state["status"] = status_text
            state["stage"] = stage
            state["camera"]["connected"] = True
            state["camera"]["width"] = camera.width
            state["camera"]["height"] = camera.height
            state["camera"]["dropped_frames"] = camera.dropped_frames
 
            state["ai"]["inference_ms"] = detection["inference_ms"] if detection else 0.0
            state["ai"]["confidence"] = round(detection["confidence"], 3) if detection else 0.0
            state["ai"]["consecutive"] = detection["consecutive"] if detection else 0
            state["ai"]["confirmed"] = bool(detection["confirmed"]) if detection else False
            state["ai"]["other_detections"] = detection["other_detections"] if detection else []
 
            state["image_quality"]["brightness"] = quality.get("brightness", 0.0)
            state["image_quality"]["sharpness"] = quality.get("sharpness", 0.0)
            state["image_quality"]["is_dark"] = quality.get("is_dark", False)
            state["image_quality"]["is_blurry"] = quality.get("is_blurry", False)
            state["image_quality"]["enhancements"] = enhancements
 
            state["pipeline"]["is_scanning"] = is_scanning
            state["pipeline"]["scan_remaining"] = scan_rem
            state["pipeline"]["ultrasonic_active"] = ultrasonic_active
            state["pipeline"]["ultrasonic_remaining"] = ultra_rem
            state["pipeline"]["buzzer_active"] = buzzer_active
            state["pipeline"]["buzzer_remaining"] = buzz_rem
            state["pipeline"]["cooldown_active"] = cooldown_active
            state["pipeline"]["cooldown_remaining"] = cooldown_rem
 
            state["sensor"]["pir_active"] = eff_pir
            state["sensor"]["distance_cm"] = round(eff_dist, 1)
            state["sensor"]["zone"] = eff_zone
            state["sensor"]["gps_valid"] = eff_gps_valid
            state["sensor"]["gps_live_fix"] = eff_gps_live
            state["sensor"]["gps_source"] = eff_gps_source
            state["sensor"]["gps_sats"] = gps_info["gps_sats"]
            state["sensor"]["gps_hdop"] = gps_info["gps_hdop"]
            state["sensor"]["gps_chars"] = gps_info["gps_chars"]
            state["sensor"]["gps_age_ms"] = gps_info["gps_age_ms"]
            state["sensor"]["latitude"] = eff_lat
            state["sensor"]["longitude"] = eff_lon
            state["sensor"]["raw_line"] = eff_raw
            state["sensor"]["simulated"] = is_simulated
 
            state["leds"] = {
                "safe": (eff_zone == "safe") or (not ultrasonic_active and stage == "IDLE"),
                "near": eff_zone == "near",
                "warning": eff_zone == "warning",
                "critical": eff_zone == "critical" or stage == "ALERT_ACTIVE",
                "buzzer": buzzer_active,
            }
 
        # Emit telemetry via WebSocket every 200ms (5 Hz)
        if (now - last_emit) >= 0.20:
            last_emit = now
            socketio.emit("status_update", build_snapshot_payload())
 
        # Gentle pacing in standby so we don't spin CPU when AI is idle
        if not should_detect:
            time.sleep(0.015)
 
 
def supervised_detection_loop(settings, use_arduino):
    try:
        detection_loop(settings, use_arduino)
    except Exception as exc:
        with state_lock:
            state["status"] = "MONITORING FAULT"
            state["stage"] = "CAMERA_ERROR"
            state["camera"]["error"] = f"Monitoring stopped: {exc}"
        add_log("ERR", f"Monitoring worker stopped: {exc}")
        socketio.emit("status_update", build_snapshot_payload())


def main():
    parser = argparse.ArgumentParser(description="GajaAlert Command Center")
    parser.add_argument("--no-arduino", action="store_true",
                        help="Run without attempting initial Arduino serial connection")
    parser.add_argument("--continuous", "--demo", action="store_true", dest="continuous",
                        help="Start in continuous AI mode instead of PIR-triggered standby")
    parser.add_argument("--port", type=int, default=5000, help="Dashboard web server port")
    args = parser.parse_args()
 
    settings = load_settings()
    if args.continuous:
        state["trigger_mode"] = "continuous"
    else:
        state["trigger_mode"] = "pir_triggered"
 
    det_thread = threading.Thread(
        target=supervised_detection_loop,
        args=(settings, not args.no_arduino),
        daemon=True
    )
    det_thread.start()
 
    print(f"\n{'='*64}")
    print("  GAJAALERT COMMAND CENTER")
    print(f"  Trigger mode: {state['trigger_mode'].upper()}")
    print(f"  Open in browser: http://localhost:{args.port}")
    print(f"{'='*64}\n")
 
    socketio.run(app, host="127.0.0.1", port=args.port,
                 debug=False, allow_unsafe_werkzeug=True)
 
 
if __name__ == "__main__":
    main()
