"""
GajaAlert - Event Manager Module
Records events, saves evidence images, writes structured logs.
"""
 
import os
import json
import time
import cv2
from uuid import uuid4
from datetime import datetime
 
 
class EventRecord:
    """A single detection event with all associated data."""
 
    def __init__(self, event_id, confirmation_rule="3_consecutive_frames"):
        self.record_id = uuid4().hex
        self.delivery_status = None
        self.confirmed_track_ids = []
        self.scene_confirmed = None
        self.track_confirmed = None
        self.event_id = event_id
        self.timestamp = datetime.now().isoformat()
        self.ai_result = "not_confirmed"  # candidate / confirmed / not_confirmed
        self.ai_class = None
        self.ai_confidence = 0.0
        self.confirmation_rule = confirmation_rule
        self.image_path = None
        self.pir_active = False
        self.distance_cm = -1.0
        self.distance_zone = "no_echo"
        self.gps_valid = False
        self.gps_live_fix = False
        self.gps_source = "none"  # live_gps | saved_station | none
        self.station_latitude = 0.0
        self.station_longitude = 0.0
        self.alert_sent = False
        self.alert_acknowledged = False
        self.sms_sent = False
        self.sms_status = None
        self.sms_to = None
        self.trigger_source = "pir"
        self.motion_to_confirm_ms = None
 
    def to_dict(self):
        return {
            "record_id": self.record_id,
            "delivery_status": self.delivery_status,
            "confirmed_track_ids": self.confirmed_track_ids,
            "scene_confirmed": self.scene_confirmed,
            "track_confirmed": self.track_confirmed,
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "ai_result": self.ai_result,
            "ai_class": self.ai_class,
            "ai_confidence": self.ai_confidence,
            "confirmation_rule": self.confirmation_rule,
            "image_path": self.image_path,
            "pir_active": self.pir_active,
            "nearby_object_distance_cm": self.distance_cm,
            "distance_zone": self.distance_zone,
            "gps_valid": self.gps_valid,
            "gps_live_fix": self.gps_live_fix,
            "gps_source": self.gps_source,
            "station_latitude": self.station_latitude,
            "station_longitude": self.station_longitude,
            "alert_sent": self.alert_sent,
            "alert_acknowledged": self.alert_acknowledged,
            "sms_sent": self.sms_sent,
            "sms_status": self.sms_status,
            "sms_to": self.sms_to,
            "trigger_source": self.trigger_source,
            "motion_to_confirm_ms": self.motion_to_confirm_ms,
        }
 
 
class EventManager:
    """Manages event recording, image saving, and alert cooldowns."""
 
    def __init__(self, output_dir="output", event_images_dir="output/event_images",
                 event_log_file="output/events.jsonl", cooldown_seconds=20):
        self.output_dir = output_dir
        self.event_images_dir = event_images_dir
        self.event_log_file = event_log_file
        self.cooldown_seconds = cooldown_seconds
 
        self._last_alert_time = 0.0
        self._event_count = 0
 
        # Create directories
        os.makedirs(self.event_images_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.event_log_file) or ".", exist_ok=True)
 
    def can_alert(self):
        """Check if enough time has passed since the last alert (cooldown)."""
        return (time.time() - self._last_alert_time) >= self.cooldown_seconds
 
    def cooldown_remaining(self):
        """Remaining cooldown seconds (0 if ready)."""
        rem = self.cooldown_seconds - (time.time() - self._last_alert_time)
        return max(0.0, round(rem, 1))
 
    def save_event(self, event_id, detection_info, sensor_data, annotated_frame,
                   alert_sent=False, alert_acknowledged=False,
                   sms_sent=False, sms_status=None, sms_to=None,
                   trigger_source="pir", motion_to_confirm_ms=None,
                   confirmation_frames=3, gps_source=None, gps_live_fix=None, delivery_status=None):
        """Save a complete event record with image evidence."""
        rule = detection_info.get("confirmation_rule") or f"{confirmation_frames}_consecutive_frames"
        record = EventRecord(event_id, confirmation_rule=rule)
        self._event_count += 1
 
        if detection_info.get('confirmed'):
            record.ai_result = "confirmed"
        elif detection_info.get('found'):
            record.ai_result = "candidate"
        else:
            record.ai_result = "not_confirmed"
 
        if detection_info.get("inconclusive"):
            record.ai_result = "inconclusive"
        record.delivery_status = delivery_status
        record.confirmed_track_ids = detection_info.get("confirmed_track_ids") or []
        record.scene_confirmed = detection_info.get("scene_confirmed")
        record.track_confirmed = detection_info.get("track_confirmed")
        record.ai_class = "elephant" if detection_info.get('found') else None
        record.ai_confidence = float(detection_info.get('confidence', 0.0))
        record.alert_sent = bool(alert_sent)
        record.alert_acknowledged = bool(alert_acknowledged)
        record.sms_sent = bool(sms_sent)
        record.sms_status = sms_status
        record.sms_to = sms_to
        record.trigger_source = trigger_source
        record.motion_to_confirm_ms = motion_to_confirm_ms
 
        if sensor_data:
            record.pir_active = bool(sensor_data.pir_active)
            record.distance_cm = float(sensor_data.distance_cm)
            record.distance_zone = str(sensor_data.zone)
            record.gps_valid = bool(sensor_data.gps_valid)
            inferred_live = bool(getattr(sensor_data, "gps_live_fix", gps_live_fix if gps_live_fix is not None else sensor_data.gps_valid))
            record.gps_live_fix = bool(gps_live_fix) if gps_live_fix is not None else inferred_live
            record.gps_source = str(
                gps_source
                or getattr(sensor_data, "gps_source", None)
                or ("live_gps" if record.gps_live_fix else ("saved_station" if record.gps_valid else "none"))
            )
            record.station_latitude = float(sensor_data.latitude)
            record.station_longitude = float(sensor_data.longitude)
 
        # Save evidence image
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_filename = f"event_{event_id}_{timestamp_str}_{record.record_id[:8]}.jpg"
        image_path = os.path.join(self.event_images_dir, image_filename)
 
        if annotated_frame is not None:
            if not cv2.imwrite(image_path, annotated_frame):
                raise IOError(f"Failed to save evidence: {image_path}")
            record.image_path = image_path
            print(f"[EVENT] Image saved: {image_path}")
 
        with open(self.event_log_file, "a") as f:
            f.write(json.dumps(record.to_dict()) + "\n")
 
        print(f"[EVENT] Record #{event_id} saved: {record.ai_result} "
              f"(conf: {record.ai_confidence:.2f})")
 
        return record
 
    def save_delivery(self, record):
        fields = {key: getattr(record, key) for key in (
            "alert_sent", "alert_acknowledged", "delivery_status", "sms_status")}
        with open(self.event_log_file, "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"kind": "delivery", "record_id": record.record_id,
                                     "fields": fields}) + "\n")

    def record_alert(self):
        """Mark that an alert was sent and update cooldown timer."""
        self._last_alert_time = time.time()
        print(f"[EVENT] Alert recorded. Cooldown: {self.cooldown_seconds}s")
 
    def get_stats(self):
        """Get summary statistics."""
        return {
            "total_events": self._event_count,
            "cooldown_active": not self.can_alert(),
            "cooldown_remaining": self.cooldown_remaining(),
            "seconds_since_alert": time.time() - self._last_alert_time
        }
 
 
if __name__ == "__main__":
    mgr = EventManager()
    print("EventManager initialized.")
    print(f"Output dir: {mgr.output_dir}")
    print(f"Images dir: {mgr.event_images_dir}")
    print(f"Log file:   {mgr.event_log_file}")
    print(f"Can alert:  {mgr.can_alert()}")
