"""
GajaAlert - Main Integration Script
Connects camera, Arduino serial, YOLOv8 detector, and event manager
into the complete PIR-triggered elephant detection pipeline.
 
Usage:
    python main.py                    # Full system with Arduino
    python main.py --no-arduino       # Camera + AI only (no Arduino needed)
    python main.py --demo             # Demo mode: continuous detection
"""
 
import sys
import os
import json
import time
import cv2
import argparse
from queue import SimpleQueue
 
# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
 
from camera_stream import CameraStream
from serial_reader import SerialReader
from elephant_detector import ElephantDetector
from event_manager import EventManager
 
 
def load_settings(config_path=None):
    """Load settings from config/settings.json."""
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "config", "settings.json"
        )
 
    if os.path.exists(config_path):
        with open(config_path) as f:
            settings = json.load(f)
        print(f"[MAIN] Settings loaded from {config_path}")
        return settings
    else:
        print(f"[MAIN] No config found at {config_path}, using defaults")
        return {}
 
 
def main():
    parser = argparse.ArgumentParser(description="GajaAlert - Elephant Detection System")
    parser.add_argument("--no-arduino", action="store_true",
                       help="Run without Arduino (camera + AI only)")
    parser.add_argument("--demo", action="store_true",
                       help="Demo mode: continuous detection without PIR trigger")
    parser.add_argument("--config", type=str, default=None,
                       help="Path to settings.json")
    args = parser.parse_args()
 
    # ── Load settings ──
    settings = load_settings(args.config)
    camera_index = settings.get("camera_index", 1)
    use_dshow = settings.get("use_dshow", False)
    serial_port = settings.get("serial_port", "COM3")
    baud_rate = settings.get("baud_rate", 9600)
    model_path = settings.get("model_path", "yolov8s.pt")
    confidence = settings.get("confidence_threshold", 0.45)
    image_size = settings.get("image_size", 640)
    device = settings.get("device", 0)
    confirmation_frames = settings.get("confirmation_frames", 3)
    scan_window = settings.get("scan_window_seconds", 12)
    cooldown = settings.get("alert_cooldown_seconds", 20)
 
    # Resolve output paths relative to project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(project_root, settings.get("output_dir", "output"))
    images_dir = os.path.join(project_root, settings.get("event_images_dir", "output/event_images"))
    log_file = os.path.join(project_root, settings.get("event_log_file", "output/events.jsonl"))
 
    print("=" * 60)
    print("  GAJAALERT - AI-Powered Elephant Early Warning System")
    print("=" * 60)
    mode = "DEMO (continuous)" if args.demo else \
           "CAMERA+AI ONLY" if args.no_arduino else "FULL SYSTEM"
    print(f"  Mode: {mode}")
    print(f"  Camera index: {camera_index}")
    if not args.no_arduino:
        print(f"  Serial port: {serial_port}")
    print(f"  Model: {model_path} | Confidence: {confidence}")
    print(f"  Confirmation: {confirmation_frames} frames")
    print("=" * 60)
 
    # ── Initialize components ──
 
    # 1. Camera
    camera = CameraStream(camera_index=camera_index, use_dshow=use_dshow)
    try:
        camera.start()
    except ConnectionError as e:
        print(f"\n[FATAL] {e}")
        return
 
    # 2. AI Detector
    detector = ElephantDetector(
        model_path=model_path,
        device=device,
        confidence=confidence,
        image_size=image_size,
        confirmation_frames=confirmation_frames,
        confirmation_window=settings.get("confirmation_window", 5),
        confirmation_mode=settings.get("confirmation_mode", "scene"),
        use_tta=settings.get("use_tta", False),
        enable_preprocessing=settings.get("enable_preprocessing", True),
    )
    detector.load_model()
 
    # 3. Event Manager
    event_mgr = EventManager(
        output_dir=output_dir,
        event_images_dir=images_dir,
        event_log_file=log_file,
        cooldown_seconds=cooldown
    )
 
    # 4. Arduino Serial (optional)
    serial_reader = None
    motion = SimpleQueue()
    if not args.no_arduino:
        serial_reader = SerialReader(port=serial_port, baud_rate=baud_rate)
        serial_reader.on_new_event = motion.put
        if not serial_reader.start():
            print("\n[WARNING] Arduino not connected. Continuing without serial.")
            print("          Use --no-arduino to suppress this warning.\n")
            serial_reader = None
 
    # ── State variables ──
    current_event_id = -1
    scan_start_time = 0
    is_scanning = False
    frame_count = 0
    fps_start = time.time()
 
    continuous = args.demo or args.no_arduino
    recorded = False
    camera_gap = False
    last_seen = None
    source = "pir"

    print("\n[MAIN] System ready. Press 'q' to quit.\n")
 
    try:
        while True:
            frame = camera.read_frame()
            now = time.time()
            sensor_data = serial_reader.get_latest() if serial_reader and serial_reader.is_connected else None
            if sensor_data and now - sensor_data.received_epoch > 2:
                sensor_data = None
            while not motion.empty():
                event_id = motion.get()
                if continuous:
                    continue
                if not is_scanning:
                    current_event_id = max(event_id, current_event_id + 1)
                    is_scanning, recorded, camera_gap = True, False, False
                    source = "pir"
                    detector.reset()
                scan_start_time = now
            if is_scanning and sensor_data and sensor_data.pir_active:
                scan_start_time = max(scan_start_time, sensor_data.received_epoch)
            if frame is None:
                camera_gap = True
                detector.reset()
            if is_scanning and now - scan_start_time >= scan_window:
                if not recorded:
                    event_mgr.save_event(current_event_id, {"inconclusive": camera_gap},
                                         sensor_data, None, trigger_source=source)
                is_scanning = False
            if frame is None:
                time.sleep(0.05)
                continue

            frame_count += 1
            should_detect = continuous or is_scanning
            if should_detect:
                detection = detector.detect(frame, frame_id=frame_count)
                display_frame = detection["annotated_frame"]
                if continuous:
                    if last_seen is not None and now - last_seen >= scan_window:
                        recorded = False
                    if detection["found"]:
                        last_seen = now
                if detection["confirmed"] and not recorded:
                    if continuous:
                        current_event_id += 1
                    allowed = event_mgr.can_alert()
                    reason = "pending" if allowed else "cooldown"
                    if source == "manual":
                        reason = "simulation"
                    record = event_mgr.save_event(current_event_id, detection, sensor_data, display_frame,
                                                  trigger_source="continuous" if continuous else source,
                                                  delivery_status=reason)
                    recorded = True
                    if reason == "pending":
                        record.alert_sent = bool(serial_reader and serial_reader.send_command("ALERT"))
                        record.delivery_status = "attempted" if serial_reader else "unavailable"
                        event_mgr.save_delivery(record)
                        if record.alert_sent:
                            event_mgr.record_alert()
            else:
                display_frame = frame.copy()

            # ── Build status display ──
            # FPS counter
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start + 0.001)
                fps_start = time.time()
            else:
                fps = 0
 
            # Status text
            if is_scanning:
                elapsed = time.time() - scan_start_time
                remaining = max(0, scan_window - elapsed)
                status = f"SCANNING ({remaining:.0f}s left)"
                color = (0, 255, 255)
            elif should_detect and detector.is_confirmed:
                status = "ELEPHANT CONFIRMED!"
                color = (0, 0, 255)
            elif should_detect:
                status = "Monitoring..."
                color = (0, 255, 0)
            else:
                status = "Waiting for PIR trigger"
                color = (200, 200, 200)
 
            cv2.putText(display_frame, f"GajaAlert: {status}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
 
            if sensor_data:
                sensor_text = f"PIR:{'ON' if sensor_data.pir_active else 'off'} " \
                             f"Dist:{sensor_data.distance_cm}cm [{sensor_data.zone}]"
                cv2.putText(display_frame, sensor_text, (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                if sensor_data.gps_valid:
                    gps_text = f"Station: {sensor_data.latitude:.6f}, {sensor_data.longitude:.6f}"
                    cv2.putText(display_frame, gps_text, (10, 80),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
 
            if should_detect and 'detection' in dir() and detection:
                det_text = f"Consecutive: {detection['consecutive']}/{confirmation_frames} " \
                          f"Conf: {detection['confidence']:.2f}"
                cv2.putText(display_frame, det_text, (10, display_frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
 
            cv2.imshow("GajaAlert", display_frame)
 
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d') and not continuous and not is_scanning:
                source = "manual"
                recorded, camera_gap = False, False
                # Manual demo trigger
                current_event_id += 1
                scan_start_time = time.time()
                is_scanning = True
                detector.reset()
                print(f"\n[MAIN] Manual trigger: event #{current_event_id}")
 
    except KeyboardInterrupt:
        print("\n[MAIN] Shutting down...")
 
    # ── Cleanup ──
    camera.stop()
    if serial_reader:
        serial_reader.stop()
    cv2.destroyAllWindows()
 
    stats = event_mgr.get_stats()
    print(f"\n[MAIN] Session complete. Events recorded: {stats['total_events']}")
    print(f"[MAIN] Evidence saved to: {output_dir}")
 
 
if __name__ == "__main__":
    main()
