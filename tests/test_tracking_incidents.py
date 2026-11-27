"""Run with .venv/bin/python -m unittest discover -s tests."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import dashboard as app
from elephant_detector import ElephantDetector
from elephant_tracking import ElephantTracks
from serial_reader import SensorData


class TrackingTests(unittest.TestCase):
    def test_different_animals_cannot_pool_votes(self):
        t = ElephantTracks(5)
        for i in range(3):
            _, ids, _, scene = t.update([([i*110, 0, i*110+40, 40], .9)], (320, 400), i, .35, 3, 5)
        self.assertEqual(scene, 3)
        self.assertFalse(ids)

    def test_duplicate_capture_occlusion_and_empty_current_frame(self):
        t = ElephantTracks(5)
        box = [([10, 10, 100, 100], .9)]
        for i in [0, 0, 0, 1]:
            _, ids, _, _ = t.update(box, (120, 160), i, .35, 3, 5)
            self.assertFalse(ids)
        t.update([], (120, 160), 2, .35, 3, 5)
        _, ids, hits, _ = t.update(box, (120, 160), 3, .35, 3, 5)
        self.assertEqual((len(ids), hits), (1, 3))
        self.assertFalse(t.update([], (120, 160), 4, .35, 3, 5)[1])

    def test_enhanced_pass_and_duplicate_pixels(self):
        detector = ElephantDetector(confirmation_mode="track")
        model = Mock()
        detector.model = model
        raw, enhanced = object(), object()
        model.predict.side_effect = [[raw], [enhanced]] * 5
        box = ([10, 10, 70, 70], .9)
        detector._extract_detections = lambda result: ([box], .9, []) if result is enhanced else ([], 0., [])
        detector.preprocessor.process = lambda image: (image, ["gamma"])
        confirmations = []
        for index, brightness in enumerate([10, 10, 10, 11, 12]):
            image = np.full((100, 100, 3), brightness, dtype=np.uint8)
            confirmations.append(detector.detect(image, index)["confirmed"])
        self.assertEqual(confirmations, [False, False, False, False, True])
        self.assertEqual(model.predict.call_count, 10)


class EndReplay(Exception):
    pass


class IncidentTests(unittest.TestCase):
    def test_sustained_motion_cooldown_and_camera_loss(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "events.jsonl"
            settings = dict(app.load_settings(), output_dir=folder, event_images_dir=folder,
                            event_log_file=str(log))
            ticks = iter([0, 4, 8, 12, 14, 15, 27, 29, 30, 42, 45, 49, 54, 58])
            elapsed = 0
            reader = Mock(is_connected=True, warmup_done=True, last_ack_time=0)
            camera = Mock(width=320, height=240, dropped_frames=0)
            camera.reconnect.return_value = False
            detector = Mock(confirmation_frames=3, confirmation_mode="scene")
            detector.preprocessor.last_metrics = {}
            detector.inspect_quality.return_value = {}
            frame = np.zeros((240, 320, 3), np.uint8)
            def sensor():
                nonlocal elapsed
                try:
                    elapsed = next(ticks)
                except StopIteration:
                    raise EndReplay
                data = SensorData()
                data.received_epoch = 1000 + elapsed
                data.pir_active = elapsed <= 15 or elapsed in (29, 30, 45)
                data.event_id = 1 if elapsed < 29 else (2 if elapsed < 45 else 3)
                return data
            def detect(frame, frame_id):
                found = elapsed in (14, 15, 30)
                return dict(confirmed=found, found=found, confidence=.9 if found else 0,
                            annotated_frame=frame.copy(), quality={}, enhancements=[], consecutive=3,
                            inference_ms=0, other_detections=[], confirmed_track_ids=[])
            def send(command):
                self.assertEqual(command, "ALERT")
                self.assertEqual(json.loads(log.read_text().splitlines()[-1])["ai_result"], "confirmed")
                return True
            reader.get_latest.side_effect = sensor
            reader.send_command.side_effect = send
            camera.read_frame.side_effect = lambda: frame.copy() if elapsed < 45 else None
            detector.detect.side_effect = detect
            with (patch.object(app, "state", copy.deepcopy(app.state)),
                  patch.object(app, "runtime", copy.deepcopy(app.runtime)),
                  patch.object(app, "CameraStream", return_value=camera),
                  patch.object(app, "ElephantDetector", return_value=detector),
                  patch.object(app, "serial_reader", reader),
                  patch.object(app, "build_snapshot_payload", return_value={}),
                  patch.object(app.socketio, "emit"),
                  patch.object(app.time, "time", side_effect=lambda: 1000 + elapsed),
                  patch.object(app.time, "sleep")):
                with self.assertRaises(EndReplay):
                    app.detection_loop(settings, False)
                events = app.load_events_history()
            self.assertEqual([e["ai_result"] for e in events], ["confirmed", "confirmed", "inconclusive"])
            self.assertEqual(events[0]["motion_to_confirm_ms"], 14000)
            self.assertEqual(events[1]["delivery_status"], "cooldown")
            self.assertTrue(Path(events[1]["image_path"]).is_file())
            reader.send_command.assert_called_once()


if __name__ == "__main__":
    unittest.main()
