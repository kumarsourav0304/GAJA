"""
GajaAlert - Elephant Detector Module
YOLOv8 / YOLO11 object detection with dual-pass low-light fallback,
optional TTA, clean bounding-box rendering, and sliding-window confirmation.
"""
 
import os
import hashlib
import threading
import time
 
import cv2
import numpy as np
from ultralytics import YOLO
 
from elephant_tracking import ElephantTracks
from frame_preprocessor import FramePreprocessor
 
 
class ElephantDetector:
    """Runs YOLO inference and confirms elephant presence across recent frames."""
 
    # COCO class ID for 'elephant' is 20
    ELEPHANT_CLASS_ID = 20
    ELEPHANT_CLASS_NAME = "elephant"
 
    def __init__(self, model_path="yolo11l.pt", device=0, confidence=0.30,
                 image_size=960, confirmation_frames=3, confirmation_window=5,
                 enable_preprocessing=True, use_tta=True, confirmation_mode="scene"):
        self.model_path = model_path
        self.device = device
        self.confidence = confidence
        self.image_size = image_size
        self.confirmation_frames = confirmation_frames
        self.confirmation_window = max(confirmation_frames, confirmation_window)
        self.enable_preprocessing = enable_preprocessing
        self.use_tta = use_tta
 
        # Preprocessor for night/blurry fallback
        self.preprocessor = FramePreprocessor()
        self.enhancements_applied = []
        self._last_capture_digest = None
 
        # Sliding-window confirmation state
        if confirmation_mode not in {"scene", "track"}:
            raise ValueError("confirmation_mode must be scene or track")
        self.confirmation_mode = confirmation_mode
        self.tracks = ElephantTracks(self.confirmation_window)
        self.consecutive_detections = 0
        self.is_confirmed = False
        self.last_detection = None
        self.model = None
        self._model_lock = threading.RLock()
 
        # Hardware / performance telemetry
        self.cuda_available = False
        self.device_name = "CPU"
        self.last_inference_ms = 0.0
 
    def _resolve_model_path(self, model_path):
        """Find local weights in project root models/ or python/ before downloading."""
        if os.path.exists(model_path):
            return model_path
        py_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(py_dir)
        for candidate in (
            os.path.join(project_root, "models", os.path.basename(model_path)),
            os.path.join(py_dir, os.path.basename(model_path)),
        ):
            if os.path.exists(candidate):
                return candidate
        return model_path
 
    def load_model(self):
        """Load the YOLO model. First run may download weights."""
        import torch
        self.cuda_available = torch.cuda.is_available()
        if self.cuda_available:
            self.device_name = torch.cuda.get_device_name(0)
        else:
            self.device_name = "CPU"
            self.device = "cpu"
 
        resolved = self._resolve_model_path(self.model_path)
        print(f"[DETECTOR] Loading {resolved}...")
        print(f"[DETECTOR] CUDA available: {self.cuda_available} ({self.device_name})")
 
        loaded = YOLO(resolved)
        names = loaded.names.values() if isinstance(loaded.names, dict) else loaded.names
        if self.ELEPHANT_CLASS_NAME not in {str(name).strip().lower() for name in names}:
            raise ValueError("Model does not define an elephant class")
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        loaded.predict(dummy, device=self.device, imgsz=self.image_size,
                       conf=self.confidence, augment=self.use_tta, verbose=False)
 
        with self._model_lock:
            self.model = loaded
 
        print(f"[DETECTOR] Model loaded ({self.model_path}). Device: {self.device}, "
              f"imgsz: {self.image_size}, TTA: {self.use_tta}, "
              f"Conf: {self.confidence}, Confirm: {self.confirmation_frames}/{self.confirmation_window} frames")
 
    def switch_model(self, new_model_path):
        """Hot-swap the YOLO model cleanly."""
        with self._model_lock:
            previous_path = self.model_path
            self.model_path = new_model_path
            try:
                self.load_model()
            except Exception:
                self.model_path = previous_path
                raise
            self.reset()

    def update_confirmation_rules(self, confirmation_frames=None, confirmation_window=None):
        """Update sliding-window confirmation thresholds cleanly."""
        if confirmation_frames is not None:
            self.confirmation_frames = max(1, int(confirmation_frames))
        if confirmation_window is not None:
            self.confirmation_window = max(self.confirmation_frames, int(confirmation_window))
        else:
            self.confirmation_window = max(self.confirmation_frames, self.confirmation_window)

 
    def inspect_quality(self, frame):
        """Measure optical frame quality without running YOLO inference."""
        return self.preprocessor.analyze_quality(frame)
 
    def _extract_detections(self, result):
        """Parse elephant boxes and top non-elephant classes from a YOLO result."""
        elephant_boxes = []
        best_conf = 0.0
        other_detections = []
 
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = result.names[cls_id]
 
            if str(cls_name).strip().lower() == self.ELEPHANT_CLASS_NAME:
                coords = box.xyxy[0].tolist()
                elephant_boxes.append((coords, conf))
                if conf > best_conf:
                    best_conf = conf
            else:
                other_detections.append({"name": cls_name, "conf": round(conf, 2)})
 
        other_detections.sort(key=lambda x: x["conf"], reverse=True)
        return elephant_boxes, best_conf, other_detections[:5]
 
    def _draw_annotations(self, frame, elephant_boxes, confirmed, labels, confirmed_ids):
        """Draw crisp vector-style bounding boxes only for elephant detections."""
        annotated = frame.copy()
        if not elephant_boxes:
            return annotated
 
        for index, (coords, conf) in enumerate(elephant_boxes):
            if conf < self.confidence and index not in labels:
                continue
            box_confirmed = confirmed and conf >= self.confidence
            if self.confirmation_mode == "track":
                box_confirmed = box_confirmed and labels.get(index) in confirmed_ids
            box_color = (68, 68, 239) if box_confirmed else (16, 185, 129)
            x1, y1, x2, y2 = [int(v) for v in coords]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)
 
            identity = f" #{labels[index]}" if index in labels else ""
            label = f"ELEPHANT{identity} {conf * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly1 = max(0, y1 - th - 10)
            cv2.rectangle(annotated, (x1, ly1), (x1 + tw + 12, ly1 + th + 10), box_color, -1)
            cv2.putText(annotated, label, (x1 + 6, ly1 + th + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        return annotated
 
    def detect(self, frame, frame_id=None):
        """Run detection on a frame (raw first, enhanced fallback if dark/blurry & missed)."""
        with self._model_lock:
            return self._detect_frame(frame, frame_id)

    def _detect_frame(self, frame, frame_id):
        model = self.model
        if model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
 
        metrics = self.preprocessor.analyze_quality(frame)
        self.enhancements_applied = []
 
        # Pass 1: crisp raw frame
        t0 = time.perf_counter()
        results = model.predict(
            frame,
            device=self.device,
            imgsz=self.image_size,
            conf=min(0.1, self.confidence),
            augment=self.use_tta,
            verbose=False
        )
        elephant_boxes, best_conf, other_detections = self._extract_detections(results[0])
 
        # Evaluate each missed dark or blurry frame before casting its vote.
        if best_conf < self.confidence and self.enable_preprocessing and (metrics["is_dark"] or metrics["is_blurry"]):
            enhanced_frame, applied = self.preprocessor.process(frame)
            if applied:
                res2 = model.predict(
                    enhanced_frame,
                    device=self.device,
                    imgsz=self.image_size,
                    conf=min(0.1, self.confidence),
                    augment=self.use_tta,
                    verbose=False
                )
                enh_boxes, enh_conf, enh_others = self._extract_detections(res2[0])
                self.enhancements_applied = applied
                if enh_conf > best_conf:
                    elephant_boxes = enh_boxes
                    best_conf = enh_conf
                if enh_others and not other_detections:
                    other_detections = enh_others
 
        # A stalled capture backend can hand us identical pixels under new read numbers.
        digest = hashlib.blake2b(memoryview(np.ascontiguousarray(frame)), digest_size=16).digest()
        repeated = digest == self._last_capture_digest
        self._last_capture_digest = digest
        if repeated:
            labels, confirmed_ids, track_hits, scene_hits = {}, [], 0, 0
        else:
            labels, confirmed_ids, track_hits, scene_hits = self.tracks.update(
                elephant_boxes, frame.shape, frame_id, self.confidence,
                self.confirmation_frames, self.confirmation_window)
        scene_confirmed = scene_hits >= self.confirmation_frames
        use_tracks = self.confirmation_mode == "track"
        hits = track_hits if use_tracks else scene_hits
        self.consecutive_detections = hits
        self.is_confirmed = bool(confirmed_ids) if use_tracks else scene_confirmed
        elephant_found = best_conf >= self.confidence
        annotated = self._draw_annotations(frame, elephant_boxes, self.is_confirmed, labels, confirmed_ids)
        if use_tracks and confirmed_ids:
            best_conf = max(score for i, (_, score) in enumerate(elephant_boxes)
                            if labels.get(i) in confirmed_ids)

        self.last_inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        detection_info = {
            'found': elephant_found,
            'confirmed': self.is_confirmed and elephant_found,
            'confidence': best_conf,
            'boxes': [coords for coords, _ in elephant_boxes],
            'other_detections': other_detections,
            'annotated_frame': annotated,
            'consecutive': hits,
            'window_hits': hits,
            'window_size': self.confirmation_window,
            'confirmation_rule': f"{self.confirmation_mode}_{self.confirmation_frames}_of_{self.confirmation_window}",
            'scene_confirmed': scene_confirmed,
            'track_confirmed': bool(confirmed_ids),
            'confirmed_track_ids': confirmed_ids,
            'track_ids': [labels.get(i) for i in range(len(elephant_boxes))],
            'inference_ms': self.last_inference_ms,
            'quality': dict(metrics),
            'enhancements': list(self.enhancements_applied),
        }
 
        if elephant_found:
            self.last_detection = detection_info
 
        return detection_info
 
    def reset(self):
        """Reset confirmation state for a new event."""
        self.tracks.reset()
        self.consecutive_detections = 0
        self._last_capture_digest = None
        self.is_confirmed = False
        self.last_detection = None
 
 
if __name__ == "__main__":
    detector = ElephantDetector(
        model_path="yolo11l.pt",
        device=0,
        confidence=0.30,
        image_size=960,
        confirmation_frames=3,
        confirmation_window=5,
        use_tta=True
    )
    detector.load_model()
 
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Cannot open camera")
        exit()
 
    print("Running live elephant detection. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
 
        result = detector.detect(frame)
 
        status = "CONFIRMED!" if result['confirmed'] else \
                 f"Detecting... ({result['consecutive']}/{detector.confirmation_frames})" if result['found'] else \
                 "Monitoring"
        color = (0, 0, 255) if result['confirmed'] else \
                (0, 255, 255) if result['found'] else (0, 255, 0)
 
        display = result['annotated_frame']
        cv2.putText(display, f"GajaAlert: {status}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(display, f"Conf: {result['confidence']:.2f}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
 
        cv2.imshow("GajaAlert - Elephant Detector", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
 
    cap.release()
    cv2.destroyAllWindows()
