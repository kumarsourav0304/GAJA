"""
GajaAlert - Camera Stream Module
Handles DroidCam / webcam video capture via OpenCV.
"""
 
import cv2
import time
 
 
class CameraStream:
    """Manages the phone camera (DroidCam) video stream."""
 
    def __init__(self, camera_index=1, use_dshow=False):
        self.camera_index = camera_index
        self.use_dshow = use_dshow
        self.cap = None
        self.is_running = False
        self.width = 0
        self.height = 0
        self.dropped_frames = 0
        self.last_frame_time = None
        self.last_error = None
 
    def start(self):
        """Open the camera stream."""
        self.stop()
        if self.use_dshow:
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.camera_index)
 
        if not self.cap.isOpened():
            self.last_error = (
                f"Cannot open camera at index {self.camera_index}. "
                "Make sure DroidCam is connected and no other app is using the camera."
            )
            raise ConnectionError(self.last_error)
 
        # Read a test frame
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.last_error = "Camera opened but cannot read frames."
            raise ConnectionError(self.last_error)
 
        h, w = frame.shape[:2]
        self.width = w
        self.height = h
        self.is_running = True
        self.last_frame_time = time.time()
        self.last_error = None
        print(f"[CAMERA] Connected: {w}x{h} at index {self.camera_index}")
        return True
 
    def read_frame(self):
        """Read a single frame from the camera.
 
        Returns:
            frame (numpy array) or None if read failed.
        """
        if self.cap is None or not self.cap.isOpened():
            self.is_running = False
            self.dropped_frames += 1
            return None
        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.dropped_frames += 1
            return None
        self.is_running = True
        self.last_frame_time = time.time()
        self.height, self.width = frame.shape[:2]
        return frame
 
    def reconnect(self):
        """Attempt to re-open the camera stream."""
        try:
            return self.start()
        except ConnectionError as e:
            self.is_running = False
            self.last_error = str(e)
            return False
 
    def stop(self):
        """Release the camera."""
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        print("[CAMERA] Released")
 
    def __del__(self):
        self.stop()
 
 
if __name__ == "__main__":
    # Quick test: show live DroidCam feed
    cam = CameraStream(camera_index=1, use_dshow=False)
    cam.start()
 
    print("Press 'q' to quit the camera test.")
    while True:
        frame = cam.read_frame()
        if frame is None:
            print("Lost frame!")
            time.sleep(0.1)
            continue
        cv2.imshow("GajaAlert - Camera Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
 
    cam.stop()
    cv2.destroyAllWindows()
