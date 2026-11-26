"""
GajaAlert - Frame Preprocessor Module
Enhances low-light and slightly blurred frames without destroying fine texture.
 
Techniques:
  - Adaptive gamma lift for dark/shadowed regions
  - Mild CLAHE (Contrast Limited Adaptive Histogram Equalization) in LAB space
  - Gentle unsharp masking for soft/blurry frames (without bilateral skin-blurring)
"""
 
import cv2
import numpy as np
 
 
class FramePreprocessor:
    """Enhances camera frames for better detection in low-light or soft-focus conditions."""
 
    def __init__(self, enable_clahe=True, enable_sharpen=True,
                 clahe_clip=2.0, clahe_grid=8, gamma=0.72):
        self.enable_clahe = enable_clahe
        self.enable_sharpen = enable_sharpen
        self.clahe_clip = clahe_clip
        self.clahe_grid = clahe_grid
        self.gamma = gamma
        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clip,
            tileGridSize=(clahe_grid, clahe_grid)
        )
 
        # Build gamma lookup table once
        self._gamma_lut = np.array(
            [((i / 255.0) ** self.gamma) * 255.0 for i in range(256)],
            dtype=np.uint8
        )
 
        # Thresholds for triggering fallback enhancement
        self.dark_threshold = 85
        self.blur_threshold = 90
 
        self.last_metrics = {
            "brightness": 0.0,
            "sharpness": 0.0,
            "is_dark": False,
            "is_blurry": False,
        }
 
    def analyze_quality(self, frame):
        """Measure frame brightness (0-255) and Laplacian sharpness."""
        small = cv2.resize(frame, (320, 180)) if frame.shape[1] > 320 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        metrics = {
            "brightness": round(brightness, 1),
            "sharpness": round(sharpness, 1),
            "is_dark": brightness < self.dark_threshold,
            "is_blurry": sharpness < self.blur_threshold,
        }
        self.last_metrics = metrics
        return metrics
 
    def enhance_low_light(self, frame):
        """Apply gentle gamma lift + mild CLAHE to lightness channel."""
        lifted = cv2.LUT(frame, self._gamma_lut)
        lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_enhanced = self.clahe.apply(l)
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
 
    def sharpen(self, frame):
        """Sharpen soft edges using conservative unsharp masking."""
        blurred = cv2.GaussianBlur(frame, (0, 0), 2.0)
        return cv2.addWeighted(frame, 1.35, blurred, -0.35, 0)
 
    def process(self, frame):
        """Auto-detect conditions and apply gentle enhancement.
 
        Returns:
            (enhanced_frame, enhancements_applied: list of str)
        """
        metrics = self.analyze_quality(frame)
        enhanced = frame.copy()
        applied = []
 
        if self.enable_clahe and metrics["is_dark"]:
            enhanced = self.enhance_low_light(enhanced)
            applied.append("GAMMA+CLAHE")
 
        if self.enable_sharpen and metrics["is_blurry"]:
            enhanced = self.sharpen(enhanced)
            applied.append("SHARPEN")
 
        return enhanced, applied
 
    def force_enhance(self, frame):
        """Apply low-light and sharpen enhancements."""
        return self.sharpen(self.enhance_low_light(frame))
 
 
if __name__ == "__main__":
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Cannot open camera")
        exit()
 
    preprocessor = FramePreprocessor()
    print("Showing original (left) vs enhanced (right). Press 'q' to quit.")
 
    while True:
        ret, frame = cap.read()
        if not ret:
            break
 
        enhanced, applied = preprocessor.process(frame)
        h, w = frame.shape[:2]
        comparison = np.hstack([frame, enhanced])
 
        cv2.putText(comparison, "Original", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        label = f"Enhanced: {', '.join(applied)}" if applied else "Enhanced: (no change needed)"
        cv2.putText(comparison, label, (w + 10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
 
        m = preprocessor.last_metrics
        info = f"Brightness: {m['brightness']:.0f} | Sharpness: {m['sharpness']:.0f}"
        cv2.putText(comparison, info, (10, h - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
 
        cv2.imshow("GajaAlert - Preprocessor Test", comparison)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
 
    cap.release()
    cv2.destroyAllWindows()
