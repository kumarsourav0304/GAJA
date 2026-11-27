"""Replay labeled, trimmed clips through both confirmation rules, without alert dispatch.

Supply one encounter per --positive clip, beginning when an elephant is visible.
Use --negative for elephant-free footage. Times are seconds on the video timeline.
"""
import argparse
import json
import math
from pathlib import Path

import cv2

from elephant_detector import ElephantDetector


def replay(detector, path, quiet, sample_hz=None, seconds=None):
    detector.reset()
    cap = cv2.VideoCapture(str(path))
    first = {"scene": None, "track": None}
    episodes = dict.fromkeys(first, 0)
    last_seen = dict.fromkeys(first)
    frames = analyzed = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read video with a valid frame rate: {path}")
        stride = max(1, round(fps / sample_hz)) if sample_hz else 1
        while seconds is None or frames / fps < seconds:
            success, frame = cap.read()
            if not success:
                break
            index = frames
            frames += 1
            if index % stride:
                continue
            analyzed += 1
            at = index / fps
            result = detector.detect(frame, frame_id=index)
            for rule in first:
                if last_seen[rule] is not None and at - last_seen[rule] >= quiet:
                    last_seen[rule] = None
                if result[f"{rule}_confirmed"] and last_seen[rule] is None:
                    episodes[rule] += 1
                    if first[rule] is None:
                        first[rule] = round(at, 3)
                    last_seen[rule] = at
                elif last_seen[rule] is not None and result["found"]:
                    last_seen[rule] = at
    finally:
        cap.release()
    if analyzed == 0:
        raise ValueError(f"No decodable frames: {path}")
    return {"clip": str(path), "seconds": frames / fps, "frames_analyzed": analyzed,
            "first_warning_seconds": first, "episodes": episodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive", type=Path, nargs="+", default=[])
    parser.add_argument("--negative", type=Path, nargs="+", default=[])
    parser.add_argument("--sample-hz", type=float, help="Target processing rate, rounded to a frame stride")
    parser.add_argument("--seconds", type=float, help="Maximum duration per clip")
    args = parser.parse_args()
    if not (args.positive or args.negative):
        parser.error("Supply at least one labeled video.")
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "config/settings.json").read_text())
    weights = root / cfg["model_path"]
    detector = ElephantDetector(model_path=str(weights) if weights.exists() else cfg["model_path"],
                                device=cfg["device"], confidence=cfg["confidence_threshold"],
                                image_size=cfg["image_size"], confirmation_frames=cfg["confirmation_frames"],
                                confirmation_window=cfg["confirmation_window"], use_tta=cfg["use_tta"],
                                enable_preprocessing=cfg["enable_preprocessing"])
    detector.load_model()
    counts = {rule: {"missed_encounters": 0, "false_alerts": 0} for rule in ("scene", "track")}
    negative_hours = 0
    for label, clips in (("positive", args.positive), ("negative", args.negative)):
        for path in clips:
            result = replay(detector, path, cfg["scan_window_seconds"], args.sample_hz, args.seconds)
            print(json.dumps({"label": label, **result}), flush=True)
            for rule, counter in counts.items():
                if label == "positive":
                    counter["missed_encounters"] += int(result["first_warning_seconds"][rule] is None)
                else:
                    counter["false_alerts"] += result["episodes"][rule]
            if label == "negative":
                negative_hours += result["seconds"] / 3600
    for counter in counts.values():
        counter["false_alerts_per_negative_hour"] = counter["false_alerts"] / negative_hours if negative_hours else None
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
