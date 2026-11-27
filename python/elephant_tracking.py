"""Associate one set of elephant observations per capture and compare confirmation rules."""
from collections import deque

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace, ROOT, YAML


class ElephantTracks:
    def __init__(self, window):
        args = YAML.load(ROOT / 'cfg/trackers/bytetrack.yaml')
        self.tracker = BYTETracker(IterableSimpleNamespace(**args))
        self.history = deque(maxlen=window)
        self.last_frame_id = None

    def reset(self):
        self.tracker.reset()
        self.history.clear()
        self.last_frame_id = None

    def update(self, observations, shape, frame_id, threshold, required, window):
        if self.history.maxlen != window:
            self.history = deque(self.history, maxlen=window)
        if frame_id is not None and frame_id == self.last_frame_id:
            return {}, [], 0, 0
        self.last_frame_id = frame_id
        rows = [[*xyxy, score, 0] for xyxy, score in observations]
        boxes = Boxes(np.asarray(rows, dtype=np.float32).reshape(-1, 6), shape[:2])
        tracks = self.tracker.update(boxes)
        labels = {int(row[-1]): int(row[4]) for row in tracks}
        eligible = {i for i, (_, score) in enumerate(observations) if score >= threshold}
        current = {labels[i] for i in eligible if i in labels}
        self.history.append((bool(eligible), current))
        counts = {tid: sum(tid in ids for _, ids in self.history) for tid in current}
        confirmed = sorted(tid for tid, hits in counts.items() if hits >= required)
        scene_hits = sum(hit for hit, _ in self.history) if eligible else 0
        return labels, confirmed, max(counts.values(), default=0), scene_hits
