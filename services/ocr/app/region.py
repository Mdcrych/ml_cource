"""Marking-region detector (YOLOv8-s, one class), trained by train/colab/train_yolo.py on the operator's regions."""
from pathlib import Path

import numpy as np


class RegionDetector:
    def __init__(self, path: str | Path, imgsz: int = 640):
        from .yolo import load_yolo

        self.model, self.imgsz = load_yolo(path), imgsz

    def box(self, image: np.ndarray) -> tuple[int, int, int, int] | None:
        """Pixels (x0, y0, x1, y1) of the most confident region in the full frame, or None."""
        res = self.model.predict(image, imgsz=self.imgsz, conf=0.1, verbose=False)[0]
        if len(res.boxes) == 0:
            return None
        k = int(res.boxes.conf.argmax())
        h, w = image.shape[:2]
        x0, y0, x1, y1 = res.boxes.xyxyn[k].tolist()
        return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
