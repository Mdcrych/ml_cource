"""Heat / sheet rectangle detector on an upright block (YOLOv8-s, classes 0 heat, 1 sheet), train/colab/train_yolo_fields.py."""
from pathlib import Path

import cv2
import numpy as np


class FieldDetector:
    def __init__(self, path: str | Path, imgsz: int = 1024):
        from .yolo import load_yolo

        self.model, self.imgsz = load_yolo(path), imgsz

    def boxes(self, grey: np.ndarray) -> dict[str, tuple[int, int, int, int] | None]:
        """Most confident rectangle per field in block pixels (x0, y0, x1, y1), None where nothing is found."""
        image = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR) if grey.ndim == 2 else grey
        res = self.model.predict(image, imgsz=self.imgsz, conf=0.05, verbose=False)[0]
        out: dict[str, tuple[int, int, int, int] | None] = {"heat": None, "sheet": None}
        for cls, name in enumerate(("heat", "sheet")):
            sel = [k for k in range(len(res.boxes)) if int(res.boxes.cls[k]) == cls]
            if sel:
                k = max(sel, key=lambda i: float(res.boxes.conf[i]))
                out[name] = tuple(int(v) for v in res.boxes.xyxy[k].tolist())
        return out
