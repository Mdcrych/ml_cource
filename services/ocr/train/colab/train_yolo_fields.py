"""YOLOv8 detector of the heat and sheet rectangles on an upright block picture (classes: 0 heat, 1 sheet), for Colab.

Data: yolo_fields/ from yolo_fields_dataset.py.  After training, the best box of each class on the test blocks is
compared with the operator's rectangle (IoU), per format.

    pip install ultralytics
    python train_yolo_fields.py --data /content/yolo_fields --out /content/drive/MyDrive/yolo-runs --epochs 80
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    from ultralytics import YOLO

    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: heat\n  1: sheet\n", encoding="utf-8")
    last = out / "fields" / "weights" / "last.pt"
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(a.model).train(data=str(root / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=str(out), name="fields", exist_ok=True,
                            fliplr=0.0, flipud=0.0, degrees=4.0, translate=0.08, scale=0.25, mosaic=0.3, hsv_v=0.3, patience=25, seed=7, workers=2)
    best = YOLO(str(out / "fields" / "weights" / "best.pt"))
    rows = [r for r in csv.DictReader(open(root / "meta.csv", encoding="utf-8-sig")) if r["part"] == "test"]
    stats = {}
    for r in rows:
        w, h = float(r["w"]), float(r["h"])
        res = best.predict(str(root / "images" / "test" / r["image"]), imgsz=a.imgsz, conf=0.05, verbose=False)[0]
        for cls, field in enumerate(("heat", "sheet")):
            truth = json.loads(r[f"{field}_box"])
            if not truth:
                continue
            t = (truth[0] / w, truth[1] / h, truth[2] / w, truth[3] / h)
            sel = [k for k in range(len(res.boxes)) if int(res.boxes.cls[k]) == cls]
            value = 0.0
            if sel:
                k = max(sel, key=lambda i: float(res.boxes.conf[i]))
                value = iou(tuple(res.boxes.xyxyn[k].tolist()), t)
            stats.setdefault((field, r["format"]), []).append(value)
            stats.setdefault((field, "all"), []).append(value)
    result = {}
    for (field, fmt), vals in sorted(stats.items()):
        v = np.array(vals)
        result[f"{field}_{fmt}"] = {"n": len(v), "iou_mean": round(float(v.mean()), 3), "iou>=0.5": round(float((v >= 0.5).mean()), 3), "iou>=0.7": round(float((v >= 0.7).mean()), 3), "not_found": round(float((v == 0).mean()), 3)}
    (out / "fields_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
