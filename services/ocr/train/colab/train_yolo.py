"""YOLOv8 detector of the marking region on the full photo (one class), for Google Colab.

Data: yolo_data/ from yolo_dataset.py (images/{train,val,test}, labels/..., meta.csv).  Trains from the COCO
checkpoint, keeps the runs on Drive (--out), then measures on the test photos how well the best box matches the
operator's region (IoU) and how often no box is found.

    pip install ultralytics
    python train_yolo.py --data /content/yolo_data --out /content/drive/MyDrive/yolo-runs --epochs 60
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
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    from ultralytics import YOLO

    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: marking\n", encoding="utf-8")
    last = out / "region" / "weights" / "last.pt"
    if last.exists():
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(a.model)
        model.train(data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=str(out), name="region", exist_ok=True,
                    fliplr=0.0, flipud=0.0, degrees=5.0, translate=0.1, scale=0.3, mosaic=0.5, patience=20, seed=7, workers=2)
    best = YOLO(str(out / "region" / "weights" / "best.pt"))
    rows = list(csv.DictReader(open(root / "meta.csv", encoding="utf-8-sig")))
    test = [r for r in rows if r["part"] == "test"]
    ious, missing = [], 0
    for r in test:
        res = best.predict(str(root / "images" / "test" / r["image"]), imgsz=a.imgsz, conf=0.1, verbose=False)[0]
        if len(res.boxes) == 0:
            missing += 1
            ious.append(0.0)
            continue
        k = int(res.boxes.conf.argmax())
        x0, y0, x1, y1 = (res.boxes.xyxyn[k]).tolist()
        ious.append(iou((x0, y0, x1, y1), (float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"]))))
    ious = np.array(ious)
    result = {"test_photos": len(test), "no_box": missing, "iou_mean": float(ious.mean()), "iou_median": float(np.median(ious)),
              "iou_over_0.5": float((ious >= 0.5).mean()), "iou_over_0.7": float((ious >= 0.7).mean()), "iou_over_0.85": float((ious >= 0.85).mean())}
    for fmt in "ABC":
        sel = np.array([r["format"] == fmt for r in test])
        if sel.any():
            result[f"format_{fmt}_iou_over_0.7"] = float((ious[sel] >= 0.7).mean())
    (out / "region_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
