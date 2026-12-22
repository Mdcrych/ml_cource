"""Rotation model for text blocks: ConvNeXt-Tiny (ImageNet weights) that predicts how much a block is turned.

Training data are the operator's upright blocks (rot_data/ from rot_dataset.py) turned by random angles; the label is
the applied angle in 5-degree bins (72 classes, circular soft labels).  At inference the block is turned back by the
predicted angle.  Test: the photos in meta.csv with split == test, read as the automatic stage produced them
(stored block, or stored block turned by 180 degrees where the operator flipped it) plus random synthetic angles.

    python train_rot.py --data rot_data --out /content/drive/MyDrive/rot-model --epochs 12
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

SEED = 7
BINS = 72
STEP = 360 / BINS
RES = 384
MEAN, STD = 0.449, 0.226  # ImageNet grey statistics


def to_square(grey):
    """Pad to a square with the median grey so that turning never cuts the content."""
    h, w = grey.shape
    side = max(h, w)
    fill = int(np.median(grey))
    out = np.full((side, side), fill, np.uint8)
    out[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = grey
    return out


def turn(square, angle):
    """Turn counter-clockwise by `angle` degrees, same canvas size."""
    side = square.shape[0]
    m = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.0)
    return cv2.warpAffine(square, m, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=int(np.median(square)))


def tensor(square):
    small = cv2.resize(square, (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = torch.from_numpy((small - MEAN) / STD)[None]
    return x.repeat(3, 1, 1)


def soft_label(angle):
    centre = (angle / STEP) % BINS
    idx = torch.arange(BINS, dtype=torch.float32)
    d = torch.minimum((idx - centre) % BINS, (centre - idx) % BINS)
    w = torch.exp(-0.5 * (d / 1.0) ** 2)
    return w / w.sum()


def decode(logits):
    """Angle in degrees [0, 360) from class scores: arg-max bin refined by the circular mean of its neighbours."""
    p = logits.softmax(-1)
    best = p.argmax(-1)
    out = []
    for row, b in zip(p, best.tolist()):
        idx = torch.tensor([(b + k) % BINS for k in (-2, -1, 0, 1, 2)])
        ang = idx.float() * STEP
        wts = row[idx]
        x, y = (wts * torch.cos(torch.deg2rad(ang))).sum(), (wts * torch.sin(torch.deg2rad(ang))).sum()
        out.append(float(torch.rad2deg(torch.atan2(y, x))) % 360)
    return out


def circ_err(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


class Turned(Dataset):
    def __init__(self, squares, per_image, augment, seed=None):
        self.squares, self.per, self.augment = squares, per_image, augment
        self.fixed = None
        if seed is not None:  # fixed angles for validation
            rng = random.Random(seed)
            self.fixed = [rng.uniform(0, 360) for _ in range(len(squares) * per_image)]

    def __len__(self):
        return len(self.squares) * self.per

    def __getitem__(self, i):
        sq = self.squares[i % len(self.squares)]
        angle = self.fixed[i] if self.fixed else random.uniform(0, 360)
        if self.augment:
            sq = np.clip(sq.astype(np.float32) * random.uniform(0.75, 1.3) + random.uniform(-20, 20), 0, 255).astype(np.uint8)
            s = random.uniform(0.85, 1.0)  # zoom in a little: the block does not always fill the frame
            side = sq.shape[0]
            c = int(side * s)
            x0, y0 = random.randint(0, side - c), random.randint(0, side - c)
            sq = cv2.resize(sq[y0:y0 + c, x0:x0 + c], (side, side))
        x = tensor(turn(sq, angle))
        if self.augment:
            x = x + torch.randn_like(x) * 0.05
        return x, soft_label(angle), angle


def load(root, rows):
    return [to_square(cv2.imread(str(root / "images" / r["image"]), cv2.IMREAD_GRAYSCALE)) for r in rows]


@torch.inference_mode()
def predict(model, xs, device, amp):
    model.eval()
    out = []
    for i in range(0, len(xs), 32):
        batch = torch.stack(xs[i:i + 32]).to(device)
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            out += decode(model(batch).float().cpu())
    return out


def evaluate_synthetic(model, loader, device, amp):
    model.eval()
    errs = []
    with torch.inference_mode():
        for x, _, angle in loader:
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                pred = decode(model(x.to(device)).float().cpu())
            errs += [circ_err(p, a) for p, a in zip(pred, angle.tolist())]
    errs = np.array(errs)
    return float((errs <= 10).mean()), float(np.median(errs)), float(errs.mean())


def evaluate_real(model, rows, squares, device, amp):
    """The stage's block: stored block (no flip) or the stored block turned by 180 degrees (operator flipped)."""
    xs = [tensor(turn(sq, 180.0) if int(r["flip"]) else sq) for r, sq in zip(rows, squares)]
    pred = predict(model, xs, device, amp)
    want = [180.0 if int(r["flip"]) else 0.0 for r in rows]
    errs = np.array([circ_err(p, w) for p, w in zip(pred, want)])
    side = np.array([min(circ_err(p, 0), circ_err(p, 180)) for p in pred])
    flip_ok = np.array([(circ_err(p, 180) < circ_err(p, 0)) == bool(int(r["flip"])) for p, r in zip(pred, rows)])
    return {"within10": float((errs <= 10).mean()), "within5": float((errs <= 5).mean()), "median_err": float(np.median(errs)),
            "flip_decision_accuracy": float(flip_ok.mean()), "sideways_over_20deg": float((side > 20).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--per_image", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    root, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(root / "meta.csv", encoding="utf-8-sig")))
    test = [r for r in rows if r["split"] == "test"]
    rest = [r for r in rows if r["split"] == "train"]
    rng = np.random.default_rng(SEED)
    held = set()
    for fmt in "ABC":
        names = sorted({r["heat"] for r in rest if r["format"] == fmt})
        rng.shuffle(names)
        held.update(names[: max(1, round(0.12 * len(names)))])
    train = [r for r in rest if r["heat"] not in held]
    valid = [r for r in rest if r["heat"] in held]
    print(len(train), "train,", len(valid), "validation,", len(test), "test blocks", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16) if device.type == "cuda" else None  # T4 only emulates bf16
    print("device", device, "amp", amp, flush=True)
    sq_train, sq_valid, sq_test = load(root, train), load(root, valid), load(root, test)
    loader = DataLoader(Turned(sq_train, a.per_image, True), batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True)
    vloader = DataLoader(Turned(sq_valid, 4, False, seed=3), batch_size=32, num_workers=a.workers)
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, BINS)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    total = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * (0.5 * (1 + math.cos(math.pi * s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp is torch.float16)
    best, started = -1.0, time.perf_counter()
    for epoch in range(a.epochs):
        model.train()
        losses = []
        for x, y, _ in loader:
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                logits = model(x.to(device))
            loss = -(y.to(device) * F.log_softmax(logits.float(), -1)).sum(-1).mean()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        w10, med, mean = evaluate_synthetic(model, vloader, device, amp)
        print(f"epoch {epoch + 1}/{a.epochs} loss {np.mean(losses):.3f} validation within10 {w10:.3f} median {med:.1f} mean {mean:.1f} ({time.perf_counter() - started:.0f}s)", flush=True)
        if w10 > best:
            best = w10
            torch.save({"model": model.state_dict(), "bins": BINS, "res": RES, "mean": MEAN, "std": STD}, out / "rot.pt")
    state = torch.load(out / "rot.pt", map_location=device)
    model.load_state_dict(state["model"])
    result = {"best_validation_within10": best,
              "test_real_blocks": evaluate_real(model, test, sq_test, device, amp),
              "test_synthetic": dict(zip(("within10", "median", "mean"), evaluate_synthetic(model, DataLoader(Turned(sq_test, 4, False, seed=5), batch_size=32, num_workers=a.workers), device, amp)))}
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
