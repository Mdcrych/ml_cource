"""Marking geometry shared by the service and the trainer: text region, deskew, text rows / tokens.

Classical image processing only (dot density, projection-profile deskew, morphology); the text
itself is read by the TrOCR model (app/lines_engine.py).
"""

from __future__ import annotations

import cv2
import numpy as np


def line_direction(xs, ys):
    """Direction (degrees, image coordinates, in [0, 180)) of the text lines of a dot cloud.

    Projection-profile deskew: at the right angle the dots of one line fall into the same narrow
    band, so the histogram of their offsets across the lines has the sharpest peaks.
    """
    bin_size = max(2.0, 0.012 * float(max(np.ptp(xs), np.ptp(ys), 1)))
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(0.0, 180.0, 1.0):
        a = np.radians(angle)
        offset = -xs * np.sin(a) + ys * np.cos(a)
        hist, _ = np.histogram(offset, bins=max(8, int(np.ptp(offset) / bin_size) + 1))
        score = float((hist.astype(np.float64) ** 2).sum())
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def grown_region(image, rank: int = 0):
    """Dense window as a seed (rank 0: the densest, rank k: the k-th after masking the better ones), then grow to the whole connected dot cluster (text rows may be long)."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    s = 0.5
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    k = max(5, sw // 120) | 1
    top = cv2.morphologyEx(small, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dots = (top >= max(25.0, float(np.percentile(top, 98.5)))).astype(np.uint8)
    dots[: int(sh * 0.14), : int(sw * 0.16)] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dots)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] > (k * k) * 3:
            dots[labels == i] = 0
    win = (int(sw * 0.34) | 1, int(sh * 0.50) | 1)
    density = cv2.boxFilter(dots.astype(np.float32), -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    for _ in range(rank):  # alternative candidates: hide the better windows
        ay, ax = np.unravel_index(int(np.argmax(density)), density.shape)
        density[max(0, ay - win[1] // 2): ay + win[1] // 2 + 1, max(0, ax - win[0] // 2): ax + win[0] // 2 + 1] = 0
    cy, cx = np.unravel_index(int(np.argmax(density)), density.shape)
    # link neighbouring dots into clusters; keep the clusters that hold the dense window's dots
    link = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(9, sw // 45) | 1,) * 2)
    blobs = cv2.dilate(dots, link)
    count, labels = cv2.connectedComponents(blobs)
    x0, x1 = max(0, cx - win[0] // 2), min(sw, cx + win[0] // 2)
    y0, y1 = max(0, cy - win[1] // 2), min(sh, cy + win[1] // 2)
    seed = labels[y0:y1, x0:x1][dots[y0:y1, x0:x1] > 0]
    if seed.size < 30:
        return None
    wanted = np.bincount(seed)
    wanted[0] = 0
    chosen = [i for i in range(1, len(wanted)) if wanted[i] >= 0.15 * wanted.max()]
    ys, xs = np.nonzero(np.isin(labels, chosen) & (dots > 0))
    bx0, bx1 = np.percentile(xs, [0.5, 99.5]); by0, by1 = np.percentile(ys, [0.5, 99.5])
    if (bx1 - bx0) > 0.8 * sw or (by1 - by0) > 0.9 * sh:   # linked to rollers/edges: fall back to the window
        ys, xs = np.nonzero(dots[y0:y1, x0:x1]); xs, ys = xs + x0, ys + y0
        bx0, bx1 = np.percentile(xs, [0.5, 99.5]); by0, by1 = np.percentile(ys, [0.5, 99.5])
    padx, pady = 0.07 * (bx1 - bx0) + 8, 0.12 * (by1 - by0) + 8
    bx0, bx1 = max(0, bx0 - padx), min(sw, bx1 + padx); by0, by1 = max(0, by0 - pady), min(sh, by1 + pady)
    inside = (xs >= bx0) & (xs <= bx1) & (ys >= by0) & (ys <= by1)
    theta = line_direction(xs[inside].astype(np.float64), ys[inside].astype(np.float64))
    return (int(bx0 / s), int(by0 / s), int(bx1 / s), int(by1 / s)), float(theta)


def line_crop(image: np.ndarray, box) -> np.ndarray | None:
    """box = [x_min, x_max, y_min, y_max] (horizontal) or 4 polygon points (free)."""
    if len(box) == 4 and np.isscalar(box[0]):
        x0, x1, y0, y1 = (int(v) for v in box)
        pad_y, pad_x = int(0.25 * (y1 - y0)) + 2, int(0.08 * (y1 - y0)) + 2
        x0, x1, y0, y1 = max(0, x0 - pad_x), min(image.shape[1], x1 + pad_x), max(0, y0 - pad_y), min(image.shape[0], y1 + pad_y)
        return image[y0:y1, x0:x1] if x1 - x0 > 8 and y1 - y0 > 6 else None
    pts = np.array(box, np.float32)
    (cx, cy), (w, h), angle = cv2.minAreaRect(pts)
    if w < h:
        w, h, angle = h, w, angle + 90
    w, h = int(w * 1.08) + 4, int(h * 1.5) + 4
    if w < 12 or h < 8:
        return None
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    matrix[0, 2] += w / 2 - cx
    matrix[1, 2] += h / 2 - cy
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def split_tall(gray: np.ndarray, boxes: list[list[int]]) -> list[list[int]]:
    """Split boxes that swallowed two text rows: cut at empty bands of the row profile."""
    if not boxes:
        return boxes
    heights = sorted(b[3] - b[2] for b in boxes)
    median = heights[len(heights) // 2]
    out = []
    mask = gray < 128
    for x0, x1, y0, y1 in boxes:
        if (y1 - y0) <= 1.6 * median:
            out.append([x0, x1, y0, y1])
            continue
        profile = np.convolve(mask[y0:y1, x0:x1].sum(axis=1).astype(float), np.ones(5) / 5, mode="same")
        active = profile > 0.22 * profile.max()
        pieces, start = [], None
        for i, flag in enumerate(list(active) + [False]):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                if i - start >= 14:
                    pieces.append((start, i))
                start = None
        if len(pieces) < 2:
            out.append([x0, x1, y0, y1])
            continue
        for a, b in pieces:
            cols = np.flatnonzero(mask[y0 + a:y0 + b, x0:x1].sum(axis=0) > 0)
            if cols.size:
                out.append([x0 + int(cols[0]), x0 + int(cols[-1]) + 1, y0 + a, y0 + b])
    return sorted(out, key=lambda b: (b[2], b[0]))


def segment(joined: np.ndarray, tokens: bool = False) -> list[list[int]]:
    """Text rows (tokens=False) or separate tokens of a row (tokens=True) on a deskewed block.

    Dots are closed into blobs.  Rows of format A are one wide blob each; on formats B/C the
    first row is "<code> <heat> <number> <sheet>" with big gaps, so heat and sheet are
    separate token blobs.  Returns boxes [x_min, x_max, y_min, y_max].
    """
    gray = cv2.cvtColor(joined, cv2.COLOR_BGR2GRAY)
    mask = (gray < 128).astype(np.uint8) * 255
    h, w = mask.shape
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if tokens:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.022) | 1, 5)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7)))
    else:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.06) | 1, 3)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(w * 0.05) | 1, 5)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = []
    for i in range(1, count):
        x, y, bw, bh, _area = stats[i]
        if tokens:
            if bh < 20 or bh > 0.2 * h or bw < 0.55 * bh or bw > 0.45 * w or bw < 0.02 * w:
                continue
        elif bh < 18 or bh > 0.25 * h or bw < 2.2 * bh or bw < 0.12 * w:
            continue
        boxes.append([int(x), int(x + bw), int(y), int(y + bh)])
    boxes = sorted(boxes, key=lambda b: (b[2], b[0]))
    return boxes if tokens else split_tall(gray, boxes)


def printed_sheet(sheet: str) -> str:
    return f"{sheet[:5]}-{sheet[5:]}" if len(sheet) == 9 else sheet
