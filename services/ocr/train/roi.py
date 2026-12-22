"""Dense-dot marking region finder used by the trainer (tighter than app.imaging.find_marking_region)."""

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


def dense_region(image):
    """Window of text-block size with the highest density of bright dots; returns (box, axis) in pixels."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    s = 0.5
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    k = max(5, sw // 120) | 1
    top = cv2.morphologyEx(small, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dots = (top >= max(25.0, float(np.percentile(top, 98.5)))).astype(np.float32)
    dots[: int(sh * 0.14), : int(sw * 0.16)] = 0
    # isolated bright dots only: drop large bright blobs (roller highlights, edges)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dots.astype(np.uint8))
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] > (k * k) * 3:
            dots[labels == i] = 0
    win = (int(sw * 0.34) | 1, int(sh * 0.50) | 1)
    density = cv2.boxFilter(dots, -1, win, normalize=False, borderType=cv2.BORDER_CONSTANT)
    cy, cx = np.unravel_index(int(np.argmax(density)), density.shape)
    x0, x1 = max(0, cx - win[0] // 2), min(sw, cx + win[0] // 2)
    y0, y1 = max(0, cy - win[1] // 2), min(sh, cy + win[1] // 2)
    ys, xs = np.nonzero(dots[y0:y1, x0:x1])
    if len(xs) < 30:
        return None
    xs, ys = xs + x0, ys + y0
    # robust box: 3rd..97th percentile of the dots in the window, padded
    bx0, bx1 = np.percentile(xs, [3, 97]); by0, by1 = np.percentile(ys, [3, 97])
    padx, pady = 0.12 * (bx1 - bx0) + 8, 0.12 * (by1 - by0) + 8
    bx0, bx1 = max(0, bx0 - padx), min(sw, bx1 + padx); by0, by1 = max(0, by0 - pady), min(sh, by1 + pady)
    inside = (xs >= bx0) & (xs <= bx1) & (ys >= by0) & (ys <= by1)
    theta = line_direction(xs[inside].astype(np.float64), ys[inside].astype(np.float64))
    return (int(bx0 / s), int(by0 / s), int(bx1 / s), int(by1 / s)), float(theta)


def grown_region(image):
    """Dense window as a seed, then grow to the whole connected dot cluster (text rows may be long)."""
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
