"""Stage 1 of the two-stage pipeline: marking region -> CRAFT text lines -> line crops.

For every photo the dense-dot region is cut out, rotated so the text axis is horizontal and
looked at in two rotations (0 and 90 degrees: the axis is known only up to a quarter turn).
CRAFT (EasyOCR detector) runs on the dot-joined image; the crops themselves are taken from
the grey-level image of identical geometry.  EasyOCR also reads each line in both reading
directions; those texts only serve to *label* training lines (matching to the file-name
label) and are never used as the final answer.

    python lines.py prepare [--limit N]     # writes /artifacts/lines/index.json + crops
    python lines.py coverage                # how often a line resembles the true heat / sheet
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from app import imaging
from app.rules import normalize_compare
from roi import grown_region as dense_region  # grows the dense window to the whole dot cluster (rows may be long)

ALLOWLIST = "0123456789-BВVZ"
ROTATIONS = (0,)  # the block is deskewed by roi.line_direction; only the reading direction (0/180) is open
LONG_SIDE = 1000
DETECT = dict(text_threshold=0.5, low_text=0.3, link_threshold=0.5, canvas_size=2000, mag_ratio=1.0,
              width_ths=0.7, add_margin=0.1, slope_ths=0.3, ycenter_ths=0.5, height_ths=0.5)


def read(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def prepared(crop: np.ndarray, rotation: int) -> tuple[np.ndarray, np.ndarray]:
    """(dot-joined image for detection, grey-level image for the crops) with identical geometry."""
    rotated = imaging.rotate(crop, rotation)
    imaging.JOIN_DOTS = True
    joined = imaging.enhance(rotated, LONG_SIDE)
    imaging.JOIN_DOTS = False
    grey = imaging.enhance(rotated, LONG_SIDE)
    return joined, grey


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


def flip_boxes(horizontal, free, width, height):
    h2 = [[width - b[1], width - b[0], height - b[3], height - b[2]] for b in horizontal]
    f2 = [[[width - x, height - y] for x, y in poly] for poly in free]
    return h2, f2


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


def prepare(args) -> None:
    out = args.artifacts / "lines"
    (out / "crops").mkdir(parents=True, exist_ok=True)
    reader = None
    if args.easyocr:
        import easyocr

        reader = easyocr.Reader(["ru", "en"], gpu=True, model_storage_directory=str(args.weights), user_network_directory=str(args.weights), download_enabled=False, verbose=False)
    from train import parse_names  # noqa: PLC0415

    named = parse_names(args.data)
    if args.limit:
        named = named.sample(n=args.limit, random_state=2026) if len(named) > args.limit else named
    index, started = {}, time.time()
    for n, row in enumerate(named.itertuples(), 1):
        image = read(args.data / row.file)
        region = dense_region(image)
        (x0, y0, x1, y1), axis = region if region else ((0, 0, image.shape[1], image.shape[0]), 0.0)
        crop = imaging.rotate(image[y0:y1, x0:x1], axis % 360)
        lines = []
        for rotation in ROTATIONS:
            joined, grey = prepared(crop, rotation)
            height, width = joined.shape[:2]
            rows_boxes, token_boxes = segment(joined), segment(joined, tokens=True)
            horizontal, free = rows_boxes + token_boxes, []
            roles = ["row"] * len(rows_boxes) + ["tok"] * len(token_boxes)
            boxes = [("h", b) for b in horizontal] + [("f", p) for p in free]
            texts = {}
            for flip in (0, 180):
                if flip == 0:
                    src, hl, fl = joined, horizontal, free
                else:
                    src = cv2.rotate(joined, cv2.ROTATE_180)
                    hl, fl = flip_boxes(horizontal, free, width, height)
                src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
                rows = reader.recognize(src, horizontal_list=hl, free_list=fl, allowlist=ALLOWLIST, detail=1) if boxes and reader else []
                texts[flip] = [(str(t), float(c)) for _, t, c in rows]
            for k, (kind, box) in enumerate(boxes):
                piece = line_crop(grey, box if kind == "h" else box)
                if piece is None:
                    continue
                name = f"{n - 1:05d}_{rotation}_{k}.png"
                cv2.imwrite(str(out / "crops" / name), piece)
                entry = {"crop": name, "rotation": rotation, "kind": kind, "role": roles[k] if k < len(roles) else "row"}
                for flip in (0, 180):
                    if k < len(texts[flip]):
                        entry[f"text{flip}"], entry[f"conf{flip}"] = texts[flip][k]
                lines.append(entry)
        index[row.file] = {"id": n - 1, "lines": lines}
        if n % 50 == 0:
            print(f"lines {n}/{len(named)}  {time.time() - started:.0f}s", flush=True)
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print("prepared", len(index), "photos,", sum(len(v["lines"]) for v in index.values()), "lines", flush=True)


def substring_distance(target: str, text: str) -> int:
    """Edit distance of `target` to the best-matching substring of `text` (Sellers)."""
    previous = list(range(len(target) + 1))
    best = previous[-1]
    for ch in text:
        current = [0]
        for j, tc in enumerate(target, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ch != tc)))
        best = min(best, current[-1])
        previous = current
    return best


def printed_sheet(sheet: str) -> str:
    return f"{sheet[:5]}-{sheet[5:]}" if len(sheet) == 9 else sheet


def similarity(target: str, text: str) -> float:
    target, text = normalize_compare(target), normalize_compare(text)
    if not target or not text:
        return 0.0
    return 1 - substring_distance(target, text) / len(target)


def best_line(index_entry: dict, target: str) -> tuple[float, dict | None, int]:
    best, best_line_, best_flip = 0.0, None, 0
    for line in index_entry["lines"]:
        for flip in (0, 180):
            text = line.get(f"text{flip}")
            if text:
                score = similarity(target, text)
                if score > best:
                    best, best_line_, best_flip = score, line, flip
    return best, best_line_, best_flip


def coverage(args) -> None:
    from train import parse_names  # noqa: PLC0415

    index = json.loads((args.artifacts / "lines" / "index.json").read_text(encoding="utf-8"))
    named = parse_names(args.data).set_index("file")
    rows = []
    for file, entry in index.items():
        info = named.loc[file]
        heat_sim, *_ = best_line(entry, info.heat)
        sheet_sim = best_line(entry, printed_sheet(info.sheet))[0] if info["format"] == "A" else None
        rows.append({"format": info["format"], "lines": len(entry["lines"]), "heat": heat_sim, "sheet": sheet_sim})
    frame = pd.DataFrame(rows)
    report = {"photos": len(frame), "mean_lines": round(frame.lines.mean(), 1)}
    for fmt, group in frame.groupby("format"):
        report[fmt] = {"n": len(group), **{f"heat>={t}": round(float((group.heat >= t).mean()), 2) for t in (0.6, 0.8, 0.95)}}
        if fmt == "A":
            report[fmt].update({f"sheet>={t}": round(float((group.sheet >= t).mean()), 2) for t in (0.6, 0.8, 0.95)})
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "coverage"])
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--artifacts", type=Path, default=Path("/artifacts"))
    parser.add_argument("--weights", type=Path, default=Path("/weights"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--easyocr", action="store_true", help="also read the lines with EasyOCR (weak on dotted text; off by default)")
    args = parser.parse_args()
    {"prepare": prepare, "coverage": coverage}[args.command](args)
