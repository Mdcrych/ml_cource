"""Draw what the two-stage pipeline sees: text region, text rows, what was read.

Three pictures per photo in <out>/<format>_<n>_<id>/ :
  1_frame.jpg   whole frame, the found marking region (green) and its text direction
  2_rows.jpg    deskewed block: every found text row (red) with the text the model read
  3_result.jpg  frame thumbnail + extracted heat/sheet vs. the file-name label

Region and rows come from classical image processing (dot density, projection-profile
deskew, morphology); the text is read by the fine-tuned TrOCR.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from app import imaging
from app.rules import extract_fields, normalize_compare
from line_train import read_rows, split_photos
from lines import LONG_SIDE, line_crop, prepared, read, segment
from roi import grown_region as dense_region
from train import parse_names

FONT_PATHS = ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_PATHS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def header(image: Image.Image, text: str, color=(30, 30, 30)) -> Image.Image:
    bar = Image.new("RGB", (image.width, 44), (245, 245, 245))
    ImageDraw.Draw(bar).text((10, 8), text, fill=color, font=font(24))
    out = Image.new("RGB", (image.width, image.height + 44), (255, 255, 255))
    out.paste(bar, (0, 0)); out.paste(image, (0, 44))
    return out


def visualise(row, args, model, processor, device, out_dir: Path) -> dict:
    image = read(args.data / row.file)
    region = dense_region(image)
    label = f"{row.heat} | {row.sheet}   (format {row.format})"
    folder = out_dir / f"{row.format}_{row.Index:03d}"
    folder.mkdir(parents=True, exist_ok=True)

    # 1. whole frame with the region
    frame = to_pil(image)
    draw = ImageDraw.Draw(frame)
    if region:
        (x0, y0, x1, y1), axis = region
        draw.rectangle([x0, y0, x1, y1], outline=(0, 200, 0), width=6)
        cx, cy, length = (x0 + x1) / 2, (y0 + y1) / 2, 0.45 * (x1 - x0)
        dx, dy = length * np.cos(np.radians(axis)), length * np.sin(np.radians(axis))
        draw.line([cx - dx, cy - dy, cx + dx, cy + dy], fill=(255, 140, 0), width=5)
        note = "green: found marking region, orange: direction of the text rows"
    else:
        (x0, y0, x1, y1), axis = (0, 0, image.shape[1], image.shape[0]), 0.0
        note = "marking region NOT found, whole frame used"
    header(frame, f"{note}\nlabel: {label}".split("\n")[0]).save(folder / "1_frame.jpg", quality=90)

    # 2. deskewed block, rows and the text read in them
    crop = imaging.rotate(image[y0:y1, x0:x1], axis % 360)
    joined, grey = prepared(crop, 0)
    boxes = segment(joined)
    tmp = folder / "_tmp"
    tmp.mkdir(exist_ok=True)
    names, kept = [], []
    for k, box in enumerate(boxes):
        piece = line_crop(grey, box)
        if piece is not None:
            name = f"{k}.png"
            cv2.imwrite(str(tmp / name), piece)
            names.append(name); kept.append(box)
    readings = read_rows(model, processor, device, tmp, names) if names else []
    block = to_pil(grey)
    scale = max(1.0, 900 / block.width)
    block = block.resize((int(block.width * scale), int(block.height * scale)))
    canvas = Image.new("RGB", (block.width + 520, block.height), (255, 255, 255))
    canvas.paste(block, (0, 0))
    d = ImageDraw.Draw(canvas)
    texts = []
    for box, (t0, s0, t1, s1) in zip(kept, readings):
        text, flipped = (t0, False) if s0 >= s1 else (t1, True)
        texts.append(text)
        x_min, x_max, y_min, y_max = (int(v * scale) for v in box)
        d.rectangle([x_min, y_min, x_max, y_max], outline=(220, 0, 0), width=3)
        d.text((block.width + 10, y_min), f"{text}{'   (read upside down)' if flipped else ''}", fill=(0, 0, 160), font=font(26))
    header(canvas, "red: text rows found | right: what the model read in each row").save(folder / "2_rows.jpg", quality=90)

    # 3. result
    fields = extract_fields(texts)
    got = f"{fields.heat or '—'} | {fields.sheet or '—'}"
    ok = normalize_compare(f"{fields.heat or ''}|{fields.sheet or ''}") == normalize_compare(f"{row.heat}|{row.sheet}")
    thumb = to_pil(cv2.resize(image, (640, 360)))
    td = ImageDraw.Draw(thumb)
    if region:
        k = 640 / image.shape[1]
        td.rectangle([x0 * k, y0 * k, x1 * k, y1 * k], outline=(0, 200, 0), width=3)
    panel = Image.new("RGB", (640 + 700, 360), (255, 255, 255))
    panel.paste(thumb, (0, 0))
    pd_ = ImageDraw.Draw(panel)
    pd_.text((660, 30), "label (file name)", fill=(90, 90, 90), font=font(24))
    pd_.text((660, 62), f"{row.heat} | {row.sheet}", fill=(0, 0, 0), font=font(34))
    pd_.text((660, 140), "model", fill=(90, 90, 90), font=font(24))
    pd_.text((660, 172), got, fill=(0, 140, 0) if ok else (200, 0, 0), font=font(34))
    pd_.text((660, 250), "EXACT MATCH" if ok else "no exact match", fill=(0, 140, 0) if ok else (200, 0, 0), font=font(28))
    header(panel, "result for the photo").save(folder / "3_result.jpg", quality=90)
    shutil.rmtree(tmp, ignore_errors=True)
    return {"file": row.file, "label": label, "model": got, "exact": bool(ok), "rows": len(kept), "region_found": region is not None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--model-dir", type=str, required=True, help="fine-tuned model (or a Hub id)")
    parser.add_argument("--out", type=Path, default=Path("visuals"))
    parser.add_argument("--per-format", type=int, default=4)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    args = parser.parse_args()
    device = torch.device("cuda")
    labels = pd.read_csv(args.artifacts / "labels.csv", dtype=str).fillna("")
    index = json.loads((args.artifacts / "lines" / "index.json").read_text(encoding="utf-8"))
    named = parse_names(args.data)
    named = named[named.file.isin(index)].reset_index(drop=True)
    _, valid, test = split_photos(named, labels, 240)
    photos = test if args.split == "test" else valid
    chosen = pd.concat([g.sample(n=min(args.per_format, len(g)), random_state=7) for _, g in photos.groupby("format")]).reset_index(drop=True)
    processor = TrOCRProcessor.from_pretrained(args.model_dir, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(args.model_dir).to(device)
    if args.out.exists():
        shutil.rmtree(args.out)
    summary = [visualise(row, args, model, processor, device, args.out) for row in chosen.itertuples()]
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"photos": len(summary), "exact": sum(s["exact"] for s in summary), "region_found": sum(s["region_found"] for s in summary)}))


if __name__ == "__main__":
    main()
