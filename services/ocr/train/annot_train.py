"""Fine-tune the TrOCR line reader on the operator's rectangles (crops.csv from annot_dataset.py, train split).

Validation: ~12 % of the heats (per format) are held out as a group; the best epoch on validation
exact match is saved.  Test crops are never read here.

    python annot_train.py --crops artifacts/annot_crops --init models/ocr/lines-abc --out models/ocr/lines-ann
"""
import argparse
import csv
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from app.metrics import levenshtein
from crop_eval import norm

SEED = 7
MAX_LEN = 32


class Crops(Dataset):
    def __init__(self, rows, root, processor, augment):
        self.rows, self.root, self.processor, self.augment = rows, root, processor, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        image = Image.open(self.root / r["image"]).convert("RGB")
        if self.augment:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.7, 1.3))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.7, 1.4))
            image = image.rotate(random.uniform(-3, 3), expand=True, fillcolor=tuple(int(v) for v in np.asarray(image).reshape(-1, 3).mean(0)))
            w, h = image.size
            s = random.uniform(0.9, 1.1)
            image = image.resize((max(8, int(w * s)), max(8, int(h * random.uniform(0.9, 1.1)))))
        pixel = self.processor(images=image, return_tensors="pt").pixel_values[0]
        ids = self.processor.tokenizer(r["text"], max_length=MAX_LEN, truncation=True, padding="max_length", return_tensors="pt").input_ids[0]
        ids[ids == self.processor.tokenizer.pad_token_id] = -100
        return pixel, ids


def evaluate(model, processor, rows, root, device):
    model.eval()
    ok = errors = chars = 0
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            chunk = rows[start:start + 32]
            pixels = processor(images=[Image.open(root / r["image"]).convert("RGB") for r in chunk], return_tensors="pt").pixel_values.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model.generate(pixels, max_new_tokens=MAX_LEN, num_beams=3)
            for r, t in zip(chunk, processor.batch_decode(out, skip_special_tokens=True)):
                ok += norm(t) == norm(r["text"])
                errors += levenshtein(norm(t), norm(r["text"]))
                chars += len(norm(r["text"]))
    return ok / len(rows), errors / chars


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--init", default="models/ocr/lines-abc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    root = Path(a.crops)
    rows = list(csv.DictReader(open(root / "crops.csv", encoding="utf-8-sig")))
    heats = sorted({(r["format"], r["heat"]) for r in rows})
    rng = np.random.default_rng(SEED)
    held = set()
    for fmt in "ABC":
        names = sorted(h for f, h in heats if f == fmt)
        rng.shuffle(names)
        held.update(names[: max(1, round(0.12 * len(names)))])
    valid = [r for r in rows if r["heat"] in held]
    train = [r for r in rows if r["heat"] not in held]
    print(len(train), "train crops,", len(valid), "validation crops", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = TrOCRProcessor.from_pretrained(a.init, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(a.init).to(device)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    loader = DataLoader(Crops(train, root, processor, True), batch_size=a.batch, shuffle=True, num_workers=2, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.05, 1 - s / total))
    best, out = -1.0, Path(a.out)
    base = evaluate(model, processor, valid, root, device)
    print(f"start: validation exact {base[0]:.3f} CER {base[1]:.3f}", flush=True)
    started = time.perf_counter()
    for epoch in range(a.epochs):
        model.train()
        losses = []
        for pixel, ids in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(pixel_values=pixel.to(device), labels=ids.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        exact, cer = evaluate(model, processor, valid, root, device)
        print(f"epoch {epoch + 1}/{a.epochs} loss {np.mean(losses):.3f} validation exact {exact:.3f} CER {cer:.3f} ({time.perf_counter() - started:.0f}s)", flush=True)
        if exact > best:
            best = exact
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out)
            processor.save_pretrained(out)
            for extra in ("split.json",):
                if (Path(a.init) / extra).exists():
                    shutil.copy(Path(a.init) / extra, out / extra)
    print("best validation exact", best)


if __name__ == "__main__":
    main()
