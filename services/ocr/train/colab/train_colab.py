"""Self-contained TrOCR fine-tuning for Google Colab (crops.csv + PNG from annot_dataset.py, train split only).

Starts from the base microsoft/trocr-base-printed (not from an earlier fine-tuned reader, so nothing
trained on today's test photos leaks in).  Validation: ~12 % of the heats per format are held out as a
group.  Saves the best epoch to --out and the latest state to --out/last.pt, --resume continues from it.

    python train_colab.py --crops annot_crops --out /content/drive/MyDrive/lines-ann --epochs 15
"""
import argparse
import csv
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

SEED = 7
MAX_LEN = 32
CYR = str.maketrans("ВЕКМНОРСТХ", "BEKMHOPCTX")


def norm(text):
    return re.sub(r"\s+", "", str(text)).upper().translate(CYR)


def levenshtein(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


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


def evaluate(model, processor, rows, root, device, amp):
    model.eval()
    ok = errors = chars = 0
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            chunk = rows[start:start + 32]
            pixels = processor(images=[Image.open(root / r["image"]).convert("RGB") for r in chunk], return_tensors="pt").pixel_values.to(device)
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                out = model.generate(pixels, max_new_tokens=MAX_LEN, num_beams=1)
            for r, t in zip(chunk, processor.batch_decode(out, skip_special_tokens=True)):
                ok += norm(t) == norm(r["text"])
                errors += levenshtein(norm(t), norm(r["text"]))
                chars += len(norm(r["text"]))
    return ok / len(rows), errors / chars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--init", default="microsoft/trocr-base-printed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    root, out = Path(a.crops), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(root / "crops.csv", encoding="utf-8-sig")))
    rng = np.random.default_rng(SEED)
    held = set()
    for fmt in "ABC":
        names = sorted({r["heat"] for r in rows if r["format"] == fmt})
        rng.shuffle(names)
        held.update(names[: max(1, round(0.12 * len(names)))])
    valid = [r for r in rows if r["heat"] in held]
    train = [r for r in rows if r["heat"] not in held]
    print(len(train), "train crops,", len(valid), "validation crops", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = None
    if device.type == "cuda":
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print("device", device, "amp", amp, flush=True)
    processor = TrOCRProcessor.from_pretrained(a.init)
    model = VisionEncoderDecoderModel.from_pretrained(a.init).to(device)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    loader = DataLoader(Crops(train, root, processor, True), batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.05, 1 - s / total))
    scaler = torch.amp.GradScaler("cuda", enabled=amp is torch.float16)
    best, first = -1.0, 0
    if a.resume and (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        best, first = state["best"], state["epoch"]
        print("resumed after epoch", first, "best", best, flush=True)
    started = time.perf_counter()
    for epoch in range(first, a.epochs):
        model.train()
        losses = []
        for pixel, ids in loader:
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                loss = model(pixel_values=pixel.to(device), labels=ids.to(device)).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        exact, cer = evaluate(model, processor, valid, root, device, amp)
        print(f"epoch {epoch + 1}/{a.epochs} loss {np.mean(losses):.3f} validation exact {exact:.3f} CER {cer:.3f} ({time.perf_counter() - started:.0f}s)", flush=True)
        if exact > best:
            best = exact
            model.save_pretrained(out)
            processor.save_pretrained(out)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best, "epoch": epoch + 1}, out / "last.pt")
    print("best validation exact", best)


if __name__ == "__main__":
    main()
