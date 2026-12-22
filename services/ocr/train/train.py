"""Fine-tune TrOCR on authoritative labels delivered in the image file names.

The photo is 1280x720 and the dot-matrix marking is a small, rotated part of it, so the
network sees the marking region found by app.imaging (cropped, rotated so the text axis is
horizontal, contrast-normalised), not the whole frame.  The text axis does not tell which
way is up, hence every sample has two candidates (deskewed + 0/180): in training the one with
the lower loss is learned (hard EM), in evaluation the one with the better beam score wins.

Training uses every photo whose file name carries the authoritative label, except the 180
test photos (and any photo with the same heat+sheet as a test photo).  Validation is made of
whole heats that never appear in training.  Batches hold different heats and a mix of the
three marking formats; frequent heats are damped so that a few heats do not dominate.
A final test run must be requested explicitly after the model is selected.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageEnhance  # noqa: E402
from torch.utils.data import DataLoader, Dataset, Sampler  # noqa: E402
from transformers import TrOCRProcessor, VisionEncoderDecoderModel  # noqa: E402

from app import imaging  # noqa: E402
from app.dataset import FILENAME_LABEL  # noqa: E402
from app.metrics import levenshtein  # noqa: E402
from app.rules import normalize_compare  # noqa: E402
from roi import dense_region  # noqa: E402

SEED = 2026
MAX_LEN = 32
ORIENTATIONS = (0, 180)  # the block is deskewed (roi.line_direction); only the reading direction is open
N_ORI = len(ORIENTATIONS)
WORKERS = int(os.environ.get("OCR_WORKERS", "4"))
imaging.JOIN_DOTS = False  # keep grey levels for the pretrained network


def target(row: pd.Series) -> str:
    return f"{row.heat}|{row.sheet}"


def read(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def candidates(path: Path, region) -> list[Image.Image]:
    image = read(path)
    if region:
        (x0, y0, x1, y1), axis = region
        working = image[y0:y1, x0:x1]
    else:
        working, axis = image, 0.0
    out = []
    for extra in ORIENTATIONS:
        prepared = imaging.enhance(imaging.rotate(working, (axis + extra) % 360), 640)
        out.append(Image.fromarray(cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)))
    return out


class MarkingDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, root: Path, processor: TrOCRProcessor, augment: bool, regions: dict) -> None:
        self.rows, self.root, self.processor, self.augment, self.regions = rows.reset_index(drop=True), root, processor, augment, regions

    def __len__(self) -> int:
        return len(self.rows)

    def _prepare(self, image: Image.Image) -> Image.Image:
        if self.augment:
            image = image.rotate(random.uniform(-6, 6), expand=True, resample=Image.BICUBIC, fillcolor=(128, 128, 128))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.7, 1.6))
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.25))
        return image

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows.iloc[index]
        images = candidates(self.root / row.file, self.regions.get(row.file))
        pixels = torch.stack([self.processor(images=self._prepare(img), return_tensors="pt").pixel_values[0] for img in images])
        labels = self.processor.tokenizer(target(row), padding="max_length", max_length=MAX_LEN, truncation=True).input_ids
        labels = torch.tensor([t if t != self.processor.tokenizer.pad_token_id else -100 for t in labels])
        return {"pixel_values": pixels, "labels": labels}


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([row[key] for row in batch]) for key in ("pixel_values", "labels")}


class DiverseBatches(Sampler):
    """Batches of different heats with mixed formats; frequent heats are damped by 1/sqrt(count)."""

    FORMAT_SHARE = {"A": 0.45, "B": 0.30, "C": 0.25}

    def __init__(self, rows: pd.DataFrame, batch_size: int, batches: int, seed: int) -> None:
        rows = rows.reset_index(drop=True)
        self.batch_size, self.batches, self.rng = batch_size, batches, np.random.default_rng(seed)
        self.heat = rows["heat"].to_numpy()
        weight = 1.0 / np.sqrt(rows["heat"].map(rows["heat"].value_counts()).to_numpy())
        self.pools = {}
        for fmt in self.FORMAT_SHARE:
            idx = np.flatnonzero(rows["format"].to_numpy() == fmt)
            self.pools[fmt] = (idx, weight[idx] / weight[idx].sum()) if len(idx) else None

    def __len__(self) -> int:
        return self.batches

    def __iter__(self):
        formats = [f for f in self.FORMAT_SHARE if self.pools[f] is not None]
        share = np.array([self.FORMAT_SHARE[f] for f in formats])
        share = share / share.sum()
        for _ in range(self.batches):
            batch, used = [], set()
            for fmt in self.rng.choice(formats, size=self.batch_size, p=share):
                idx, prob = self.pools[fmt]
                for _try in range(20):
                    pick = int(self.rng.choice(idx, p=prob))
                    if self.heat[pick] not in used:
                        break
                batch.append(pick)
                used.add(self.heat[pick])
            yield batch


def parse_names(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(root.rglob("*.jpg")):
        match = FILENAME_LABEL.search(path.name)
        if match is None:
            continue
        letter = match.group("letter").upper()
        letter = "В" if letter == "B" else letter
        digits = match.group("heat_digits")
        if letter not in ("В", "Z", "V") or len(digits) != (6 if letter == "В" else 5):
            continue
        rows.append({"file": str(path.relative_to(root)), "heat": f"{match.group('year')}-{letter}{digits}",
                     "sheet": match.group("sheet").replace("-", ""), "format": {"В": "A", "Z": "B", "V": "C"}[letter]})
    return pd.DataFrame(rows)


def load_regions(root: Path, files: list[str], cache: Path) -> dict:
    raw = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    regions = {k: ((tuple(v[0]), v[1]) if v else None) for k, v in raw.items()}
    todo = [f for f in files if f not in regions]
    for n, name in enumerate(todo, 1):
        regions[name] = dense_region(read(root / name))
        if n % 300 == 0:
            print(f"regions {n}/{len(todo)}", flush=True)
    cache.write_text(json.dumps({k: ([list(v[0]), v[1]] if v else None) for k, v in regions.items()}), encoding="utf-8")
    return regions


def decode_labels(processor, labels: torch.Tensor) -> list[str]:
    return processor.batch_decode(torch.where(labels == -100, processor.tokenizer.pad_token_id, labels), skip_special_tokens=True)


@torch.inference_mode()
def evaluate(model, loader, processor, device) -> dict:
    model.eval()
    exact = distance = chars = total = 0
    for batch in loader:
        pixels = batch["pixel_values"].to(device)  # B,N_ORI,3,H,W
        b = pixels.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(pixels.flatten(0, 1), max_new_tokens=MAX_LEN, num_beams=4, return_dict_in_generate=True, output_scores=True)
        texts = processor.batch_decode(out.sequences, skip_special_tokens=True)
        pick = out.sequences_scores.float().view(b, N_ORI).argmax(dim=1).tolist()
        for i, want in enumerate(decode_labels(processor, batch["labels"])):
            got, want = normalize_compare(texts[N_ORI * i + pick[i]]), normalize_compare(want)
            exact += got == want
            distance += levenshtein(got, want)
            chars += len(want)
            total += 1
    return {"exact_pair": exact / total, "cer": distance / max(chars, 1)}


def select_orientation(model, pixels: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per sample, the candidate (one of the four rotations) on which the current model has the lower loss."""
    b = pixels.shape[0]
    flat = labels.repeat_interleave(N_ORI, dim=0)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(pixel_values=pixels.flatten(0, 1), labels=flat).logits
    loss = F.cross_entropy(logits.float().transpose(1, 2), flat, ignore_index=-100, reduction="none").sum(dim=1).view(b, N_ORI)
    model.train()
    return pixels[torch.arange(b), loss.argmin(dim=1)]


def draw(history: list[dict], out: Path) -> None:
    epochs = [h["epoch"] for h in history]
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    top.plot(epochs, [h["loss"] for h in history], marker="o", color="#4f46e5")
    top.set_ylabel("Training loss"); top.grid(alpha=0.25)
    bottom.plot(epochs, [h["cer"] * 100 for h in history], marker="o", color="#dc2626", label="Validation CER, %")
    bottom.plot(epochs, [h["exact_pair"] * 100 for h in history], marker="s", color="#16a34a", label="Validation exact pair, %")
    bottom.set(xlabel="Epoch", ylabel="%"); bottom.grid(alpha=0.25); bottom.legend()
    figure.tight_layout(); figure.savefig(out / "learning_curve.png", dpi=140); plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--artifacts", type=Path, default=Path("/artifacts"))
    parser.add_argument("--model", default="microsoft/trocr-base-printed")
    parser.add_argument("--run-name", default="trocr", help="sub-directory of the artifacts for weights and reports")
    parser.add_argument("--join-dots", action="store_true", help="feed the dot-joined binary image (as the EasyOCR service does) instead of grey levels")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--epoch-samples", type=int, default=800, help="training photos drawn per epoch")
    parser.add_argument("--valid-images", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--patience", type=int, default=8, help="epochs without validation CER improvement before stopping")
    parser.add_argument("--min-delta", type=float, default=0.002, help="minimum CER decrease considered an improvement")
    parser.add_argument("--evaluate-test", action="store_true", help="one final evaluation of the saved best model on the test split")
    args = parser.parse_args()
    random.seed(SEED); torch.manual_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is unavailable: start the container with --gpus all")

    labels = pd.read_csv(args.artifacts / "labels.csv", dtype=str).fillna("")
    source = json.loads((args.artifacts / "label_source.json").read_text(encoding="utf-8"))
    if source.get("kind") != "authoritative_filename_metadata":
        raise RuntimeError("Expected authoritative filename labels")
    out = args.artifacts / args.run_name
    imaging.JOIN_DOTS = args.join_dots
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    named = parse_names(args.data)
    test_files = set(labels.loc[labels.split == "test", "file"])
    is_test = named.file.isin(test_files)
    pair = named.heat + "|" + named.sheet
    regions = load_regions(args.data, list(named.file), out / "regions_deskew.json")

    if args.evaluate_test:
        processor = TrOCRProcessor.from_pretrained(out / "best", use_fast=False)
        model = VisionEncoderDecoderModel.from_pretrained(out / "best").to(device)
        test = named[is_test].reset_index(drop=True)
        loader = DataLoader(MarkingDataset(test, args.data, processor, False, regions), batch_size=args.batch_size, collate_fn=collate, num_workers=WORKERS)
        result = evaluate(model, loader, processor, device) | {"images": len(test)}
        (out / "test_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
        return

    pool = named[~is_test & ~pair.isin(set(pair[is_test]))].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    heats = pool.groupby("heat")["format"].first()
    held: set[str] = set()
    for _fmt, group in heats.groupby(heats):  # ~12 % of the heats of every format are held out for validation
        names = sorted(group.index)
        rng.shuffle(names)
        held.update(names[: max(1, round(0.12 * len(names)))])
    valid_rows = pool[pool.heat.isin(held)].sample(frac=1, random_state=SEED).head(args.valid_images)
    train_rows = pool[~pool.heat.isin(held)].reset_index(drop=True)
    print(json.dumps({"train": len(train_rows), "train_heats": train_rows.heat.nunique(), "valid": len(valid_rows), "valid_heats": valid_rows.heat.nunique(),
                      "train_formats": train_rows["format"].value_counts().to_dict(), "valid_formats": valid_rows["format"].value_counts().to_dict()}), flush=True)

    # The TrOCR checkpoint uses a SentencePiece tokenizer; keeping the slow
    # implementation avoids the optional Tiktoken conversion path.
    processor = TrOCRProcessor.from_pretrained(args.model, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(args.model)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.to(device)

    steps_per_epoch = max(1, args.epoch_samples // args.batch_size)
    train_loader = DataLoader(MarkingDataset(train_rows, args.data, processor, True, regions),
                              batch_sampler=DiverseBatches(train_rows, args.batch_size, steps_per_epoch, SEED), collate_fn=collate, num_workers=WORKERS)
    valid_loader = DataLoader(MarkingDataset(valid_rows, args.data, processor, False, regions), batch_size=args.batch_size, collate_fn=collate, num_workers=WORKERS)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    total_steps = args.epochs * steps_per_epoch
    warmup = max(1, int(0.05 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))

    best, stale, history = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        model.train()
        losses = []
        for batch in train_loader:
            labels_t = batch["labels"].to(device)
            pixels = select_orientation(model, batch["pixel_values"].to(device), labels_t)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(pixel_values=pixels, labels=labels_t).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            losses.append(float(loss.detach().cpu()))
        metrics = evaluate(model, valid_loader, processor, device)
        history.append({"epoch": epoch, "loss": round(sum(losses) / len(losses), 4), "exact_pair": round(metrics["exact_pair"], 4),
                        "cer": round(metrics["cer"], 4), "sec": round(time.time() - started)})
        if metrics["cer"] < best - args.min_delta:
            best, stale = metrics["cer"], 0
            model.save_pretrained(out / "best"); processor.save_pretrained(out / "best")
            history[-1]["best"] = True
        else:
            stale += 1
        print(json.dumps(history[-1]), flush=True)
        draw(history, out)
        (out / "training_report.json").write_text(json.dumps({
            "model": args.model, "device": torch.cuda.get_device_name(), "labels": source, "train": len(train_rows), "validation": len(valid_rows),
            "epoch_samples": args.epoch_samples, "history": history, "best_cer": best,
            "early_stopping": {"monitor": "validation CER", "patience": args.patience, "min_delta": args.min_delta, "stopped_after": epoch},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        if stale >= args.patience:
            print(json.dumps({"early_stop": True, "epoch": epoch, "best_cer": best}), flush=True)
            break


if __name__ == "__main__":
    main()
