"""Stage 2: fine-tune a line recogniser on automatically labelled lines and evaluate end to end.

Photo -> dense region -> deskew -> rows (lines.py) -> TrOCR reads every row in both reading
directions -> the better direction (beam score) of each row is kept -> app.rules extracts
heat and sheet.  Training pairs (row crop -> exact text) come from matching the rows to the
file-name label (self-training): round 0 uses the pretrained model as the matcher, later
rounds use the fine-tuned one.  Test photos are never used for matching or training.

    python line_train.py --data D --artifacts A --rounds 2
    python line_train.py --data D --artifacts A --evaluate-test
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from app.metrics import levenshtein
from app.rules import extract_fields, normalize_compare
from lines import printed_sheet, similarity
from train import SEED, parse_names

WORKERS = int(os.environ.get("OCR_WORKERS", "4"))
MAX_LEN = 32


def split_photos(named: pd.DataFrame, labels: pd.DataFrame, valid_images: int):
    """Same protocol as train.py: test photos out, ~12 % of the heats (per format) held out for validation."""
    test_files = set(labels.loc[labels.split == "test", "file"])
    is_test = named.file.isin(test_files)
    pair = named.heat + "|" + named.sheet
    pool = named[~is_test & ~pair.isin(set(pair[is_test]))].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    heats = pool.groupby("heat")["format"].first()
    held: set[str] = set()
    for _fmt, group in heats.groupby(heats):
        names = sorted(group.index)
        rng.shuffle(names)
        held.update(names[: max(1, round(0.12 * len(names)))])
    valid = pool[pool.heat.isin(held)].sample(frac=1, random_state=SEED).head(valid_images)
    return pool[~pool.heat.isin(held)].reset_index(drop=True), valid.reset_index(drop=True), named[is_test].reset_index(drop=True)


class Crops(Dataset):
    """Row crops, optionally with a target text; every item is (crop, 180-degree crop)."""

    def __init__(self, items: list[dict], root: Path, processor, augment: bool) -> None:
        self.items, self.root, self.processor, self.augment = items, root, processor, augment

    def __len__(self) -> int:
        return len(self.items)

    def _image(self, item: dict) -> Image.Image:
        image = Image.open(self.root / item["crop"]).convert("RGB")
        if item.get("flip"):
            image = image.rotate(180)
        if self.augment:
            image = image.rotate(random.uniform(-2.5, 2.5), expand=True, resample=Image.BICUBIC, fillcolor=(128, 128, 128))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.7, 1.5))
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.25))
            w, h = image.size
            image = image.resize((max(16, int(w * random.uniform(0.85, 1.15))), h))
        return image

    def __getitem__(self, i: int) -> dict:
        item = self.items[i]
        pixels = self.processor(images=self._image(item), return_tensors="pt").pixel_values[0]
        if "text" not in item:
            return {"pixel_values": pixels}
        ids = self.processor.tokenizer(item["text"], padding="max_length", max_length=MAX_LEN, truncation=True).input_ids
        labels = torch.tensor([t if t != self.processor.tokenizer.pad_token_id else -100 for t in ids])
        return {"pixel_values": pixels, "labels": labels}


def collate(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


@torch.inference_mode()
def read_rows(model, processor, device, root: Path, crops: list[str], batch: int = 48) -> list[tuple[str, float, str, float]]:
    """For each crop: (text, score) for the upright reading and for the 180-degree one."""
    items = [{"crop": c, "flip": f} for c in crops for f in (0, 1)]
    loader = DataLoader(Crops(items, root, processor, False), batch_size=batch, collate_fn=collate, num_workers=WORKERS)
    model.eval()
    texts, scores = [], []
    for b in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(b["pixel_values"].to(device), max_new_tokens=MAX_LEN, num_beams=3, return_dict_in_generate=True, output_scores=True)
        texts += processor.batch_decode(out.sequences, skip_special_tokens=True)
        scores += out.sequences_scores.float().tolist()
    return [(texts[2 * i], scores[2 * i], texts[2 * i + 1], scores[2 * i + 1]) for i in range(len(crops))]


def photo_lines(entry: dict, readings: dict[str, tuple]) -> list[tuple[str, float]]:
    """Per row the reading direction with the better beam score."""
    rows = []
    for line in entry["lines"]:
        t0, s0, t1, s1 = readings[line["crop"]]
        rows.append((t0, s0) if s0 >= s1 else (t1, s1))
    return rows


def end_to_end(model, processor, device, root: Path, index: dict, photos: pd.DataFrame, preds: list | None = None) -> dict:
    crops = [l["crop"] for f in photos.file if f in index for l in index[f]["lines"]]
    readings = dict(zip(crops, read_rows(model, processor, device, root, crops))) if crops else {}
    stats: dict[str, list] = {}
    for row in photos.itertuples():
        entry = index.get(row.file, {"lines": []})
        texts = [t for t, _ in photo_lines(entry, readings)]
        fields = extract_fields(texts)
        if preds is not None:
            preds.append({"file": row.file, "format": row.format, "heat": fields.heat or "", "sheet": fields.sheet or "", "truth_heat": row.heat, "truth_sheet": row.sheet, "rows": " || ".join(texts)})
        got = normalize_compare(f"{fields.heat or ''}|{fields.sheet or ''}")
        want = normalize_compare(f"{row.heat}|{row.sheet}")
        for key in ("all", row.format):
            stats.setdefault(key, []).append((got == want, levenshtein(got, want), len(want), (fields.heat or "") == row.heat, (fields.sheet or "") == row.sheet))
    out = {}
    for key, rows in stats.items():
        n = len(rows)
        out[key] = {"n": n, "exact_pair": round(sum(r[0] for r in rows) / n, 4), "cer": round(sum(r[1] for r in rows) / sum(r[2] for r in rows), 4),
                    "heat_acc": round(sum(r[3] for r in rows) / n, 4), "sheet_acc": round(sum(r[4] for r in rows) / n, 4)}
    return out


def build_pairs(model, processor, device, root, index, photos: pd.DataFrame, threshold: float, formats: set[str]) -> list[dict]:
    """Match crops to the label.

    Format A: text rows; heat "2023-В203518" and the printed sheet "19030-2000" are looked for
    in the rows.  Formats B/C: separate tokens; the heat is matched by its printed part
    ("Z32241", the year is not printed next to it) and the 1-2 digit sheet must match exactly.
    """
    def wanted(row):
        return "tok" if row.format in ("B", "C") else "row"

    crops = sorted({l["crop"] for r in photos.itertuples() if r.format in formats and r.file in index
                    for l in index[r.file]["lines"] if l.get("role", "row") == wanted(r)})
    readings = dict(zip(crops, read_rows(model, processor, device, root, crops)))
    pairs = []
    for row in photos.itertuples():
        if row.format not in formats or row.file not in index:
            continue
        bc = row.format in ("B", "C")
        lines = [l for l in index[row.file]["lines"] if l.get("role", "row") == wanted(row)]
        key_heat = row.heat.split("-", 1)[1] if bc else row.heat      # what is actually printed
        targets = [("heat", row.heat, key_heat), ("sheet", row.sheet if bc else printed_sheet(row.sheet), row.sheet if bc else printed_sheet(row.sheet))]
        for kind, text, key in targets:
            best, pick = 0.0, None
            for line in lines:
                t0, s0, t1, s1 = readings[line["crop"]]
                for flip, read_text, score_read in ((0, t0, s0), (1, t1, s1)):
                    sim = similarity(key, read_text)
                    if bc and kind == "sheet":   # 1-2 digits: only the digits are compared (the crop may include dots or frame)
                        digits = "".join(ch for ch in read_text if ch.isdigit())
                        sim = 2.0 + 0.01 * score_read if digits == key else 0.0   # exact match; ties broken by the reader's confidence (score_read <= 0)
                    if sim > best:
                        best, pick = sim, {"crop": line["crop"], "flip": flip, "text": text, "sim": round(min(sim, 1.0), 3), "heat": row.heat, "format": row.format, "kind": kind}
            need = 1.5 if (bc and kind == "sheet") else (max(threshold, 0.7) if bc else threshold)
            if pick and best >= need:
                pairs.append(pick)
    return pairs


def cap_pairs(pairs: list[dict], cap: int, seed: int) -> list[dict]:
    """At most `cap` randomly chosen pairs per distinct target text: rows of frequent heats/sheets
    would otherwise let the decoder memorise the strings instead of reading them."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = {}
    for pair in pairs:
        groups.setdefault(pair["text"], []).append(pair)
    kept = []
    for items in groups.values():
        rng.shuffle(items)
        kept += items[:cap]
    return kept


def draw(history: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    x = list(range(1, len(history) + 1))
    a.plot(x, [h["loss"] for h in history], marker="o", color="#4f46e5"); a.set_ylabel("Training loss"); a.grid(alpha=0.25)
    b.plot(x, [h["cer_A"] * 100 for h in history], marker="o", color="#dc2626", label="Validation CER, format A, %")
    b.plot(x, [h["exact_A"] * 100 for h in history], marker="s", color="#16a34a", label="Validation exact pair, format A, %")
    b.set(xlabel="Epoch (all rounds)", ylabel="%"); b.grid(alpha=0.25); b.legend()
    fig.tight_layout(); fig.savefig(out / "learning_curve.png", dpi=140); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("/data"))
    parser.add_argument("--artifacts", type=Path, default=Path("/artifacts"))
    parser.add_argument("--model", default="microsoft/trocr-base-printed")
    parser.add_argument("--run-name", default="lines")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=12, help="epochs per round")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--threshold", type=float, nargs="+", default=[0.6, 0.7, 0.75], help="matching threshold per round")
    parser.add_argument("--formats", default="ABC", help="formats used for training pairs, e.g. A or ABC")
    parser.add_argument("--valid-images", type=int, default=240)
    parser.add_argument("--cap", type=int, default=3, help="max training pairs per distinct target text")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    random.seed(SEED); torch.manual_seed(SEED)
    device = torch.device("cuda")
    root = args.artifacts / "lines" / "crops"
    index = json.loads((args.artifacts / "lines" / "index.json").read_text(encoding="utf-8"))
    labels = pd.read_csv(args.artifacts / "labels.csv", dtype=str).fillna("")
    named = parse_names(args.data)
    named = named[named.file.isin(index)].reset_index(drop=True)
    train_photos, valid_photos, test_photos = split_photos(named, labels, args.valid_images)
    out = args.artifacts / args.run_name
    out.mkdir(parents=True, exist_ok=True)

    if args.evaluate_test:
        processor = TrOCRProcessor.from_pretrained(out / "best", use_fast=False)
        model = VisionEncoderDecoderModel.from_pretrained(out / "best").to(device)
        test_preds: list = []
        result = end_to_end(model, processor, device, root, index, test_photos, test_preds)
        pd.DataFrame(test_preds).to_csv(out / "preds_test.csv", index=False, encoding="utf-8-sig")
        (out / "test_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
        return

    processor = TrOCRProcessor.from_pretrained(args.model, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(args.model)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.to(device)
    formats = set(args.formats)
    print(json.dumps({"train_photos": len(train_photos), "valid_photos": len(valid_photos), "test_photos": len(test_photos)}), flush=True)

    history, best = [], float("inf")
    base = end_to_end(model, processor, device, root, index, valid_photos)
    print(json.dumps({"round": 0, "pretrained_valid": base}), flush=True)
    for rnd in range(args.rounds):
        threshold = args.threshold[min(rnd, len(args.threshold) - 1)]
        pairs = cap_pairs(build_pairs(model, processor, device, root, index, train_photos, threshold, formats), args.cap, SEED + rnd)
        (out / f"pairs_round{rnd}.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
        kinds = pd.Series([f'{p["format"]}-{p["kind"]}' for p in pairs]).value_counts().to_dict()
        print(json.dumps({"round": rnd, "threshold": threshold, "pairs": len(pairs), "kinds": kinds}), flush=True)
        if len(pairs) < 50:
            print("too few pairs, stopping", flush=True)
            break
        loader = DataLoader(Crops(pairs, root, processor, True), batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=WORKERS)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate / (1 + rnd), weight_decay=0.01)
        for epoch in range(1, args.epochs + 1):
            started = time.time()
            model.train()
            losses = []
            for b in loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(pixel_values=b["pixel_values"].to(device), labels=b["labels"].to(device)).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            valid_preds: list = []
            metrics = end_to_end(model, processor, device, root, index, valid_photos, valid_preds)
            a = metrics.get("A", {"cer": 1.0, "exact_pair": 0.0})
            row = {"round": rnd, "epoch": epoch, "loss": round(sum(losses) / len(losses), 4), "cer_A": a["cer"], "exact_A": a["exact_pair"],
                   "cer_all": metrics["all"]["cer"], "exact_all": metrics["all"]["exact_pair"], "sec": round(time.time() - started), "metrics": metrics}
            select = metrics["all"] if len(formats) > 1 else a   # all formats are trained: select on all of them
            if select["cer"] < best:
                best = select["cer"]
                model.save_pretrained(out / "best"); processor.save_pretrained(out / "best")
                pd.DataFrame(valid_preds).to_csv(out / "preds_valid.csv", index=False, encoding="utf-8-sig")
                row["best"] = True
            history.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "metrics"}), flush=True)
            try:
                draw(history, out)
            except OSError as error:  # a viewer may hold the PNG open on Windows
                print(f"plot skipped: {error}", flush=True)
            (out / "training_report.json").write_text(json.dumps({"model": args.model, "formats": args.formats, "history": history, "best_cer_A": best}, ensure_ascii=False, indent=2), encoding="utf-8")
        # the next round re-matches rows with the best model so far
        if (out / "best").exists():
            model = VisionEncoderDecoderModel.from_pretrained(out / "best").to(device)


if __name__ == "__main__":
    main()
