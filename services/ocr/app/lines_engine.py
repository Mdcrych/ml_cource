"""Two-stage reader: text rows from classical image processing, text from a fine-tuned TrOCR.

Stage 1 finds the marking region, deskews it and cuts text rows / tokens (app.rows).
Stage 2 reads every piece in both directions (0 and 180 degrees) and the field rules
(app.rules) pick heat and sheet from the text.  No list of known heats or sheets is used:
the answer is whatever the model reads.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config, imaging
from .engine import Line, Result, WeightsMissing
from .rows import grown_region, line_crop, segment
from .rules import extract_fields

LONG_SIDE = 1000
MAX_LEN = 32


class _SharedProjection(torch.nn.Module):
    """Cross-attention keys/values of one picture are the same for every candidate text.

    The scorer feeds the encoder output expanded over the candidates (stride 0 in the batch
    dimension); the projection is then computed once and expanded again."""

    def __init__(self, layer) -> None:
        super().__init__()
        self.layer = layer

    def forward(self, x):
        if x.dim() == 3 and x.shape[0] > 1 and x.stride(0) == 0:
            return self.layer(x[:1]).expand(x.shape[0], -1, -1)
        return self.layer(x)


class LinesReader:
    def __init__(self, weights: Path) -> None:
        folder = weights / config.LINES_MODEL
        missing = [n for n in ("config.json", "model.safetensors") if not (folder / n).exists()]
        if missing:
            raise WeightsMissing(f"Не найдены файлы модели чтения строк ({', '.join(missing)}) в {folder}")
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = TrOCRProcessor.from_pretrained(folder, use_fast=False)
        self.model = VisionEncoderDecoderModel.from_pretrained(folder).to(self.device).eval()
        for block in self.model.decoder.model.decoder.layers:
            block.encoder_attn.k_proj = _SharedProjection(block.encoder_attn.k_proj)
            block.encoder_attn.v_proj = _SharedProjection(block.encoder_attn.v_proj)
        split = folder / "split.json"  # photos of the held-out test split (offered by the UI)
        self.test_files: list[str] = json.loads(split.read_text(encoding="utf-8")).get("test_files", []) if split.exists() else []

    # ------------------------------------------------------------------ model helpers
    def tokenize(self, texts: list[str]):
        tok = self.processor.tokenizer
        ids = tok(texts, padding="longest", max_length=MAX_LEN, truncation=True, return_tensors="pt").input_ids  # causal decoder: padding does not change scores
        return self.torch.where(ids == tok.pad_token_id, self.torch.full_like(ids, -100), ids).to(self.device)

    def pixels(self, crops: list[np.ndarray], both: bool = True):
        """Both reading directions of every crop: [2 * crops, 3, H, W], upright first (both=False: only upright)."""
        from PIL import Image

        images = []
        for crop in crops:
            image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            images += [image, image.rotate(180)] if both else [image]
        return self.processor(images=images, return_tensors="pt").pixel_values

    def read_free(self, pixels, batch: int = 32, beams: int = 3) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        with self.torch.inference_mode():
            for start in range(0, pixels.shape[0], batch):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                    generated = self.model.generate(
                        pixels[start:start + batch].to(self.device), max_new_tokens=MAX_LEN, num_beams=beams,
                        return_dict_in_generate=True, output_scores=True,
                    )
                texts = self.processor.batch_decode(generated.sequences, skip_special_tokens=True)
                if getattr(generated, "sequences_scores", None) is not None:
                    scores = generated.sequences_scores.float().tolist()
                else:  # greedy decoding has no sequence score: mean log-probability of the generated tokens
                    logp = torch.stack([torch.log_softmax(step.float(), dim=-1) for step in generated.scores], dim=1)
                    tokens = generated.sequences[:, -logp.shape[1]:]
                    chosen = logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
                    mask = (tokens != self.processor.tokenizer.pad_token_id).float()
                    scores = ((chosen * mask).sum(1) / mask.sum(1).clamp(min=1)).tolist()
                out += list(zip(texts, scores))
        return out

    def encode(self, pixels):
        with self.torch.inference_mode():
            return self.model.encoder(pixel_values=pixels.to(self.device)).last_hidden_state

    def score(self, hidden, labels, chunk: int = 128):
        """Mean token log-probability of every text in `labels` for every picture: [pictures, texts]."""
        torch = self.torch
        scores = torch.zeros(hidden.shape[0], labels.shape[0])
        with torch.inference_mode():
            for start in range(0, labels.shape[0], chunk):
                lab = labels[start:start + chunk]
                mask = lab != -100
                for i in range(hidden.shape[0]):
                    enc = hidden[i:i + 1].expand(lab.shape[0], -1, -1)
                    logits = self.model(encoder_outputs=(enc,), labels=lab).logits.float()
                    logp = torch.log_softmax(logits, dim=-1)
                    token = logp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
                    scores[i, start:start + chunk] = (token.sum(1) / mask.sum(1)).cpu()
        return scores


def find_rows(image: np.ndarray, params: imaging.Params, rank: int = 0):
    """Marking region -> deskewed block -> text rows and tokens.

    Returns (grey block, crops, boxes [x0, x1, y0, y1] on the block, roles, region in the frame or None)."""
    region = None
    if params.crop:
        working, axis = imaging.crop_relative(image, params.crop), 0.0
        params.log.append("ручная обрезка")
        found = grown_region(working)
        if found and params.angle is None:
            axis = found[1]
    else:
        found = grown_region(image, rank)
        detected = params.region_model(image) if params.region_model is not None else None
        if detected:  # the detector's frame; the angle comes from the usual estimate inside it
            x0, y0, x1, y1 = detected
            inner = grown_region(image[y0:y1, x0:x1])
            found = ((x0, y0, x1, y1), inner[1] if inner else 0.0)
        if found:
            (x0, y0, x1, y1), axis = found
            region = (x0, y0, x1, y1)
            working = image[y0:y1, x0:x1]
            params.log.append(f"авто-область {x0},{y0},{x1},{y1}")
        else:
            working, axis = image, 0.0
            params.log.append("область маркировки не найдена: используется всё изображение")
    if params.angle is not None:
        axis = params.angle
    params.used = axis % 360
    block = imaging.rotate(working, axis % 360)
    if params.rotator is not None:  # the rotation model corrects what is left: a 180-degree turn, a residual angle
        theta = params.rotator(imaging.enhance(block, LONG_SIDE, join=False))
        block = imaging.rotate(block, -theta)
        params.used = (axis - theta) % 360
        params.log.append(f"модель поворота: {theta:.1f}°")
    joined = imaging.enhance(block, LONG_SIDE, join=True)
    grey = imaging.enhance(block, LONG_SIDE, join=False)
    crops, boxes, roles = [], [], []
    for role, found_boxes in (("row", segment(joined)), ("tok", segment(joined, tokens=True))):
        for box in found_boxes:
            piece = line_crop(grey, box)
            if piece is not None:
                crops.append(piece)
                boxes.append(box)
                roles.append(role)
    return grey, crops, boxes, roles, region


def _overlay(grey: np.ndarray, boxes: list[list[int]], roles: list[str]) -> np.ndarray:
    out = grey.copy()
    for (x0, x1, y0, y1), role in zip(boxes, roles):
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 0, 220) if role == "row" else (220, 120, 0), 2)
    return out


def _box(box: list[int]) -> list[list[int]]:
    x0, x1, y0, y1 = box
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def recognize_lines(reader: LinesReader, image: np.ndarray, params: imaging.Params) -> Result:
    started = time.perf_counter()
    grey, crops, boxes, roles, _ = find_rows(image, params)
    prepared = _overlay(grey, boxes, roles)
    if not crops:
        return Result([], extract_fields([]), prepared, "lines", ["lines"], params, time.perf_counter() - started)
    reads = reader.read_free(reader.pixels(crops))
    lines = []
    for k, box in enumerate(boxes):
        (t0, s0), (t1, s1) = reads[2 * k], reads[2 * k + 1]
        text, score = (t0, s0) if s0 >= s1 else (t1, s1)
        lines.append(Line(text, float(np.exp(score)), _box(box)))
    fields = extract_fields([l.text for l in lines])
    return Result(lines, fields, prepared, "lines", ["lines"], params, time.perf_counter() - started)
