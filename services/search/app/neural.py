"""Neural models of the search: bi-encoder (query/catalogue vectors) and cross-encoder (reranking).

Both load offline from the weights directory (see `fetch-weights`). Their absence is a
working situation: the service falls back to the lexical method (see load_searcher).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from . import config


class WeightsMissing(RuntimeError):
    """The model weights are not downloaded: execute `fetch-weights` (see the installation guide)."""


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _quantize_if_cpu(model: torch.nn.Module) -> torch.nn.Module:
    """Dynamic int8-quantization of linear layers: faster inference on CPU."""
    if _device() != "cpu" or not config.QUANTIZE:
        return model
    return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


def _check_weights(path: Path) -> Path:
    if not path.exists() or not any(path.glob("*.safetensors")) and not any(path.glob("*.bin")):
        raise WeightsMissing(f"Модель не найдена в {path}: выполните `fetch-weights`")
    return path


class BiEncoder:
    """E5-style bi-encoder: one vector per text, query-catalogue score = cosine.

    The catalogue is encoded once at `build-index` (the matrix is saved in the index),
    only the query is encoded in the service (~tens of ms).
    """

    def __init__(self) -> None:
        path = _check_weights(config.weights_dir() / config.BI_DIR)
        self.path = str(path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModel.from_pretrained(self.path).eval().to(_device())
        if _device() == "cpu":
            self.model = _quantize_if_cpu(self.model)

    def _embed(self, texts: list[str], prefix: str) -> np.ndarray:
        parts = []
        with torch.inference_mode():
            for start in range(0, len(texts), config.BI_BATCH):
                batch = self.tokenizer(
                    [prefix + t for t in texts[start : start + config.BI_BATCH]],
                    padding=True,
                    truncation=True,
                    max_length=config.BI_MAX_LENGTH,
                    return_tensors="pt",
                ).to(_device())
                hidden = self.model(**batch).last_hidden_state  # E5: mean pooling by the mask
                mask = batch["attention_mask"].unsqueeze(-1).float()
                emb = (hidden * mask).sum(1) / mask.sum(1)
                parts.append(torch.nn.functional.normalize(emb, p=2, dim=1).cpu().numpy())
        return np.vstack(parts)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "passage: ")

    def score_query(self, normalized_query: str, doc_matrix: np.ndarray) -> np.ndarray:
        query = self._embed([normalized_query], "query: ")
        return doc_matrix @ query[0]


class CrossEncoder:
    """bge-reranker-style cross-encoder: relevance logit for a (query, text) pair.

    Slower than the bi-encoder, but sees both texts together: distinguishes «K48 vs K52»
    and coating details, which lexical similarity does not catch.
    """

    def __init__(self) -> None:
        path = _check_weights(config.weights_dir() / config.CROSS_DIR)
        self.path = str(path)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.path).eval().to(_device())
        if _device() == "cpu":
            self.model = _quantize_if_cpu(self.model)

    def score_pairs(self, query: str, texts: list[str]) -> np.ndarray:
        """sigmoid(logit) for each (query, text): the larger, the more relevant the text."""
        parts = []
        with torch.inference_mode():
            for start in range(0, len(texts), config.CROSS_BATCH):
                chunk = texts[start : start + config.CROSS_BATCH]
                batch = self.tokenizer(
                    [query] * len(chunk),
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=config.CROSS_MAX_LENGTH,
                    return_tensors="pt",
                ).to(_device())
                logits = self.model(**batch).logits.view(-1).float()
                parts.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(parts) if parts else np.empty(0)


__all__ = ["BiEncoder", "CrossEncoder", "WeightsMissing"]
