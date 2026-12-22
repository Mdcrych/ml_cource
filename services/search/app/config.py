from __future__ import annotations

import os
from pathlib import Path

SEED = 2026
SPLIT_RATIOS = (0.6, 0.2, 0.2)  # dev / val / test
MIN_TEST_GROUPS = 80
MIN_TEST_HIT5 = 0.80  # ТЗ: доля групп с правильным ответом в топ-5
TOP_K = 5
MAX_QUERY_LEN = 2000
MIN_SCORE = 0.15  # below this a candidate shares no informative text with the query

SHEETS = ("НГП", "ОБС, НКТ")
QUERY_COLUMN = "Полное наименование МТР"
REPLACEMENT_COLUMN = "Замены"

# ------------------------------------------------------------------ neural ranking (RRF)
# weights live in the weights volume (fetch-weights downloads them once)
BI_DIR = "bi-encoder"  # intfloat/multilingual-e5-small, passage/query vectors
CROSS_DIR = "cross-encoder"  # BAAI/bge-reranker-base, re-orders the fused pool
BI_HF_REPO = "intfloat/multilingual-e5-small"
CROSS_HF_REPO = "BAAI/bge-reranker-base"
BI_BATCH = 32
BI_MAX_LENGTH = 256
CROSS_BATCH = 16  # wider batch than 8: CPU inference is throughput-bound
CROSS_MAX_LENGTH = 256
CROSS_POOL = 20  # how many RRF candidates reach the cross-encoder
CROSS_TEXT_LIMIT = 220  # header of the name for the cross-encoder (0 — full text)
RRF_K = 60  # standard RRF damping constant
RRF_SOURCES = ("bm25", "tfidf", "bi", "rerank", "specs")  # rankings being fused
RRF_SPECS_WEIGHT = 2.0  # doubled vote of the specs source (see RrfEngine)
GRADE_PENALTY = 0.45  # damping of candidates whose known grade differs from the query grade
QUANTIZE = True  # int8 dynamic quantization of linear layers on CPU


def data_dir() -> Path:
    """Read-only volume with the source workbooks."""
    return Path(os.getenv("DATA_DIR", "/data"))


def weights_dir() -> Path:
    """Read-only volume with the neural model weights (see `fetch-weights`)."""
    return Path(os.getenv("WEIGHTS_DIR", "/weights"))


def artifacts_dir() -> Path:
    """Writable volume: catalog, split, index, reports, saved decisions."""
    return Path(os.getenv("ARTIFACTS_DIR", "/artifacts"))


def image_version() -> str:
    return os.getenv("IMAGE_VERSION", "dev")
