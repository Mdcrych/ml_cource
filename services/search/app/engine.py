"""Search methods over the fixed catalogue: lexical (TF-IDF, BM25, RapidFuzz) and neural
(bi-encoder + cross-encoder) combined by reciprocal rank fusion (RRF)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from rapidfuzz import fuzz, process
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2_normalize

from . import config
from .text import UNKNOWN, compare_specs, extract_specs, normalize

log = logging.getLogger("nsearch")

METHODS = ("tfidf", "rapidfuzz", "tfidf_rerank", "bm25", "rrf", "rrf_cross")

# neural loading problems that do not break the service (fallback to the lexical method):
# no torch/transformers, no downloaded weights, damaged index files
_NEURAL_FALLBACK = (ImportError, ModuleNotFoundError, FileNotFoundError, OSError, RuntimeError)


class SearchError(Exception):
    """User-facing search problem (empty query, no catalogue...)."""


def validate_query(query: object) -> str:
    if not isinstance(query, str) or not query.strip():
        raise SearchError("Запрос пуст: введите описание нужной позиции")
    if len(query) > config.MAX_QUERY_LEN:
        raise SearchError(f"Запрос длиннее {config.MAX_QUERY_LEN} символов")
    return query


def load_catalog(artifacts: Path) -> list[dict]:
    path = artifacts / "catalog.json"
    if not path.exists():
        raise SearchError(
            "Каталог не найден. Выполните подготовку: `prepare` (см. руководство по установке)"
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SearchError(f"Ошибка чтения файла каталога {path.name}: {error}") from error


@dataclass
class Scored:
    index: int
    score: float


def _rank(scores: np.ndarray, ids: list[str], k: int) -> list[Scored]:
    # deterministic: higher score first, ties resolved by catalogue ID
    order = sorted(range(len(ids)), key=lambda i: (-round(float(scores[i]), 6), ids[i]))
    return [Scored(i, float(scores[i])) for i in order[:k]]


class TfidfEngine:
    name = "tfidf"

    def __init__(self, texts: list[str], ids: list[str], word_weight: float = 0.5) -> None:
        self.ids, self.word_weight = ids, word_weight
        self.word = TfidfVectorizer(
            analyzer="word", token_pattern=r"[^\s]+", ngram_range=(1, 2), sublinear_tf=True
        )
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.word.fit(texts)
        self.char.fit(texts)
        self.matrix = self._encode(texts)

    def _encode(self, texts: list[str]) -> sparse.csr_matrix:
        w = l2_normalize(self.word.transform(texts)) * np.sqrt(self.word_weight)
        c = l2_normalize(self.char.transform(texts)) * np.sqrt(1 - self.word_weight)
        return sparse.hstack([w, c]).tocsr()

    def with_weight(self, word_weight: float, texts: list[str]) -> TfidfEngine:
        self.word_weight = word_weight
        self.matrix = self._encode(texts)
        return self

    def scores(self, normalized_query: str, raw: str | None = None) -> np.ndarray:
        vector = self._encode([normalized_query])
        return np.asarray((self.matrix @ vector.T).todense()).ravel()

    def search(self, normalized_query: str, k: int, raw: str | None = None) -> list[Scored]:
        return _rank(self.scores(normalized_query, raw), self.ids, k)


class FuzzEngine:
    name = "rapidfuzz"

    def __init__(self, texts: list[str], ids: list[str]) -> None:
        self.texts, self.ids = texts, ids

    def scores(self, normalized_query: str, raw: str | None = None) -> np.ndarray:
        row = process.cdist([normalized_query], self.texts, scorer=fuzz.WRatio, workers=-1)
        return np.asarray(row[0], dtype=float) / 100.0

    def search(self, normalized_query: str, k: int, raw: str | None = None) -> list[Scored]:
        return _rank(self.scores(normalized_query, raw), self.ids, k)


class Bm25Engine:
    """BM25 over the tokens of the normalized text (exact sizes/grades weigh heavily)."""

    name = "bm25"

    def __init__(self, texts: list[str], ids: list[str]) -> None:
        from rank_bm25 import BM25Okapi

        self.texts, self.ids = texts, ids
        self.bm25 = BM25Okapi([t.split() for t in texts])

    def scores(self, normalized_query: str, raw: str | None = None) -> np.ndarray:
        tokens = normalized_query.split()
        return self.bm25.get_scores(tokens) if tokens else np.zeros(len(self.ids))

    def search(self, normalized_query: str, k: int, raw: str | None = None) -> list[Scored]:
        return _rank(self.scores(normalized_query, raw), self.ids, k)


class SpecsEngine:
    """Affinity of the query/position specifications: grade is more important than size.

    In inaccurate historical replacements, the grade was preserved in 95% of cases, while the
    size could deviate (see validation report) — therefore, this source guarantees
    that positions of the same grade with a nearby size will enter the pool, even
    if the textual similarity is mediocre.
    """

    name = "specs"

    def __init__(self, catalog: list[dict]) -> None:
        self.ids = [e["id"] for e in catalog]
        self.specs = [e["specs"] for e in catalog]

    def scores(self, normalized_query: str, raw: str | None = None) -> np.ndarray:
        q = extract_specs(raw if raw is not None else normalized_query)
        out = np.zeros(len(self.ids))
        for i, s in enumerate(self.specs):
            score = 0.0
            if UNKNOWN not in (q["steel"], s["steel"]) and q["steel"] == s["steel"]:
                score += 1.0  # grade — the main factor: exactly it is preserved in historical replacements
            if UNKNOWN not in (q["diameter"], s["diameter"]):
                # proximity of the diameter: 89х6 is closer to «89х8 К48» than 159x8 of the same grade
                score += 0.6 * (1.0 - min(1.0, abs(float(s["diameter"]) - float(q["diameter"])) / float(q["diameter"])))
            if UNKNOWN not in (q["wall"], s["wall"]):
                score += 0.25 * (1.0 - min(1.0, abs(float(s["wall"]) - float(q["wall"])) / float(q["wall"])))
            if UNKNOWN not in (q["coating"], s["coating"]) and q["coating"] == s["coating"]:
                score += 0.15
            out[i] = score
        return out

    def search(self, normalized_query: str, k: int, raw: str | None = None) -> list[Scored]:
        return _rank(self.scores(normalized_query, raw), self.ids, k)


class DenseScores:
    """Cosine of the query with the pre-computed catalogue matrix of the bi-encoder.

    Runtime wrapper only (the encoder model is not serialized): the matrix is stored
    in `dense_index.joblib`, the model is loaded from the weights directory.
    """

    name = "bi"

    def __init__(self, encoder, matrix: np.ndarray, ids: list[str]) -> None:
        self.encoder, self.matrix, self.ids = encoder, matrix, ids

    def scores(self, normalized_query: str, raw: str | None = None) -> np.ndarray:
        return self.encoder.score_query(normalized_query, self.matrix)

    def search(self, normalized_query: str, k: int, raw: str | None = None) -> list[Scored]:
        return _rank(self.scores(normalized_query, raw), self.ids, k)


class RrfEngine:
    """Reciprocal Rank Fusion of several rankings: candidate score = Σ w_s/(k + place).

    Scores of the sources are incomparable (BM25, cosine, fuzzy, learned) — only their orders
    are fused, which is exactly why RRF is used. The weight of a source amplifies its vote:
    `specs` gets a doubled vote because it alone implements the historical pattern
    «the grade is preserved — the size may deviate», which the textual quorum drowns out.

    When the query states a grade, candidates with a *different* known grade are damped
    (`grade_penalty`): textual quorum otherwise puts size-exact items of the wrong grade
    above same-grade items, which contradicts how historical replacements were made.
    """

    name = "rrf"

    def __init__(self, sources: dict[str, object], ids: list[str], k: int = config.RRF_K,
                 weights: dict[str, float] | None = None,
                 grade_penalty: float = config.GRADE_PENALTY,
                 catalog_specs: list[dict] | None = None) -> None:
        self.sources, self.ids, self.k = sources, ids, k
        self.weights = weights or {}
        self.grade_penalty = grade_penalty
        self.catalog_specs = catalog_specs or []

    def fusion(self, normalized_query: str, raw: str | None = None) -> np.ndarray:
        fused = np.zeros(len(self.ids))
        for name, engine in self.sources.items():
            scores = engine.scores(normalized_query, raw)
            order = np.argsort(-np.round(scores, 6), kind="stable")
            fused[order] += self.weights.get(name, 1.0) / (self.k + np.arange(len(order)) + 1)
        return fused

    def search(self, normalized_query: str, k: int, raw: str | None = None) -> list[Scored]:
        fused = self.fusion(normalized_query, raw)
        query_steel = extract_specs(raw if raw is not None else normalized_query)["steel"]
        if query_steel != UNKNOWN and self.grade_penalty < 1.0 and len(self.catalog_specs) == len(self.ids):
            factor = np.array([
                self.grade_penalty if s["steel"] not in (UNKNOWN, query_steel) else 1.0
                for s in self.catalog_specs
            ])
            fused = fused * factor
        # normalizing to the maximum consensus: the candidate's score is a share of the top
        # votes of all sources (0..1), not a similarity — so that the UI shows a comparable scale
        top_possible = sum(self.weights.get(name, 1.0) for name in self.sources) / (self.k + 1)
        return _rank(fused / top_possible, self.ids, k)


class CrossEngine:
    """The top of the pool (RRF or another engine) is re-ordered by the cross-encoder.

    The cross-encoder sees the header of the name (`text_limit` of the first characters):
    the long «tails» of the descriptions (length lists, test requirements) are the same for all
    positions and drown out the informative prefix with size/grade/standards.
    `score` = sigmoid of the relevance logit (0..1); it is not a probability of replaceability —
    the decision stays with the manager.
    """

    name = "rrf_cross"

    def __init__(self, pool_engine, cross, names: list[str], pool: int = config.CROSS_POOL,
                 text_limit: int = config.CROSS_TEXT_LIMIT) -> None:
        self.pool_engine, self.cross, self.names, self.pool = pool_engine, cross, names, pool
        self.text_limit, self.ids = text_limit, pool_engine.ids

    def _doc(self, index: int) -> str:
        name = self.names[index].replace("\n", " ")
        return name if self.text_limit <= 0 else name[: self.text_limit]

    def search(self, normalized_query: str, k: int, raw: str | None = None) -> list[Scored]:
        query = raw if raw is not None else normalized_query
        pool = self.pool_engine.search(normalized_query, self.pool, raw)
        if not pool:
            return []
        probs = self.cross.score_pairs(query, [self._doc(hit.index) for hit in pool])
        order = sorted(
            range(len(pool)),
            key=lambda j: (-round(float(probs[j]), 6), self.ids[pool[j].index]),
        )
        return [Scored(pool[j].index, float(probs[j])) for j in order[:k]]


class RerankEngine:
    """TF-IDF candidate pool re-ordered by the dev-trained CatBoost re-ranker.

    `score` stays the TF-IDF cosine (interpretable similarity); the ORDER is the model's.
    """

    name = "tfidf_rerank"

    def __init__(self, reranker, ids: list[str] | None = None) -> None:
        self.reranker = reranker
        self.ids = ids or []

    def scores(self, normalized_query: str, raw: str | None = None) -> np.ndarray:
        """Learned model score over the candidate pool; 0 outside the pool (tail of the ranking)."""
        from .rerank import POOL

        ranked = self.reranker.rank(raw if raw is not None else normalized_query, POOL)
        out = np.zeros(len(self.ids))
        for index, model_score, _cosine in ranked:
            out[index] = model_score
        return out

    def search(self, normalized_query: str, k: int, raw: str | None = None) -> list[Scored]:
        ranked = self.reranker.rank(raw if raw is not None else normalized_query, k)
        return [Scored(index, cosine) for index, _, cosine in ranked]


class Searcher:
    """The single search path used by the UI/API and by the evaluation command."""

    def __init__(self, catalog: list[dict], method: str, engine, min_score: float) -> None:
        self.catalog, self.method, self.engine, self.min_score = catalog, method, engine, min_score

    def search(self, query: str, k: int = config.TOP_K) -> dict:
        query = validate_query(query)
        normalized = normalize(query)
        if not normalized:
            raise SearchError("В запросе нет букв или цифр")
        q_specs = extract_specs(query)
        candidates = []
        for hit in self.engine.search(normalized, k, raw=query):
            if hit.score < self.min_score:
                continue
            entry = self.catalog[hit.index]
            candidates.append(
                {
                    "id": entry["id"],
                    "name": entry["name"],
                    "score": round(hit.score * 100, 1),  # similarity, not a probability
                    "specs": entry["specs"],
                    "comparison": compare_specs(q_specs, entry["specs"]),
                    "sources": entry["sources"],
                }
            )
        return {
            "query": query,
            "method": self.method,
            "query_specs": q_specs,
            "candidates": candidates,
            "message": None
            if candidates
            else "Кандидатов нет: в справочнике нет позиций с общим информативным текстом",
            "warning": (
                "Каждое предложение требует проверки менеджером; "
                "оценка сходства — не вероятность совместимости."
            ),
        }


def build_engines(catalog: list[dict]) -> dict:
    ids = [entry["id"] for entry in catalog]
    texts = [entry["normalized"] for entry in catalog]
    return {"tfidf": TfidfEngine(texts, ids), "rapidfuzz": FuzzEngine(texts, ids)}


def save_index(artifacts: Path, tfidf: TfidfEngine, config_data: dict) -> None:
    joblib.dump(tfidf, artifacts / "tfidf_index.joblib")
    (artifacts / "search_config.json").write_text(
        json.dumps(config_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _neural_searcher(
    artifacts: Path, method: str, cfg: dict, tfidf: TfidfEngine, catalog: list[dict]
) -> Searcher:
    """Neural searcher: RRF over BM25/TF-IDF/bi-encoder (+ trained re-ranker) and/or a
    cross-encoder pass over the pool — the exact composition is in `cfg["neural"]`."""
    from . import neural  # torch/transformers are imported only where they are truly needed

    ids = [entry["id"] for entry in catalog]
    names = [entry["name"] for entry in catalog]
    catalog_specs = [entry["specs"] for entry in catalog]
    neural_cfg = cfg.get("neural", {})
    source_names = neural_cfg.get("sources", config.RRF_SOURCES)
    engines: dict[str, object] = {
        "bm25": joblib.load(artifacts / "bm25_index.joblib"),
        "tfidf": tfidf,
        "bi": DenseScores(neural.BiEncoder(), joblib.load(artifacts / "dense_index.joblib")["matrix"], ids),
        "specs": SpecsEngine(catalog),
    }
    rerank_path = artifacts / "rerank_model.joblib"
    if "rerank" in source_names or neural_cfg.get("pool_engine") == "rerank":
        if not rerank_path.exists():
            raise FileNotFoundError("rerank_model.joblib не найден: сначала build-index")
        engines["rerank"] = RerankEngine(joblib.load(rerank_path), ids)
    if method == "rrf":
        sources = {name: engines[name] for name in source_names}
        return Searcher(catalog, method, RrfEngine(sources, ids, k=neural_cfg.get("rrf_k", config.RRF_K),
                                                   weights=neural_cfg.get("weights"),
                                                   catalog_specs=catalog_specs), 0.0)
    pool_engine = (
        engines["rerank"]
        if neural_cfg.get("pool_engine") == "rerank"
        else RrfEngine({name: engines[name] for name in source_names}, ids,
                       k=neural_cfg.get("rrf_k", config.RRF_K), weights=neural_cfg.get("weights"),
                       catalog_specs=catalog_specs)
    )
    cross = neural.CrossEncoder()
    return Searcher(
        catalog, method,
        CrossEngine(pool_engine, cross, names, pool=neural_cfg.get("cross_pool", config.CROSS_POOL),
                    text_limit=neural_cfg.get("text_limit", config.CROSS_TEXT_LIMIT)),
        0.0,
    )


def _lexical_fallback(artifacts: Path, tfidf: TfidfEngine, cfg: dict, catalog: list[dict], reason: str) -> Searcher:
    """Without weights the service stays usable: tfidf_rerank, and if it's absent — tfidf."""
    log.warning("Neural search is unavailable (%s) — fallback to the lexical method", reason)
    if (artifacts / "rerank_model.joblib").exists():
        try:
            engine = RerankEngine(joblib.load(artifacts / "rerank_model.joblib"), [entry["id"] for entry in catalog])
            return Searcher(catalog, "tfidf_rerank", engine, cfg.get("min_score", config.MIN_SCORE))
        except Exception as error:  # noqa: BLE001
            log.warning("rerank_model.joblib is damaged: %s", error)
    return Searcher(catalog, "tfidf", tfidf, cfg.get("min_score", config.MIN_SCORE))


def load_searcher(artifacts: Path) -> Searcher:
    """Load the prepared catalogue + selected index. Raises SearchError if not ready."""
    catalog = load_catalog(artifacts)
    cfg_path, index_path = artifacts / "search_config.json", artifacts / "tfidf_index.joblib"
    if not cfg_path.exists() or not index_path.exists():
        raise SearchError("Индекс не найден. Выполните `build-index` (см. руководство по установке)")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tfidf = joblib.load(index_path)
    except Exception as error:  # noqa: BLE001
        raise SearchError(f"Ошибка чтения индекса: {error}") from error
    ids = [entry["id"] for entry in catalog]
    if cfg["method"] == "tfidf":
        engine = tfidf
    elif cfg["method"] == "tfidf_rerank":
        try:
            engine = RerankEngine(joblib.load(artifacts / "rerank_model.joblib"), ids)
        except Exception as error:  # noqa: BLE001
            raise SearchError(f"Не найдена или повреждена модель ре-ранжирования: {error}") from error
    elif cfg["method"] in ("rrf", "rrf_cross"):
        try:
            return _neural_searcher(artifacts, cfg["method"], cfg, tfidf, catalog)
        except _NEURAL_FALLBACK as error:
            return _lexical_fallback(artifacts, tfidf, cfg, catalog, str(error))
    else:
        engine = FuzzEngine([e["normalized"] for e in catalog], ids)
    return Searcher(catalog, cfg["method"], engine, cfg.get("min_score", config.MIN_SCORE))
