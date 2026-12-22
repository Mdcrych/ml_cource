"""Second-stage re-ranker over TF-IDF candidates.

Trained on the *dev* groups only. Features combine text similarity with the
parameters from the specification (diameter, wall, steel, coating, pipe type)
and a learned «looks like a historical replacement» prior of the catalogue text.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from rapidfuzz import fuzz, process
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize as l2

from . import config
from .text import UNKNOWN, extract_specs, normalize

POOL = 100  # TF-IDF candidates passed to the re-ranker
NUMERIC = [
    "cos_word", "cos_char", "cos", "wratio", "tfidf_rank", "prior",
    "diam_diff", "diam_rel", "wall_diff", "wall_abs", "wall_rel", "steel_eq",
    "type_eq", "coat_eq", "has_ttt",
]  # fmt: skip
CATEGORICAL = ["steel_q", "steel_c", "type_q", "type_c", "coat_q", "coat_c"]
FEATURES = NUMERIC + CATEGORICAL

_TYPES = (
    ("бесшовн", "seamless"),
    ("электросвар", "welded"),
    ("обсадн", "casing"),
    ("нкт", "tubing"),
    ("насосно", "tubing"),
)


def pipe_type(normalized: str) -> str:
    for needle, label in _TYPES:
        if needle in normalized:
            return label
    return "other"


def _num(value: str) -> float:
    return float("nan") if value == UNKNOWN else float(value)


class Reranker:
    def __init__(self, catalog: list[dict], tfidf, depth: int = 6, iterations: int = 300) -> None:
        self.catalog, self.tfidf = catalog, tfidf
        self.ids = [e["id"] for e in catalog]
        self.texts = [e["normalized"] for e in catalog]
        specs = [e["specs"] for e in catalog]
        self.c_diam = np.array([_num(s["diameter"]) for s in specs])
        self.c_wall = np.array([_num(s["wall"]) for s in specs])
        self.c_steel = [s["steel"] for s in specs]
        self.c_coat = [s["coating"] for s in specs]
        self.c_type = [pipe_type(t) for t in self.texts]
        self.c_ttt = np.array([float("ттт 01" in t) for t in self.texts])
        self.w_mat = l2(tfidf.word.transform(self.texts))
        self.c_mat = l2(tfidf.char.transform(self.texts))
        self.prior = np.zeros(len(catalog))
        self.depth, self.iterations = depth, iterations
        self.model: CatBoostClassifier | None = None

    # ------------------------------------------------------------ features
    def _cosines(self, normalized: str) -> tuple[np.ndarray, np.ndarray]:
        t = self.tfidf
        w = np.asarray((self.w_mat @ l2(t.word.transform([normalized])).T).todense()).ravel()
        c = np.asarray((self.c_mat @ l2(t.char.transform([normalized])).T).todense()).ravel()
        return w, c

    def frame(self, query: str) -> tuple[pd.DataFrame, np.ndarray]:
        """Feature rows for the TF-IDF candidate pool of one query."""
        normalized = normalize(query)
        cos = self.tfidf.scores(normalized)
        pool = np.lexsort((np.array(self.ids), -np.round(cos, 6)))[:POOL]
        w, c = self._cosines(normalized)
        wratio = np.asarray(process.cdist([normalized], self.texts, scorer=fuzz.WRatio, workers=-1)[0]) / 100
        q = extract_specs(query)
        qd, qw = _num(q["diameter"]), _num(q["wall"])
        qtype = pipe_type(normalized)
        coat_q = q["coating"]
        rank = np.empty(len(self.texts))
        rank[pool] = np.arange(len(pool))
        rows = pd.DataFrame(
            {
                "cos_word": w[pool], "cos_char": c[pool], "cos": cos[pool], "wratio": wratio[pool],
                "tfidf_rank": rank[pool], "prior": self.prior[pool],
                "diam_diff": self.c_diam[pool] - qd,
                "diam_rel": np.abs(self.c_diam[pool] - qd) / qd if qd == qd else np.nan,
                "wall_diff": self.c_wall[pool] - qw,
                "wall_abs": np.abs(self.c_wall[pool] - qw),
                "wall_rel": (self.c_wall[pool] - qw) / qw if qw == qw else np.nan,
                "steel_eq": [
                    np.nan if UNKNOWN in (q["steel"], self.c_steel[i]) else float(q["steel"] == self.c_steel[i])
                    for i in pool
                ],
                "type_eq": [float(qtype == self.c_type[i]) for i in pool],
                "coat_eq": [float(coat_q == self.c_coat[i]) for i in pool],
                "has_ttt": self.c_ttt[pool],
                "steel_q": q["steel"], "steel_c": [self.c_steel[i] for i in pool],
                "type_q": qtype, "type_c": [self.c_type[i] for i in pool],
                "coat_q": coat_q, "coat_c": [self.c_coat[i] for i in pool],
            }
        )
        return rows[FEATURES], pool

    # ------------------------------------------------------------ training
    def _fit_prior(self, answered: set[int], folds: int = 5) -> None:
        """Probability that a catalogue text is a historical replacement (dev answers only).

        Out-of-fold for the entries used to train it, so the training rows do not see their own label.
        """
        y = np.array([float(i in answered) for i in range(len(self.texts))])
        x = self.tfidf.char.transform(self.texts)
        oof = np.zeros(len(y))
        for train, test in KFold(folds, shuffle=True, random_state=config.SEED).split(x):
            lr = LogisticRegression(C=3.0, max_iter=500).fit(x[train], y[train])
            oof[test] = lr.predict_proba(x[test])[:, 1]
        full = LogisticRegression(C=3.0, max_iter=500).fit(x, y)
        # entries that are not dev answers get the full-model score (they are unlabeled for dev)
        self.prior = np.where(y == 1, oof, full.predict_proba(x)[:, 1])
        self.prior_model = full

    def fit(self, dev_groups: list[dict]) -> Reranker:
        index = {e: i for i, e in enumerate(self.ids)}
        answered = {index[a] for g in dev_groups for a in g["answer_ids"]}
        self._fit_prior(answered)
        frames, labels, qid = [], [], 0
        for group in dev_groups:
            answers = {index[a] for a in group["answer_ids"]}
            for variant in group["variants"]:
                rows, pool = self.frame(variant)
                frames.append(rows)
                labels.extend(int(i in answers) for i in pool)
                qid += 1
        x = pd.concat(frames, ignore_index=True)
        y = np.array(labels)
        self.model = CatBoostClassifier(
            iterations=self.iterations, depth=self.depth, learning_rate=0.08,
            loss_function="Logloss", random_seed=config.SEED, verbose=False,
            allow_writing_files=False,
            thread_count=1,  # multithreaded training is not bit-deterministic: the report must be reproducible
            auto_class_weights="Balanced",
        )  # fmt: skip
        self.model.fit(Pool(x, y, cat_features=CATEGORICAL))
        return self

    # ------------------------------------------------------------ inference
    def rank(self, query: str, k: int) -> list[tuple[int, float, float]]:
        """Return [(catalog_index, model_score, tfidf_cosine)] best first, ties by ID."""
        rows, pool = self.frame(query)
        scores = self.model.predict(Pool(rows, cat_features=CATEGORICAL), prediction_type="RawFormulaVal")
        order = sorted(range(len(pool)), key=lambda j: (-round(float(scores[j]), 6), self.ids[pool[j]]))
        return [(int(pool[j]), float(scores[j]), float(rows["cos"].iloc[j])) for j in order[:k]]


__all__ = ["Reranker", "pipe_type"]
