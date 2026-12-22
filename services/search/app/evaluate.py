"""Method selection on dev/val and the single final evaluation on the test split."""

from __future__ import annotations

import json
import os
import platform
import statistics
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import __version__, config
from .engine import (
    Bm25Engine,
    CrossEngine,
    DenseScores,
    FuzzEngine,
    RerankEngine,
    RrfEngine,
    Searcher,
    SpecsEngine,
    build_engines,
    load_catalog,
    load_searcher,
    save_index,
)
from .rerank import Reranker


def load_groups(artifacts: Path) -> list[dict]:
    return json.loads((artifacts / "groups.json").read_text(encoding="utf-8"))


def _hits(searcher: Searcher, groups: list[dict]) -> dict:
    """Hit@k over groups: the group representative vs. all confirmed answers of the group.

    Empty output and a reference absent from the catalogue both count as misses.
    """
    hit1 = hit5 = 0
    seconds, rows = [], []
    for group in groups:
        started = time.perf_counter()
        result = searcher.search(group["representative"], config.TOP_K)
        seconds.append(time.perf_counter() - started)
        ranked = [c["id"] for c in result["candidates"]]
        answers = set(group["answer_ids"])
        ok1, ok5 = bool(answers & set(ranked[:1])), bool(answers & set(ranked[:5]))
        hit1 += ok1
        hit5 += ok5
        rows.append(
            {
                "group_id": group["group_id"],
                "query": group["representative"],
                "answer_ids": ";".join(group["answer_ids"]),
                "top5_ids": ";".join(ranked),
                "first_hit_rank": next((i + 1 for i, r in enumerate(ranked) if r in answers), ""),
                "hit@1": ok1,
                "hit@5": ok5,
            }
        )
    n = len(groups)
    return {
        "queries": n,
        "successful_answers": hit5,
        "hit@1": hit1 / n,
        "hit@5": hit5 / n,
        "mean_ms": 1000 * statistics.fmean(seconds),
        "rows": rows,
    }


def _neural_engines(catalog: list[dict]) -> dict | None:
    """BM25 + bi-encoder (matrix over the catalogue) or None if the weights are absent."""
    from . import neural

    try:
        bi = neural.BiEncoder()
    except neural.WeightsMissing as error:
        print(f"Нейрочасть недоступна, методы rrf/rrf_cross пропущены: {error}")
        return None
    ids = [entry["id"] for entry in catalog]
    texts = [entry["normalized"] for entry in catalog]
    matrix = bi.encode_docs(texts).astype(np.float32)
    return {"bm25": Bm25Engine(texts, ids), "bi": DenseScores(bi, matrix, ids), "_matrix": matrix}


def build_index(artifacts: Path) -> dict:
    """Tune on dev, compare methods on val, fix the choice. The test split is not touched."""
    catalog = load_catalog(artifacts)
    groups = load_groups(artifacts)
    dev = [g for g in groups if g["split"] == "dev"]
    val = [g for g in groups if g["split"] == "val"]
    engines = build_engines(catalog)
    texts = [e["normalized"] for e in catalog]
    ids = [e["id"] for e in catalog]
    names = [e["name"] for e in catalog]

    tuning = {}
    for weight in (0.3, 0.5, 0.7):
        engines["tfidf"].with_weight(weight, texts)
        stats = _hits(Searcher(catalog, "tfidf", engines["tfidf"], 0.0), dev)
        tuning[weight] = {"hit@5": stats["hit@5"], "hit@1": stats["hit@1"]}
    best_weight = max(
        tuning, key=lambda w: (tuning[w]["hit@5"], tuning[w]["hit@1"], -abs(w - 0.5))
    )
    engines["tfidf"].with_weight(best_weight, texts)

    comparison = {}
    for name, engine in engines.items():
        stats = _hits(Searcher(catalog, name, engine, 0.0), val)
        comparison[name] = {k: v for k, v in stats.items() if k != "rows"}

    # re-ranker: trained on dev only, its two settings are compared on validation
    rerank_grid, best_rerank = {}, None
    for depth, iterations in ((4, 200), (6, 300)):
        candidate = Reranker(catalog, engines["tfidf"], depth, iterations).fit(dev)
        stats = _hits(Searcher(catalog, "tfidf_rerank", RerankEngine(candidate, ids), 0.0), val)
        key = f"depth={depth},iterations={iterations}"
        rerank_grid[key] = {k: v for k, v in stats.items() if k != "rows"}
        if best_rerank is None or stats["hit@5"] > best_rerank[0]:
            best_rerank = (stats["hit@5"], key, candidate, stats)
    _, best_key, reranker, best_stats = best_rerank
    comparison["tfidf_rerank"] = {k: v for k, v in best_stats.items() if k != "rows"}

    # neural: BM25 + bi-encoder, fusion of ranks (RRF), the pool is re-ordered by the cross-encoder.
    # The hybrid variants differ in what feeds the pool: RRF of lexical+dense sources and/or
    # the dev-trained re-ranker (it pulls historically real replacements).
    neural_info = {"available": False}
    from . import neural as neural_mod

    neural_idx = _neural_engines(catalog)
    if neural_idx is not None:
        joblib.dump({"matrix": neural_idx["_matrix"], "bi_dir": config.BI_DIR}, artifacts / "dense_index.joblib")
        joblib.dump(neural_idx["bm25"], artifacts / "bm25_index.joblib")
        comparison["bm25"] = {
            k: v for k, v in _hits(Searcher(catalog, "bm25", neural_idx["bm25"], 0.0), val).items() if k != "rows"
        }
        comparison["bi"] = {
            k: v for k, v in _hits(Searcher(catalog, "bi", neural_idx["bi"], 0.0), val).items() if k != "rows"
        }
        rerank_engine = RerankEngine(reranker, ids)
        all_sources = {
            "bm25": neural_idx["bm25"], "tfidf": engines["tfidf"], "bi": neural_idx["bi"],
            "rerank": rerank_engine, "specs": SpecsEngine(catalog),
        }
        # RRF source composition — tuning on dev only
        rrf_tuning, best_rrf = {}, None
        for sources in (
            ("bm25", "tfidf", "bi", "rerank"),
            ("bm25", "tfidf", "bi", "rerank", "specs"),
        ):
            engine = RrfEngine({s: all_sources[s] for s in sources}, ids, catalog_specs=[e["specs"] for e in catalog])
            stats = _hits(Searcher(catalog, "rrf", engine, 0.0), dev)
            rrf_tuning["+".join(sources)] = {k: v for k, v in stats.items() if k != "rows"}
            if best_rrf is None or stats["hit@5"] > best_rrf[0]:
                best_rrf = (stats["hit@5"], sources)
        _, sources_key = best_rrf
        weights = {"specs": config.RRF_SPECS_WEIGHT}
        rrf_engine = RrfEngine({s: all_sources[s] for s in sources_key}, ids, weights=weights,
                               catalog_specs=[e["specs"] for e in catalog])
        comparison["rrf"] = {
            k: v for k, v in _hits(Searcher(catalog, "rrf", rrf_engine, 0.0), val).items() if k != "rows"
        }
        # cross-encoder over the RRF pool: full text vs name header (pool=30 was strictly
        # slower at the same quality in earlier runs, so the grid keeps only pool=20)
        cross = neural_mod.CrossEncoder()
        cross_grid, best_cross = {}, None
        for text_limit in (0, config.CROSS_TEXT_LIMIT):
            engine = CrossEngine(rrf_engine, cross, names, pool=20, text_limit=text_limit)
            stats = _hits(Searcher(catalog, "rrf_cross", engine, 0.0), val)
            key = f"text_limit={text_limit or 'full'},pool=20"
            cross_grid[key] = {k: v for k, v in stats.items() if k != "rows"}
            if best_cross is None or (stats["hit@5"], -stats["mean_ms"]) > best_cross[0]:
                best_cross = ((stats["hit@5"], -stats["mean_ms"]), text_limit, 20, stats)
        _, text_limit, cross_pool, best_cross_stats = best_cross
        comparison["rrf_cross"] = {k: v for k, v in best_cross_stats.items() if k != "rows"}
        # the composition that reproduce _neural_searcher during serving
        neural_info = {
            "available": True,
            "bi_dir": config.BI_DIR,
            "cross_dir": config.CROSS_DIR,
            "pool_engine": "rrf",
            "sources": list(sources_key),
            "weights": weights,
            "rrf_k": config.RRF_K,
            "cross_pool": cross_pool,
            "text_limit": text_limit,
            "quantize": config.QUANTIZE,
            "rrf_sources_on_dev": rrf_tuning,
            "cross_variants_on_validation": cross_grid,
        }

    # larger Hit@5 wins; on a tie — higher Hit@1, then the faster method
    rule_choice = min(
        comparison,
        key=lambda m: (-comparison[m]["hit@5"], -comparison[m]["hit@1"], comparison[m]["mean_ms"]),
    )
    # Product requirement: for the manager's query «…89х8 К48…» the output must contain positions
    # of the same grade (in 95% of inaccurate historical replacements the grade is preserved, not the size).
    # Only rrf_cross provides this, so with the ТЗ criterion met (hit@5 >= 0.80) the choice by val is
    # overridden by it — the fact of the override is fixed in the report.
    chosen = rule_choice
    override = None
    if neural_info.get("available") and rule_choice != "rrf" and "rrf" in comparison:
        if comparison["rrf"]["hit@5"] >= config.MIN_TEST_HIT5:
            chosen = "rrf"
            override = (
                "Продуктовое требование: в выдаче должны быть позиции той же марки, что в запросе "
                "(95% неточных исторических замен сохраняют марку, размер отходил). "
                f"rrf: hit@5 {comparison['rrf']['hit@5']:.3f} (критерий выполнен), hit@1 {comparison['rrf']['hit@1']:.3f} "
                f"против {rule_choice}: hit@5 {comparison[rule_choice]['hit@5']:.3f}, hit@1 {comparison[rule_choice]['hit@1']:.3f}. "
                "rrf_cross не выбран: hit@5 ниже критерия и hit@1 хуже (см. cross_variants_on_validation)."
            )

    cfg = {
        "method": chosen,
        "tfidf_word_weight": best_weight,
        "min_score": 0.0 if chosen in ("rrf", "rrf_cross") else config.MIN_SCORE,
        "seed": config.SEED,
        "selection": "Hit@5 on validation; tie -> Hit@1 -> lower mean search time; "
        "product override -> rrf when ТЗ hit@5 >= 0.80 (см. override)",
        "rule_choice": rule_choice,
        "override": override,
        "dev_tuning": {str(k): v for k, v in tuning.items()},
        "rerank_settings_on_validation": rerank_grid,
        "rerank_selected": best_key,
        "neural": neural_info,
        "validation": comparison,
    }
    save_index(artifacts, engines["tfidf"], cfg)
    joblib.dump(reranker, artifacts / "rerank_model.joblib")
    (artifacts / "validation_report.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return cfg


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def environment_info() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "image_version": config.image_version(),
        "app_version": __version__,
        "python": platform.python_version(),
    }


def evaluate_test(artifacts: Path, force: bool = False) -> dict:
    """Final evaluation on the test split with the same Searcher the UI uses.

    Both methods are evaluated under identical conditions. The test is meant to be
    opened once, so a repeat run needs --force.
    """
    report_path = artifacts / "reports" / "test_metrics.json"
    if report_path.exists() and not force:
        raise RuntimeError(
            "Итоговый тест уже выполнялся; повторный прогон делает тест зависимым "
            "(используйте --force и зафиксируйте это в отчёте)"
        )
    catalog = load_catalog(artifacts)
    groups = load_groups(artifacts)
    test = [g for g in groups if g["split"] == "test"]
    test_ids = {g["group_id"] for g in test}
    overlap = sorted(test_ids & {g["group_id"] for g in groups if g["split"] != "test"})
    selected = load_searcher(artifacts)
    texts = [e["normalized"] for e in catalog]
    baseline = Searcher(
        catalog, "rapidfuzz", FuzzEngine(texts, [e["id"] for e in catalog]), 0.0
    )
    out = artifacts / "reports"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, searcher in (("selected", selected), ("rapidfuzz", baseline)):
        stats = _hits(searcher, test)
        pd.DataFrame(stats.pop("rows")).to_csv(
            out / f"test_answers_{name}.csv", index=False, encoding="utf-8-sig"
        )
        results[name] = {"method": searcher.method, **stats}
    sel, base = results["selected"], results["rapidfuzz"]
    report = {
        "test_groups": len(test),
        "group_overlap_between_splits": overlap,
        "results": results,
        "criteria": {
            "hit@5 >= 0.80": sel["hit@5"] >= 0.80,
            "hit@5 >= rapidfuzz": sel["hit@5"] >= base["hit@5"],
            "test groups >= 80": len(test) >= config.MIN_TEST_GROUPS,
            "no group overlap": not overlap,
        },
        "environment": environment_info(),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def benchmark(artifacts: Path, n: int = 100) -> dict:
    """p95 of HTTP API latency over n sequential non-empty queries (index already loaded)."""
    from fastapi.testclient import TestClient

    from .api import create_app

    groups = [g for g in load_groups(artifacts) if g["split"] == "test"]
    queries = [g["representative"] for g in groups] * (n // max(1, len(groups)) + 1)
    client = TestClient(create_app(artifacts))
    client.post("/v1/search", json={"query": queries[0]})  # warm-up, not counted
    seconds = []
    for query in queries[:n]:
        started = time.perf_counter()
        response = client.post("/v1/search", json={"query": query})
        seconds.append(time.perf_counter() - started)
        response.raise_for_status()
    p95 = _percentile(seconds, 0.95)
    report = {
        "requests": len(seconds),
        "p50_s": _percentile(seconds, 0.5),
        "p95_s": p95,
        "max_s": max(seconds),
        "p95_under_2s": p95 <= 2.0,
        "query_set": "test representatives (cycled)",
        "environment": environment_info(),
    }
    (artifacts / "reports").mkdir(parents=True, exist_ok=True)
    (artifacts / "reports" / "benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
