from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.engine import (  # noqa: E402
    Bm25Engine,
    FuzzEngine,
    RrfEngine,
    SearchError,
    Searcher,
    SpecsEngine,
    TfidfEngine,
    validate_query,
)
from app.prepare import split_replacements  # noqa: E402
from app.text import UNKNOWN, extract_specs, group_key, normalize  # noqa: E402

CATALOG_TEXTS = [
    "Труба бесшовная И2-219х8-К52 ТУ 14-3Р-167-2019",
    "Труба бесшовная И2-114х8-К52 ТУ 14-3Р-167-2019",
    "Труба обсадная ОТТМ-245х7,9-Д ГОСТ 632-80 А",
]


def make_searcher(cls="tfidf", min_score=0.15) -> Searcher:
    catalog = [
        {
            "id": f"C{i:05d}",
            "name": text,
            "normalized": normalize(text),
            "specs": extract_specs(text),
            "sources": [{"file": "f.xlsx", "sheet": "НГП", "row": i + 2}],
        }
        for i, text in enumerate(CATALOG_TEXTS)
    ]
    ids = [c["id"] for c in catalog]
    texts = [c["normalized"] for c in catalog]
    engine = TfidfEngine(texts, ids) if cls == "tfidf" else FuzzEngine(texts, ids)
    return Searcher(catalog, cls, engine, min_score)


def test_size_separators_and_decimals_are_unified():
    assert normalize("219х8") == normalize("219x8") == normalize("219 × 8") == "219x8"
    assert normalize("245х7,9") == normalize("245x7.9")


def test_homoglyph_grade_is_unified():
    assert normalize("К52") == normalize("K52")


def test_specs_extracted_and_ambiguity_is_undetermined():
    specs = extract_specs("Труба бесшовная группа 4 219х8 К52 с наружным покрытием")
    assert specs == {"diameter": "219", "wall": "8", "steel": "К52", "coating": "наружное"}
    two = extract_specs("Труба 219х8 или 325х10")
    assert two["diameter"] == two["wall"] == UNKNOWN
    assert extract_specs("труба")["steel"] == UNKNOWN


def test_alloy_steels_are_extracted_but_sizes_are_not():
    """Легированные марки (30ХГМА, 40Х) — сталь; «108Х6»/«245Х7.9» — размеры, не марка."""
    nkt = extract_specs("Насосно-компрессорные трубы НКТВ 60х5.0-30ХГМА-CS-Л ТУ 24.20.12.120-343")
    assert (nkt["steel"], nkt["diameter"], nkt["wall"]) == ("30ХГМА", "60", "5")
    assert extract_specs("труба 40Х диаметр 60 стенка 8")["steel"] == "40Х"
    size_like = extract_specs("труба 245Х7.9")
    assert size_like["steel"] == UNKNOWN and size_like["diameter"] == "245"


def test_specs_from_named_parameters():
    """«Диаметр 219, стенка 8» словами — не только парой «219х8»."""
    specs = extract_specs("бесшовная труба К52 диаметр 219 стенка 8")
    assert specs["diameter"] == "219" and specs["wall"] == "8"
    two = extract_specs("труба диаметр 219 или диаметр 325")
    assert two["diameter"] == UNKNOWN  # два разных значения — не угадываем


def test_named_parameters_find_exact_item_through_rrf():
    """Формулировка словами проходит весь путь фьюжна и ставит точную позицию первой."""
    catalog = [
        {
            "id": f"C{i:05d}",
            "name": text,
            "normalized": normalize(text),
            "specs": extract_specs(text),
            "sources": [{"file": "f.xlsx", "sheet": "НГП", "row": i + 2}],
        }
        for i, text in enumerate(CATALOG_TEXTS)
    ]
    ids = [c["id"] for c in catalog]
    texts = [c["normalized"] for c in catalog]
    rrf = RrfEngine({"tfidf": TfidfEngine(texts, ids), "specs": SpecsEngine(catalog)}, ids,
                    catalog_specs=[c["specs"] for c in catalog])
    result = Searcher(catalog, "rrf", rrf, 0.0).search("бесшовная труба К52 диаметр 219 стенка 8")
    assert result["candidates"][0]["id"] == "C00000"


def test_group_key_merges_rephrasings():
    assert group_key("Труба 219х8 К52 или эквивалент") == group_key("К52 219x8 труба")


def test_alternative_names_in_one_cell_are_split():
    cell = "Труба бесшовная И2-114х12-К52 ТУ 14-3Р-167-2019 или Труба бесшовная 114х12-К52-2 ТУ 24.20.13"
    assert len(split_replacements(cell)) == 2
    assert len(split_replacements("Труба обсадная ОТТМ-245х7,9-Д ГОСТ 632-80 А")) == 1


@pytest.mark.parametrize("bad", ["", "   \n\t", None, "x" * 2001])
def test_invalid_queries_are_rejected(bad):
    with pytest.raises(SearchError):
        validate_query(bad)


def test_exact_size_query_ranks_matching_item_first_and_is_deterministic():
    s = make_searcher()
    first = s.search("труба 219x8 К52")
    assert first["candidates"][0]["id"] == "C00000"
    assert len(first["candidates"]) <= 5
    assert first == s.search("труба 219x8 К52")
    comparison = {r["field"]: r["status"] for r in first["candidates"][0]["comparison"]}
    assert comparison["diameter"] == "match"


def test_different_size_is_flagged_not_hidden():
    result = make_searcher().search("труба 219x8 К52")
    other = next(c for c in result["candidates"] if c["id"] == "C00001")
    assert {r["field"]: r["status"] for r in other["comparison"]}["diameter"] == "differ"


def test_gibberish_gives_no_candidates_message():
    result = make_searcher(min_score=0.2).search("qwzxv jkqpl")
    assert result["candidates"] == []
    assert "Кандидатов нет" in result["message"]


def test_bm25_ranks_exact_item_first():
    ids = [f"C{i:05d}" for i in range(len(CATALOG_TEXTS))]
    texts = [normalize(t) for t in CATALOG_TEXTS]
    engine = Bm25Engine(texts, ids)
    hits = engine.search(normalize("труба обсадная ОТТМ 245x7.9 Д ГОСТ 632-80"), 3)
    assert hits[0].index == 2


class _FixedScores:
    """Источник с заранее заданными оценками — для проверки фьюжна без движков."""

    name = "fixed"

    def __init__(self, scores, ids):
        self.scores_list, self.ids = list(scores), ids

    def scores(self, normalized_query, raw=None):
        return self.scores_list


def test_rrf_fusion_prefers_item_all_sources_agree_on():
    ids = ["C0", "C1", "C2"]
    sources = {"bm25": _FixedScores([3.0, 1.0, 2.0], ids), "bi": _FixedScores([0.9, 0.1, 0.5], ids)}
    fused = RrfEngine(sources, ids).fusion("запрос")
    assert fused.argmax() == 0
    assert fused[0] > fused[2] > fused[1]


def test_rrf_fusion_combines_disagreeing_sources_and_is_deterministic():
    ids = ["C0", "C1", "C2"]
    # sources disagree: bm25 puts C0 first, bi puts C2 first — both must stay above C1
    sources = {"bm25": _FixedScores([3.0, 1.0, 2.0], ids), "bi": _FixedScores([0.1, 0.2, 0.9], ids)}
    engine = RrfEngine(sources, ids)
    hits = engine.search("запрос", 3)
    top2 = {h.index for h in hits[:2]}
    assert top2 == {0, 2}
    again = engine.search("запрос", 3)
    assert [h.index for h in hits] == [h.index for h in again]


def test_searcher_with_rrf_ranks_exact_item_first_and_is_deterministic():
    catalog = [
        {
            "id": f"C{i:05d}",
            "name": text,
            "normalized": normalize(text),
            "specs": extract_specs(text),
            "sources": [{"file": "f.xlsx", "sheet": "НГП", "row": i + 2}],
        }
        for i, text in enumerate(CATALOG_TEXTS)
    ]
    ids = [c["id"] for c in catalog]
    texts = [c["normalized"] for c in catalog]
    rrf = RrfEngine({"tfidf": TfidfEngine(texts, ids), "rapidfuzz": FuzzEngine(texts, ids)}, ids,
                    catalog_specs=[c["specs"] for c in catalog])
    s = Searcher(catalog, "rrf", rrf, 0.0)
    result = s.search("труба 219x8 К52")
    assert result["candidates"][0]["id"] == "C00000"
    assert result == s.search("труба 219x8 К52")


def test_grade_mismatch_penalty_puts_same_grade_first():
    """«труба 89х8 К48»: точный размер К52 не должен перекрывать совпадение марки."""
    texts = [
        "Труба бесшовная 89х8-К52-2 ТУ 24.20.13.110-128-00186654-2019",  # размер точный, марка нет
        "Труба бесшовная 89х6-К48-2 ТУ 24.20.13.110-128-00186654-2019",  # марка точная, стенка отходит
    ]
    catalog = [
        {
            "id": f"C{i:05d}", "name": text, "normalized": normalize(text),
            "specs": extract_specs(text), "sources": [{"file": "f.xlsx", "sheet": "НГП", "row": i + 2}],
        }
        for i, text in enumerate(texts)
    ]
    ids = [c["id"] for c in catalog]
    texts_norm = [c["normalized"] for c in catalog]
    rrf = RrfEngine({"tfidf": TfidfEngine(texts_norm, ids), "specs": SpecsEngine(catalog)}, ids,
                    catalog_specs=[c["specs"] for c in catalog])
    query = "труба 89х8 К48"
    result = Searcher(catalog, "rrf", rrf, 0.0).search(query)
    assert result["candidates"][0]["id"] == "C00001"  # К48 выше К52
    assert result == Searcher(catalog, "rrf", rrf, 0.0).search(query)


def test_without_weights_the_reranker_is_used_and_does_not_fail(tmp_path):
    """Regression: the fallback referred to an undefined name and silently degraded to plain TF-IDF."""
    import joblib

    from app.engine import _lexical_fallback

    joblib.dump(FixedOrderReranker(), tmp_path / "rerank_model.joblib")
    base = make_searcher()
    searcher = _lexical_fallback(tmp_path, base.engine, {"min_score": 0.0}, base.catalog, "нет весов")
    assert searcher.method == "tfidf_rerank"
    assert searcher.search("труба 219х8 К52")["candidates"][0]["id"] == "C00002"


class FixedOrderReranker:
    def rank(self, query, k):
        return [(2, 1.0, 0.9), (0, 0.5, 0.8)][:k]
