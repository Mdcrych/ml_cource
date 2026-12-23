from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import dataset  # noqa: E402
from app.api import create_app  # noqa: E402
from app.engine import Line  # noqa: E402
from app.imaging import ImageError, Params, candidates, decode  # noqa: E402
from app.metrics import aggregate, levenshtein  # noqa: E402
from app.rules import extract_fields, normalize_compare  # noqa: E402


def png(width=64, height=48, fmt="PNG") -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (height, width, 3), dtype=np.uint8)).save(buffer, fmt)
    return buffer.getvalue()


class FakeReader:
    def __init__(self, texts):
        self.texts, self.calls = texts, 0

    def read(self, image):
        self.calls += 1
        return [Line(t, 0.9, [[0, 0], [1, 0], [1, 1], [0, 1]]) for t in self.texts]


# ------------------------------------------------------------------ rules
def test_format_a_two_part_sheet_is_joined():
    f = extract_fields(["2023-B108364", "19290-1001", "12.00x3135"])
    assert (f.heat, f.sheet, f.fmt) == ("2023-В108364", "192901001", "A")  # Latin B -> Cyrillic В in letter slot


def test_format_a_single_number_sheet():
    assert extract_fields(["2023-В303529 191201002"]).sheet == "191201002"


def test_format_c_short_sheet_after_heat():
    f = extract_fields(["2023-V30595-37"])
    assert (f.heat, f.sheet, f.fmt) == ("2023-V30595", "37", "C")


def test_inconsistent_digit_count_is_rejected_not_guessed():
    assert extract_fields(["2023-V305951"]).heat is None  # V needs 5 digits
    assert extract_fields(["случайный текст 12345"]) .heat is None


def test_unknown_layout_leaves_sheet_empty():
    f = extract_fields(["2023-Z31128"])
    assert f.heat == "2023-Z31128" and f.sheet is None


def test_compare_normalisation_is_only_space_case_dash():
    assert normalize_compare("2023 – v30595") == normalize_compare("2023-V30595")
    assert normalize_compare("2023-V30595") != normalize_compare("2023-V3O595")  # no look-alike swapping


# ------------------------------------------------------------------ metrics
def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3


def row(**kw):
    base = dict(heat_ref="2023-V1", sheet_ref="5", heat_readable=True, sheet_readable=True,
                heat_auto="2023-V1", sheet_auto="5", failed=False, seconds=1.0)
    return base | kw


def test_aggregate_counts_failures_and_empty_answers_as_errors():
    rows = [row(), row(sheet_auto=""), row(failed=True, heat_auto="", sheet_auto=""), row(sheet_readable=False)]
    m = aggregate(rows)
    assert m["photos_with_both_fields_readable"] == 3
    assert m["pair_exact_among_readable"] == pytest.approx(1 / 3)
    assert m["pair_exact_among_all_photos"] == pytest.approx(1 / 4)
    assert m["unreadable_sheet"] == 1 and m["processing_failures"] == 1
    assert m["CER_reference_chars"] > 0


# ------------------------------------------------------------------ imaging
def test_decode_rejects_corrupt_and_wrong_format():
    with pytest.raises(ImageError):
        decode(b"not an image")
    with pytest.raises(ImageError):
        decode(png(fmt="BMP"))


def test_decode_rejects_oversized(monkeypatch):
    monkeypatch.setattr("app.config.MAX_PIXELS", 100)
    with pytest.raises(ImageError) as error:
        decode(png(64, 48))
    assert error.value.status == 413


def test_baseline_gives_one_untouched_candidate_and_prepared_several():
    image = np.zeros((100, 200, 3), np.uint8)
    assert len(list(candidates(image, Params(mode="baseline")))) == 1
    assert len(list(candidates(image, Params(mode="prepared", angle=90)))) == 1


# ------------------------------------------------------------------ API
@pytest.fixture
def client(tmp_path):
    reader = FakeReader(["2023-V30595-37"])
    app = create_app(tmp_path / "art", tmp_path / "data", tmp_path / "w", reader=reader)
    return TestClient(app), tmp_path


def test_recognize_does_not_depend_on_file_name(client):
    c, _ = client
    answers = []
    for name in ("Труба №1 Плавка №2023-В999999 Лист №1.png", "x.png"):
        r = c.post("/v1/recognize", files={"file": (name, png(), "image/png")}, data={"mode": "baseline"})
        assert r.status_code == 200
        answers.append((r.json()["heat"], r.json()["sheet"]))
    assert answers[0] == answers[1] == ("2023-V30595", "37")


def test_corrupt_file_and_no_text_messages(client):
    c, _ = client
    r = c.post("/v1/recognize", files={"file": ("a.jpg", b"junk", "image/jpeg")})
    assert r.status_code == 400 and "повреждён" in r.json()["detail"]
    empty = TestClient(create_app(client[1] / "a2", client[1] / "d", client[1] / "w", reader=FakeReader([])))
    r = empty.post("/v1/recognize", files={"file": ("a.png", png(), "image/png")}, data={"mode": "baseline"})
    assert r.json()["message"] == "Текст на изображении не найден"


def test_missing_weights_means_not_ready(tmp_path):
    c = TestClient(create_app(tmp_path / "a", tmp_path / "d", tmp_path / "no-weights"))
    assert c.get("/health").status_code == 503
    r = c.post("/v1/recognize", files={"file": ("a.png", png(), "image/png")})
    assert r.status_code == 503 and "веса" in r.json()["detail"].lower()


def test_edit_resets_confirmation_and_keeps_auto_answer(client):
    c, _ = client
    rec = c.post("/v1/recognize", files={"file": ("a.png", png(), "image/png")}, data={"mode": "baseline"}).json()
    rid = rec["record_id"]
    ok = c.post("/v1/confirm", json={"record_id": rid, "heat": rec["heat"], "sheet": rec["sheet"], "confirmed": True})
    assert ok.json()["confirmed"] is True
    edited = c.post("/v1/confirm", json={"record_id": rid, "heat": "2023-V30596", "sheet": "37", "confirmed": True})
    assert edited.json()["confirmed"] is False
    text = c.get("/v1/export.csv", params={"record_id": rid}).content.decode("utf-8-sig")
    assert "2023-V30595" in text and "2023-V30596" in text  # auto and corrected values side by side


def test_export_puts_every_value_under_its_own_title(client):
    import csv as csv_module

    c, _ = client
    image = png()
    rid = c.post("/v1/recognize", files={"file": ("a.png", image)}, data={"mode": "baseline", "angle": "90"}).json()["record_id"]
    text = c.get("/v1/export.csv", params={"record_id": rid}).content.decode("utf-8-sig")
    row = next(csv_module.DictReader(text.splitlines(), delimiter=";"))
    assert row["Режим"] == "baseline" and row["Угол"] == "90.0" and row["Область (crop)"] == ""
    assert row["Создано (UTC)"].startswith("20") and row["Обновлено (UTC)"].startswith("20")


# ------------------------------------------------------------------ dataset protocol
def test_sample_keeps_groups_apart_and_hash_dedupes(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    rng = np.random.default_rng(1)
    for i in range(30):
        img = rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)
        (data / f"Труба №{i} Плавка №2023-{'V' if i % 2 else 'Z'}30{i:03d} Лист №{i}.jpg").write_bytes(cv2.imencode(".jpg", img)[1].tobytes())
    (data / "copy.jpg").write_bytes((data / "Труба №3 Плавка №2023-V30003 Лист №3.jpg").read_bytes())
    for name, value in (("SAMPLE_SIZE", 20), ("DEV_SIZE", 8), ("TEST_SIZE", 12)):
        monkeypatch.setattr(f"app.config.{name}", value)
    summary = dataset.audit(data, out)
    assert summary["exact_duplicates_removed"] == 1
    result = dataset.make_sample(data, out)
    assert (result["dev"], result["test"]) == (8, 12) and result["groups_in_both_parts"] == []
    again = dataset.make_sample(data, out)  # fixed seed -> same sample
    assert again == result


def test_row_reader_modes_are_503_without_its_weights(client):
    c, _ = client
    r = c.post("/v1/recognize", files={"file": ("a.png", png(), "image/png")}, data={"mode": "lines"})
    assert r.status_code == 503
    assert c.post("/v1/recognize", files={"file": ("a.png", png(), "image/png")}, data={"mode": "nope"}).status_code == 400


def test_printed_sheet_and_row_segmentation():
    from app.rows import printed_sheet, segment

    assert printed_sheet("190303000") == "19030-3000" and printed_sheet("19") == "19"
    assert segment(np.full((200, 400, 3), 255, np.uint8)) == []


def test_detector_pipeline_field_check_has_no_year_and_keeps_formats():
    from app.pipeline import check_fields

    a = check_fields("2023 В108429", "19060-2000")
    assert (a.heat, a.sheet, a.fmt) == ("В108429", "190602000", "A")
    assert check_fields("B1O8429", "190602000").heat == "В108429"  # digit slots: the letter O is a zero; Latin B is the letter В
    b = check_fields("Z32223", "14")
    assert (b.heat, b.sheet, b.fmt) == ("Z32223", "14", "B")
    assert check_fields("V31060", "123").sheet is None  # more than two digits do not fit a B/C sheet
    assert check_fields("", None).heat is None and check_fields("", None).rule == "nothing-found"


def test_yolo_loader_keeps_pil_error_for_corrupt_files():
    pytest.importorskip("ultralytics")
    import PIL.Image
    from PIL import UnidentifiedImageError

    from app import yolo

    import ultralytics  # noqa: F401  (importing it patches PIL.Image.open)

    PIL.Image.open = yolo._PIL_OPEN if PIL.Image.open is not yolo._PIL_OPEN else PIL.Image.open
    with pytest.raises(UnidentifiedImageError):
        PIL.Image.open(io.BytesIO(b"not an image"))
