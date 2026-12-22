"""Image validation and the preprocessing used by the «prepared» mode.

Preprocessing is limited to what ТЗ 2.5 allows: cropping the marking area, rotation,
size normalisation and contrast correction.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config


class ImageError(Exception):
    """User-facing problem with an uploaded image."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def decode(data: bytes) -> np.ndarray:
    """Validate (JPG/PNG, <=20 MB, <=40 Mpx) and return a BGR uint8 array."""
    if len(data) > config.MAX_BYTES:
        raise ImageError("Файл больше 20 МБ", 413)
    Image.MAX_IMAGE_PIXELS = None  # checked explicitly below
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt, size = probe.format, probe.size
        if fmt not in {"JPEG", "PNG"}:
            raise ImageError("Поддерживаются только изображения JPG и PNG")
        if size[0] * size[1] > config.MAX_PIXELS:
            raise ImageError("Изображение больше 40 миллионов пикселей", 413)
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except ImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as error:
        raise ImageError("Файл повреждён или не является изображением") from error


def encode_jpeg(image: np.ndarray, quality: int = 85) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buffer.tobytes() if ok else b""


@dataclass
class Params:
    """Preparation parameters; saved with every record and every CSV row."""

    mode: str = "prepared"
    crop: tuple[float, float, float, float] | None = None  # relative x0, y0, x1, y1
    angle: float | None = None  # degrees, counter-clockwise; None = automatic
    used: float | None = None  # the angle the block was actually turned by (filled by the reader)
    region_model: object | None = None  # callable(frame) -> (x0, y0, x1, y1) or None (the region detector); not saved
    rotator: object | None = None  # callable(grey block) -> degrees the block is turned by (the rotation model); not saved
    log: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"mode": self.mode, "crop": self.crop, "angle": self.angle}


def crop_relative(image: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    xs, xe = int(max(0.0, min(x0, x1)) * w), int(min(1.0, max(x0, x1)) * w)
    ys, ye = int(max(0.0, min(y0, y1)) * h), int(min(1.0, max(y0, y1)) * h)
    if xe - xs < 8 or ye - ys < 8:
        raise ImageError("Область обрезки слишком мала")
    return image[ys:ye, xs:xe]


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate counter-clockwise by `angle` degrees keeping the whole picture."""
    angle = angle % 360
    if angle == 0:
        return image
    quarter = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
    if angle in quarter:
        return cv2.rotate(image, quarter[int(angle)])
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += nw / 2 - w / 2
    matrix[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(image, matrix, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(int(v) for v in np.median(image.reshape(-1, 3), axis=0)))


TARGET_LONG_SIDE = 800  # chosen on dev: 1200 px doubles the time without finding more fields
JOIN_DOTS = True


def join_dots(image: np.ndarray) -> np.ndarray:
    """Marking is dot-matrix: bright dots on steel. Contrast-stretch with a white top-hat and
    thicken the dots so that glyphs become connected dark strokes on a light background."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    size = max(5, (min(gray.shape) // 60) | 1)
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    bw = ((top >= max(20, np.percentile(top, 97))) * 255).astype(np.uint8)  # brightest dots only
    bw = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cv2.cvtColor(255 - bw, cv2.COLOR_GRAY2BGR)


def enhance(image: np.ndarray, target_long_side: int | None = None, join: bool | None = None) -> np.ndarray:
    """Size normalisation, contrast (CLAHE on the L channel) and optional dot joining."""
    target_long_side = target_long_side or TARGET_LONG_SIDE
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    long_side = max(out.shape[:2])
    scale = target_long_side / long_side
    if scale != 1:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    return join_dots(out) if (JOIN_DOTS if join is None else join) else out


def find_marking_region(image: np.ndarray) -> tuple[tuple[int, int, int, int], float] | None:
    """Locate the dotted marking: dense cluster of small bright dots (white-top-hat).

    Returns ((x0, y0, x1, y1) in pixels, angle of the text-line axis in degrees) or None.
    The camera time stamp in the top-left corner is masked out.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    gray = cv2.resize(gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA) if max(h, w) > 1600 else gray
    sh, sw = gray.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, sw // 90) | 1, max(7, sw // 90) | 1))
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    threshold = max(25.0, float(np.percentile(top, 99.0)))
    dots = (top >= threshold).astype(np.uint8) * 255
    dots[: int(sh * 0.14), : int(sw * 0.16)] = 0  # camera overlay (name + time)
    link = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(9, sw // 40) | 1,) * 2)
    blobs = cv2.dilate(dots, link)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(blobs)
    best, best_score = None, 0.0
    for k in range(1, count):
        score = float((dots[labels == k] > 0).sum())
        if score > best_score:
            best, best_score = k, score
    if best is None or best_score < 40:
        return None
    ys, xs = np.nonzero((labels == best) & (dots > 0))
    # principal axis of the dot cloud = direction of the text lines (degrees, image coordinates)
    cx, cy = xs - xs.mean(), ys - ys.mean()
    theta = 0.5 * np.degrees(np.arctan2(2 * (cx * cy).mean(), (cx * cx).mean() - (cy * cy).mean()))
    pad_x, pad_y = int(0.08 * sw), int(0.08 * sh)
    x0, x1 = max(0, int(xs.min()) - pad_x), min(sw, int(xs.max()) + pad_x)
    y0, y1 = max(0, int(ys.min()) - pad_y), min(sh, int(ys.max()) + pad_y)
    sx, sy = w / sw, h / sh
    return (int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)), float(theta)


def candidates(image: np.ndarray, params: Params) -> Iterator[tuple[str, np.ndarray]]:
    """Images to feed OCR, produced lazily: the automatic mode yields up to four orientations.

    The reader stops at the first one in which a complete answer is found.
    """
    if params.mode == "baseline":
        yield "original", image
        return
    working = image
    if params.crop:
        working = crop_relative(image, params.crop)
        params.log.append("ручная обрезка")
    elif params.angle is None:
        region = find_marking_region(image)
        if region:
            (x0, y0, x1, y1), axis = region
            working = image[y0:y1, x0:x1]
            params.log.append(f"авто-область {x0},{y0},{x1},{y1}")
            for extra in (0, 180, 90, 270):  # text axis horizontal first, then the other orientations
                angle = (axis + extra) % 360
                yield f"auto-{int(round(angle))}", enhance(rotate(working, angle))
            return
        params.log.append("область маркировки не найдена: используется всё изображение")
    if params.angle is not None:
        yield f"angle-{params.angle:g}", enhance(rotate(working, params.angle))
        return
    for a in (0, 90, 180, 270):
        yield f"rot-{a}", enhance(rotate(working, a))
