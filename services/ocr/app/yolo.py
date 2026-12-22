"""Loading YOLO models without the side effects of importing ultralytics."""
from pathlib import Path

import PIL.Image

_PIL_OPEN = PIL.Image.open  # captured before ultralytics is imported anywhere in the service


def load_yolo(path: str | Path):
    from ultralytics import YOLO

    # ultralytics replaces PIL.Image.open with a HEIF-aware version that raises ModuleNotFoundError (pi_heif)
    # on any file PIL cannot read, which turned a corrupt upload into a 500; the original raises a clear error
    PIL.Image.open = _PIL_OPEN
    return YOLO(str(path))
