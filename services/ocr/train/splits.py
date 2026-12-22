"""Which annotated photos are test photos: the original test split plus the heats added by make_test_v2.py."""
import json
from pathlib import Path


def test_files(artifacts: str | Path = "artifacts") -> set[str]:
    path = Path(artifacts) / "test_v2.json"
    return set(json.loads(path.read_text(encoding="utf-8"))["test_files"]) if path.exists() else set()


def split_of(record: dict, extra: set[str]) -> str:
    """'test' for the old test photos and the added ones, else 'train'."""
    return "test" if record["split"] == "test" or record["file"] in extra else "train"
