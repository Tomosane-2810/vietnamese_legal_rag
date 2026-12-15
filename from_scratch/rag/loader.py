import json
from pathlib import Path


def load_text(path: str | Path) -> str:
    """Read raw UTF-8 text from a document file."""
    return Path(path).read_text(encoding="utf-8")


def load_jsonl_corpus(path: str | Path) -> list[dict]:
    """Load joined legal records (metadata + content) from a JSONL file."""
    records: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records

