from __future__ import annotations
from dataclasses import asdict, is_dataclass
from pathlib import Path
import json
from .types import Document


def load_documents(path: str | Path) -> list[Document]:
    docs = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                docs.append(Document(**row))
    ids = [d.doc_id for d in docs]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate doc_id in dataset")
    return docs


def save_json(path: str | Path, obj: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(obj):
        obj = asdict(obj)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def append_jsonl(path: str | Path, rows: list[object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for item in rows:
            if is_dataclass(item):
                item = asdict(item)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
