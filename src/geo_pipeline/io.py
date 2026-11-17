from __future__ import annotations
from dataclasses import asdict, is_dataclass
from pathlib import Path
import json
from .types import Document


_DOCUMENT_FIELDS = ("doc_id", "title", "text", "metadata")


def load_documents(path: str | Path) -> list[Document]:
    """Load pipeline docs; any row fields beyond doc_id/title/text/metadata
    (e.g. url, host, group, author, date from the crawl archive) are folded
    into metadata instead of raising, so richer corpus exports load as-is."""
    docs = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                metadata = dict(row.get("metadata", {}))
                metadata.update({k: v for k, v in row.items() if k not in _DOCUMENT_FIELDS})
                docs.append(Document(doc_id=row["doc_id"], title=row.get("title", ""),
                                      text=row["text"], metadata=metadata))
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
