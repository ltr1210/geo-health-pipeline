from __future__ import annotations
from dataclasses import asdict, is_dataclass
from pathlib import Path
import json
import os
from .types import Document

_DOCUMENT_FIELDS = ("doc_id", "title", "text", "metadata")


def load_documents(path: str | Path) -> list[Document]:
    """Load pipeline docs; any row fields beyond doc_id/title/text/metadata
    (e.g. url, host, group, author, date from the crawl archive) are folded
    into metadata instead of raising, so richer corpus exports load as-is.

    A missing title is read as "". A field given both at the top level and inside metadata with different
    values is an error, so a top-level value can never silently replace one such as metadata['split']."""
    docs = []
    with Path(path).open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f'{path}:{number}: each line must be a JSON object')
                title = row.get('title', '')
                if not (isinstance(row.get('doc_id'), str) and row['doc_id'] and isinstance(title, str)
                        and isinstance(row.get('text'), str) and isinstance(row.get('metadata', {}), dict)):
                    raise ValueError(f'{path}:{number}: doc_id (nonempty), title and text must be strings '
                                     'and metadata an object')
                metadata = dict(row.get("metadata", {}))
                extra = {k: v for k, v in row.items() if k not in _DOCUMENT_FIELDS}
                clash = sorted(k for k, v in extra.items() if k in metadata and metadata[k] != v)
                if clash:
                    raise ValueError(f'{path}:{number}: {clash} given both at the top level and in metadata '
                                     'with different values')
                metadata.update(extra)
                docs.append(Document(doc_id=row["doc_id"], title=title,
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


def write_json_atomic(path: str | Path, obj: object) -> None:
    """Write via a temporary file and rename, so a crash never leaves a half-written JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(obj):
        obj = asdict(obj)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path: str | Path, rows: list[object], durable: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for item in rows:
            if is_dataclass(item):
                item = asdict(item)
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
        if durable:
            f.flush()
            os.fsync(f.fileno())


def read_jsonl(path: str | Path) -> list[dict]:
    """Read JSONL; a final line cut off by a crash is ignored, a damaged earlier line is an error."""
    path = Path(path)
    if not path.exists():
        return []
    # Split on '\n' only: str.splitlines() also breaks on U+0085, U+2028 and U+2029, which JSON written
    # with ensure_ascii=False keeps unescaped inside strings (common in crawled text).
    lines = path.read_text(encoding='utf-8').split('\n')
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if number == len(lines):
                break
            raise ValueError(f'{path}:{number} is not valid JSON')
    return rows


def keep_rows(path: str | Path, key: str, keep: set[str]) -> int:
    """Rewrite a JSONL file keeping only rows whose `key` is in `keep` (drops rows of an interrupted item).
    Returns the number of dropped rows."""
    path = Path(path)
    if not path.exists():
        return 0
    rows = read_jsonl(path)
    kept = [r for r in rows if r.get(key) in keep]
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return len(rows) - len(kept)
