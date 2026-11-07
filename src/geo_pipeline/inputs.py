"""Validated JSONL contracts shared by data collection and pipeline execution."""
import json
from pathlib import Path
from .types import Document


def load_cases(path: str, docs: list[Document]) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    known = {d.doc_id for d in docs}
    seen = set()
    for row in rows:
        case_id = row.get('case_id')
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
            raise ValueError('Cases require unique nonempty case_id values')
        seen.add(case_id)
        if not isinstance(row.get('query'), str) or not row['query'].strip():
            raise ValueError(f'{case_id}: query must be nonempty')
        ids = row.get('target_ids')
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            raise ValueError(f'{case_id}: target_ids must be a nonempty string list')
        if len(ids) != len(set(ids)) or not set(ids) <= known:
            raise ValueError(f'{case_id}: unknown or duplicate target IDs')
    if not rows:
        raise ValueError('Case file must not be empty')
    return rows


def load_queries(path: str, docs: list[Document]) -> dict[str, str]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    result = {}
    for row in rows:
        key, query = row.get('doc_id'), row.get('query')
        if not isinstance(key, str) or key in result:
            raise ValueError('Query mappings require unique string doc_id values')
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Query mappings require nonempty queries')
        result[key] = query
    if set(result) != {d.doc_id for d in docs}:
        raise ValueError('Query mappings must match the training document IDs exactly')
    return result


def validate_splits(train: list[Document], test: list[Document]) -> None:
    if {d.doc_id for d in train} & {d.doc_id for d in test}:
        raise ValueError('Train and test document IDs overlap')
    normalize = lambda d: ' '.join(d.text.lower().split())
    if {normalize(d) for d in train} & {normalize(d) for d in test}:
        raise ValueError('Train and test document text overlaps')
    for docs, expected in ((train, 'train'), (test, 'test')):
        if any(d.metadata.get('split', expected) != expected for d in docs):
            raise ValueError(f'Unexpected split metadata in {expected} documents')
