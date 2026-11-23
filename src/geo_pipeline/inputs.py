"""Validated JSONL contracts shared by data collection and pipeline execution."""
import hashlib
import json
from pathlib import Path
from .types import Document


def load_cases(path: str, docs: list[Document]) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').split('\n') if line.strip()]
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


def load_queries(path: str, docs: list[Document], field: str = 'query') -> dict[str, str]:
    """doc_id -> the row's query. field='topic' reads the topic instead: topic-prompt rows carry no question."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').split('\n') if line.strip()]
    result = {}
    for row in rows:
        key, query = row.get('doc_id'), row.get(field)
        if not isinstance(key, str) or key in result:
            raise ValueError('Query mappings require unique string doc_id values')
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Query mappings require nonempty queries' if field == 'query' else
                             f'Query mappings require a nonempty {field}')
        result[key] = query
    if set(result) != {d.doc_id for d in docs}:
        raise ValueError('Query mappings must match the training document IDs exactly')
    return result


def load_query_rows(path: str, docs: list[Document], field: str = 'query') -> dict[str, dict]:
    """Full query rows by doc_id (query_id, topic_id, intent when present), validated like load_queries."""
    load_queries(path, docs, field)
    return {row['doc_id']: row for row in (json.loads(line) for line in
                                            Path(path).read_text(encoding='utf-8').split('\n') if line.strip())}


def validate_splits(train: list[Document], test: list[Document]) -> None:
    if {d.doc_id for d in train} & {d.doc_id for d in test}:
        raise ValueError('Train and test document IDs overlap')
    # Hash the normalized text so large corpora are compared without holding a second copy of every text.
    normalize = lambda d: hashlib.sha1(' '.join(d.text.lower().split()).encode('utf-8')).digest()
    if {normalize(d) for d in train} & {normalize(d) for d in test}:
        raise ValueError('Train and test document text overlaps')
    for docs, expected in ((train, 'train'), (test, 'test')):
        if any(d.metadata.get('split', expected) != expected for d in docs):
            raise ValueError(f'Unexpected split metadata in {expected} documents')
