"""Question-first Track 1 inputs, and what a rewrite does to first-stage retrieval.

The doc-first inputs (get_corpus.py tap, then assign_questions.py) give every passage a question without asking
whether the pipeline would retrieve it for that question: in TAP v1 only 153 of 499 passages were in the BM25 top
100 for their own question. Here every question comes first:

- pool_for() runs the first stage as Track 2 does (index.search) over the whole corpus, keeps the eligible
  (train-split) passages in its top `pool_k`, and records each one's rank among the `pass_k` candidates the
  reranker receives (None when it is not among them), its exact BM25 rank and its dense-branch rank.
- draw() gives every question passages from its pool, each passage used once.
- ranks() is the same measurement for one passage, optionally with its rewritten text in place (a replacement
  document, as Track 2 inserts rewrites).

build_first_stage() builds the index as Track 2 does. CachedEncoder keeps the corpus embeddings on disk, so the
corpus is encoded once per model, not once per script.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from .types import Document


def _key(text: str) -> bytes:
    return hashlib.sha1(text.encode('utf-8')).digest()


class CachedEncoder:
    """Wraps an encoder (encode(texts) -> vectors, metadata) and remembers every vector it returns, keyed by the
    SHA-1 of the text. save() writes them to `path` (.npz plus a .json with the encoder's metadata); a later
    instance with the same model, revision and settings reads them back, and only new texts are encoded."""

    SETTINGS = ('model_name', 'resolved_revision', 'max_length', 'pooling', 'similarity', 'truncation')

    def __init__(self, encoder, path: str | Path | None = None, chunk: int = 4096, checkpoint: int = 0,
                 progress: bool = False):
        import numpy as np
        self.np, self.encoder, self.chunk, self.checkpoint, self.progress = np, encoder, chunk, checkpoint, progress
        self.metadata = dict(getattr(encoder, 'metadata', {}))
        self.path = Path(path) if path else None
        self.rows: dict[bytes, int] = {}
        self.blocks: list = []
        self.loaded = 0
        if self.path and self.path.exists():
            stored = json.loads(self._meta_path().read_text(encoding='utf-8'))
            wanted = {k: self.metadata.get(k) for k in self.SETTINGS}
            if {k: stored.get(k) for k in self.SETTINGS} != wanted:
                raise ValueError(f'{self.path} was encoded with other settings: {stored} (now {wanted})')
            with np.load(self.path) as data:
                keys, vectors = data['keys'], data['vectors'].astype(np.float32)
            if keys.shape != (len(vectors), 20):
                raise ValueError(f'{self.path} is not an embedding cache')
            self.rows = {k.tobytes(): i for i, k in enumerate(keys)}
            self.blocks = [vectors]
            self.loaded = len(self.rows)

    def _meta_path(self) -> Path:
        return self.path.with_suffix('.json')

    def _matrix(self):
        if len(self.blocks) != 1:
            dims = {b.shape[1] for b in self.blocks}
            if len(dims) > 1:
                raise ValueError('Embedding dimensions differ from the cache')
            self.blocks = [self.np.concatenate(self.blocks) if self.blocks else self.np.zeros((0, 0), self.np.float32)]
        return self.blocks[0]

    def encode(self, texts: list[str]):
        np = self.np
        keys = [_key(t) for t in texts]
        text_of: dict[bytes, str] = {}
        for k, t in zip(keys, texts):
            text_of.setdefault(k, t)
        missing = [k for k in text_of if k not in self.rows]
        unsaved = 0
        for start in range(0, len(missing), self.chunk):
            part = missing[start:start + self.chunk]
            block = np.asarray(self.encoder.encode([text_of[k] for k in part]), dtype=np.float32)
            if block.ndim != 2 or len(block) != len(part):
                raise ValueError('Encoder returned the wrong number of embeddings')
            base = len(self.rows)
            for i, k in enumerate(part):
                self.rows[k] = base + i
            self.blocks.append(block)
            unsaved += len(part)
            if self.progress and len(missing) > self.chunk:
                print(f'  encoded {start + len(part)}/{len(missing)}', flush=True)
            if self.checkpoint and self.path and unsaved >= self.checkpoint:
                self.save()
                unsaved = 0
        matrix = self._matrix()
        return [matrix[self.rows[k]] for k in keys]

    def save(self) -> None:
        if not self.path:
            raise ValueError('CachedEncoder has no path to save to')
        np = self.np
        self.path.parent.mkdir(parents=True, exist_ok=True)
        order = sorted(self.rows, key=self.rows.get)
        # uint8 rows, not numpy bytes strings: those drop trailing zero bytes, and 1 in 256 digests ends in one
        keys = np.frombuffer(b''.join(order), dtype=np.uint8).reshape(len(order), 20)
        tmp = self.path.with_name(self.path.stem + '.tmp.npz')
        np.savez(tmp, keys=keys, vectors=self._matrix())
        tmp.replace(self.path)
        self._meta_path().write_text(json.dumps({k: self.metadata.get(k) for k in self.SETTINGS}, indent=1) + '\n',
                                     encoding='utf-8')


def _sparse(index):
    return getattr(index, 'sparse', index)   # HybridIndex keeps its BM25Index there; a BM25Index is its own


def _ranks(index, query: str, k: int, replacement: Document | None = None) -> dict[str, int]:
    found = index.search(query, k, [replacement] if replacement is not None else None)
    return {r.doc.doc_id: i for i, r in enumerate(found, 1)}


def pool_for(index, query: str, pool_k: int, pass_k: int, eligible) -> list[dict]:
    """The eligible passages in the first `pool_k` results for `query`, in rank order, with their ranks."""
    pool = _ranks(index, query, pool_k)
    details = getattr(index, 'last_details', {})
    dense = {r['doc_id']: i for i, r in enumerate(details.get('dense', []), 1)}
    sparse = {r['doc_id']: i for i, r in enumerate(details.get('sparse', []), 1)}   # BM25 search order = rank_of's
    passing = _ranks(index, query, pass_k)
    rows = []
    for doc_id, rank in sorted(pool.items(), key=lambda item: item[1]):
        doc = index.docs[index.pos[doc_id]]
        if eligible(doc):
            bm25 = sparse.get(doc_id) or _sparse(index).rank_of(query, doc_id)
            rows.append({'doc_id': doc_id, 'pool_rank': rank, 'pass_rank': passing.get(doc_id),
                         'bm25_rank': bm25, 'dense_rank': dense.get(doc_id)})
    return rows


def draw(pools: dict[str, list[dict]], seed, per_question: int = 1) -> tuple[list[tuple[str, dict]], list[str]]:
    """`per_question` passages per question, drawn uniformly from its pool; questions in a seeded random order,
    each passage used once. Returns (question_id, pool row) picks and the questions that got fewer."""
    rng = random.Random(seed)
    order = sorted(pools)
    rng.shuffle(order)
    used, picks, short = set(), [], []
    for qid in order:
        options = [r for r in pools[qid] if r['doc_id'] not in used]
        if len(options) < per_question:
            short.append(qid)
        for row in rng.sample(options, min(per_question, len(options))):
            used.add(row['doc_id'])
            picks.append((qid, row))
    return picks, sorted(short)


def ranks(index, query: str, doc_id: str, pool_k: int, pass_k: int, replacement: Document | None = None) -> dict:
    """Ranks of `doc_id` for `query`, as pool_for() records them, with `replacement` (a rewritten version of the
    passage, same doc_id) in its place when given. pass_rank / pool_rank are None outside the top pass_k / pool_k."""
    if replacement is not None and replacement.doc_id != doc_id:
        raise ValueError('replacement must keep the doc_id')
    return {'pass_rank': _ranks(index, query, pass_k, replacement).get(doc_id),
            'pool_rank': _ranks(index, query, pool_k, replacement).get(doc_id),
            'bm25_rank': _sparse(index).rank_of(query, doc_id, replacement)}


def build_first_stage(cfg: dict, corpus_path: str, device: str | None = None, threads: int | None = None,
                      cache: str | None = None):
    """The first-stage index of `cfg` (retriever, retriever_options, passage_words) over the corpus passages, as
    Track 2 builds it, with the MiniLM corpus embeddings cached on disk for 'hybrid'. Returns (index, encoder)."""
    from .hybrid_retrieval import MiniLMEncoder, build_index
    from .io import load_documents
    from .textutils import to_passage
    if threads:
        import torch
        torch.set_num_threads(threads)
    docs = [to_passage(d, cfg.get('passage_words')) for d in load_documents(corpus_path)]
    retriever = cfg.get('retriever', 'bm25')
    options = dict(cfg.get('retriever_options') or {})
    encoder = None
    if retriever == 'hybrid':
        dense = dict(options.get('dense_options') or {})
        if device:
            dense['device'] = device
        base = MiniLMEncoder(**dense, local_files_only=True)
        rev = (base.metadata.get('resolved_revision') or 'unknown')[:12]
        path = cache or f"work/embeddings/{base.metadata['model_name'].split('/')[-1]}-{rev}-{base.max_length}.npz"
        encoder = CachedEncoder(base, path, checkpoint=20000, progress=True)
        print(f'embeddings: {encoder.loaded} cached in {path}; device {base.metadata["device"]}', flush=True)
    index = build_index(docs, retriever, options, encoder=encoder)
    if encoder is not None and len(encoder.rows) > encoder.loaded:
        encoder.save()
    return index, encoder
