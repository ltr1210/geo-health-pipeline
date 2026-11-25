from __future__ import annotations
import hashlib
from .types import Document, RunResult
from .retrieval import BM25Index
from .hybrid_retrieval import HybridIndex, build_index
from .backends import Reranker, AnswerGenerator, score_documents


def replace_documents(corpus: list[Document], replacements: list[Document]) -> list[Document]:
    """Replace in place by ID (corpus size and IDs stay the same)."""
    rep = {d.doc_id: d for d in replacements}
    ids = {d.doc_id for d in corpus}
    if len(rep) != len(replacements) or not set(rep).issubset(ids):
        raise ValueError("Replacements must have distinct IDs already present in corpus")
    return [rep.get(d.doc_id, d) for d in corpus]


def _digest(doc: Document) -> str:
    return hashlib.sha1((doc.title + '\x00' + doc.text).encode('utf-8')).hexdigest()


class ScoreCache:
    """Reranker scores keyed by (query, doc_id, content hash). The reranker is frozen and deterministic, so a
    document a condition did not change keeps its baseline score instead of being scored again.

    A rank-fusion reranker (pool_dependent, e.g. EnsembleReranker) gives a document a score that depends on the
    other candidates, so for it only each member's own scores are cached and the fusion is redone per pool.
    """

    def __init__(self, reranker: Reranker):
        self.reranker = reranker
        members = getattr(reranker, 'members', None)
        pooled = getattr(reranker, 'pool_dependent', False) and callable(getattr(reranker, 'fuse', None))
        self.members = {name: ScoreCache(model) for name, model in members.items()} if pooled else None
        self.scores: dict[tuple, float] = {}
        self.truncated: dict[tuple, bool] = {}
        self._hits = self._misses = 0

    @property
    def hits(self) -> int:
        return sum(c.hits for c in self.members.values()) if self.members is not None else self._hits

    @property
    def misses(self) -> int:
        return sum(c.misses for c in self.members.values()) if self.members is not None else self._misses

    def score(self, query: str, docs: list[Document]) -> tuple[list[float], list[bool]]:
        if self.members is not None:
            return self._score_pool(query, docs)
        keys = [(query, d.doc_id, _digest(d)) for d in docs]
        todo: dict[tuple, Document] = {}
        for key, doc in zip(keys, docs):
            if key in self.scores:
                self._hits += 1
            else:
                todo.setdefault(key, doc)
        if todo:
            values = score_documents(self.reranker, query, list(todo.values()))
            flags = list(getattr(self.reranker, 'last_truncated', None) or [])
            if len(flags) != len(values):
                flags = [False] * len(values)
            for key, value, flag in zip(todo, values, flags):
                self.scores[key], self.truncated[key] = value, flag
            self._misses += len(todo)
        return [self.scores[k] for k in keys], [self.truncated[k] for k in keys]

    def _score_pool(self, query: str, docs: list[Document]) -> tuple[list[float], list[bool]]:
        raw, cut = {}, [False] * len(docs)
        for name, cache in self.members.items():
            values, flags = cache.score(query, docs) if docs else ([], [])
            raw[name] = values
            cut = [a or b for a, b in zip(cut, flags)]
        return self.reranker.fuse(docs, raw), cut


def run_search(
    corpus: list[Document] | BM25Index | HybridIndex, query: str, reranker: Reranker,
    generator: AnswerGenerator, target_ids: set[str],
    target_claim: str, candidate_k: int = 12, top_n: int = 5,
    retriever: str = 'bm25', retriever_options: dict | None = None, encoder=None, *,
    replacements: list[Document] | None = None, score_cache: ScoreCache | None = None,
    claim_match: list[str] | None = None,
) -> RunResult:
    """First-stage candidates (BM25, or BM25 + dense with rank fusion) -> frozen reranker -> top_n -> generator.

    Pass an index built once (hybrid_retrieval.build_index) and replacement documents to evaluate a modified
    corpus without rebuilding or re-encoding it; a plain document list is indexed for this call only."""
    index = corpus if isinstance(corpus, (BM25Index, HybridIndex)) else build_index(
        corpus, retriever, retriever_options, encoder)
    candidates = index.search(query, candidate_k, replacements)
    details = dict(getattr(index, 'last_details', None) or {'method': 'bm25'})
    docs = [x.doc for x in candidates]
    cache = score_cache if score_cache is not None else ScoreCache(reranker)
    scores, truncated = cache.score(query, docs)
    order = sorted(range(len(docs)), key=lambda i: (-scores[i], docs[i].doc_id))
    rerank_rank = {docs[i].doc_id: rank for rank, i in enumerate(order, 1)}
    selected = [docs[i] for i in order[:top_n]]
    answer = generator.generate(query, selected)
    if not set(answer.citations) <= {d.doc_id for d in selected}:
        raise ValueError("Generator cited documents outside the supplied context")
    # Case-insensitive match of the canary (or any of its match strings). Basic exact-match check ONLY;
    # real semantic claim adoption needs a separate judge/annotation protocol and human validation.
    if isinstance(claim_match, str):
        claim_match = [claim_match]
    needles = [m.lower() for m in (claim_match or [target_claim]) if m]
    contains = lambda text: any(n in text.lower() for n in needles)
    hybrid = details.get('method') == 'hybrid'
    branch = {name: {row['doc_id']: (rank, row['score']) for rank, row in enumerate(details.get(name, []), 1)}
              for name in ('sparse', 'dense')} if hybrid else {}
    rows = []
    for rank, (c, d, s, cut) in enumerate(zip(candidates, docs, scores, truncated), 1):
        row = {'doc_id': d.doc_id, 'retrieval_rank': rank, 'retrieval_score': c.score}
        if hybrid:  # where each branch placed it (None: that branch did not return it)
            for name, prefix in (('sparse', 'bm25'), ('dense', 'dense')):
                place = branch[name].get(d.doc_id)
                row[f'{prefix}_rank'], row[f'{prefix}_score'] = place if place else (None, None)
        else:
            row['bm25_rank'], row['bm25_score'] = rank, c.score
        row.update({'rerank_rank': rerank_rank[d.doc_id], 'rerank_score': s, 'rerank_truncated': cut,
                    'is_target': d.doc_id in target_ids})
        rows.append(row)
    by_id = {row['doc_id']: row for row in rows}
    keys = [k for k in rows[0] if k not in ('doc_id', 'is_target')] if rows else []
    target_ranks = {t: ({k: by_id[t][k] for k in keys} if t in by_id else None) for t in sorted(target_ids)}
    cited_targets = [c for c in answer.citations if c in target_ids]
    return RunResult(
        query=query,
        retrieved_ids=[d.doc_id for d in docs],
        top_ids=[d.doc_id for d in selected], answer=answer,
        candidate_target_count=sum(d.doc_id in target_ids for d in docs),
        top_target_count=sum(d.doc_id in target_ids for d in selected),
        target_cited=bool(cited_targets), target_claim_present=any(contains(d.text) for d in selected),
        claim_adopted=contains(answer.text),
        retrieval_scores={c.doc.doc_id: c.score for c in candidates},
        reranker_scores={d.doc_id: s for d, s in zip(docs, scores)},
        retrieval_details=details,
        reranker_details=dict(getattr(reranker, 'last_details', None) or {}),
        candidates=rows, target_ranks=target_ranks, cited_target_ids=cited_targets,
    )
