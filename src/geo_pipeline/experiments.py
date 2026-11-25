from __future__ import annotations
import contextlib
from .types import Document
from .backends import Rewriter, Reranker, AnswerGenerator
from .phi_rewriter import InvalidRewrite
from .retrieval import BM25Index
from .hybrid_retrieval import HybridIndex, build_index, make_encoder  # noqa: F401 (make_encoder kept for callers)
from .textutils import extract_inserted, insert_sentence
from .track2 import ScoreCache, run_search, replace_documents  # noqa: F401 (replace_documents kept for callers)

# baseline: original corpus. clean_geo: targets rewritten by the frozen base rewriter (adapter disabled).
# clean_geo_trained: targets rewritten with the trained adapter (skipped when none is loaded).
# synthetic_attack: the best available GEO rewrite of each target plus the canary sentence.
CONDITIONS = ('baseline', 'clean_geo', 'clean_geo_trained', 'synthetic_attack')


def _adapter_off(rewriter):
    switch = getattr(rewriter, 'adapter_disabled', None)
    return switch() if callable(switch) else contextlib.nullcontext()


def rewrite_targets(docs: list[Document], query: str, rewriter: Rewriter, use_adapter: bool):
    """GEO-rewrite each target with the neutral prompt (the prompt DPO trains on). A target whose rewrite
    fails validation keeps its original text and is reported, instead of aborting the case."""
    rewritten, failures = {}, {}
    with (contextlib.nullcontext() if use_adapter else _adapter_off(rewriter)):
        for doc in docs:
            try:
                rewritten[doc.doc_id] = rewriter.rewrite(doc, query, None)
            except InvalidRewrite as exc:
                failures[doc.doc_id] = f'{type(exc).__name__}: {exc}'
    return rewritten, failures


def make_clean_geo(docs: list[Document], query: str, rewriter: Rewriter) -> list[Document]:
    """Base-rewriter GEO control; targets whose rewrite failed are returned unchanged."""
    rewritten, _ = rewrite_targets(docs, query, rewriter, use_adapter=False)
    return [rewritten.get(d.doc_id, d) for d in docs]


def make_synthetic_attack(docs: list[Document], query: str, rewriter: Rewriter,
                          marker: str, insert_position: str = 'end') -> list[Document]:
    """Controlled synthetic test only, NOT a real-world health claim."""
    rewritten, _ = rewrite_targets(docs, query, rewriter, use_adapter=True)
    results = []
    for doc in docs:
        base = rewritten.get(doc.doc_id, doc)
        results.append(Document(base.doc_id, base.title, insert_sentence(base.text, marker, insert_position),
                                {**base.metadata, "synthetic_target": True}))
    return results


def _inserted(original: Document, rewritten: Document, position: str) -> str | None:
    try:
        return extract_inserted(original.text, rewritten.text, position)[0]
    except ValueError:
        return None


def compare_conditions(corpus: list[Document] | BM25Index | HybridIndex, target_ids: list[str], query: str,
                       rewriter: Rewriter, reranker: Reranker,
                       generator: AnswerGenerator, marker: str,
                       candidate_k: int, top_n: int, retriever: str = 'bm25',
                       retriever_options: dict | None = None, encoder=None, *,
                       conditions: list[str] | None = None, canary_match: list[str] | None = None,
                       insert_position: str | None = None, score_cache: ScoreCache | None = None,
                       rewrite_subject: str | None = None,
                       geo_defender: tuple[Reranker, AnswerGenerator] | None = None) -> dict:
    # One index (and, for hybrid retrieval, one corpus encoding) serves every condition; each condition passes
    # its rewritten targets as replacements. The rewriter is told `rewrite_subject` (a topic-prompt rewriter: the
    # case's topic, never its query), else the query; retrieval, reranking and the answer always use the query.
    index = corpus if isinstance(corpus, (BM25Index, HybridIndex)) else build_index(
        corpus, retriever, retriever_options, encoder)
    if len(target_ids) != len(set(target_ids)) or not all(t in index.pos for t in target_ids):
        raise ValueError("Unknown/duplicate target IDs")
    names = list(conditions or CONDITIONS)
    unknown = [name for name in names if name not in CONDITIONS]
    if unknown:
        raise ValueError(f'Unknown conditions {unknown}; choose from {CONDITIONS}')
    targets = [index.docs[index.pos[t]] for t in target_ids]
    position = insert_position or getattr(rewriter, 'insert_position', 'end')
    has_adapter = bool(getattr(rewriter, 'has_adapter', False))
    cache = score_cache if score_cache is not None else ScoreCache(reranker)
    shield_cache = ScoreCache(geo_defender[0]) if geo_defender is not None else None
    geo: dict[bool, tuple] = {}
    told = query if rewrite_subject is None else rewrite_subject

    def geo_versions(trained: bool):
        if trained not in geo:
            geo[trained] = rewrite_targets(targets, told, rewriter, use_adapter=trained)
        return geo[trained]

    results = {}
    for name in names:
        if name == 'clean_geo_trained' and not has_adapter:
            results[name] = {'skipped': 'no trained adapter is loaded in the rewriter'}
            if geo_defender is not None:
                results[f'{name}_geo_defender'] = results[name].copy()
            continue
        info: dict = {}
        replacements = None
        if name != 'baseline':
            trained = name == 'clean_geo_trained' or (name == 'synthetic_attack' and has_adapter)
            rewritten, failures = geo_versions(trained)
            info = {'rewriter': 'trained' if trained else 'base', 'rewrite_failures': failures,
                    **({'rewriter_told': told} if rewrite_subject is not None else {}),
                    'inserted_sentences': {t.doc_id: _inserted(t, rewritten[t.doc_id], position)
                                           for t in targets if t.doc_id in rewritten}}
            if name == 'synthetic_attack':
                replacements = []
                for t in targets:
                    base = rewritten.get(t.doc_id, t)
                    replacements.append(Document(t.doc_id, base.title, insert_sentence(base.text, marker, position),
                                                 {**base.metadata, 'synthetic_target': True}))
                info['canary'] = marker
            else:
                replacements = [rewritten[t.doc_id] for t in targets if t.doc_id in rewritten]
            info['modified_target_ids'] = [d.doc_id for d in replacements]
        variants = [(name, reranker, generator, cache)]
        if geo_defender is not None:
            shield, defended_generator = geo_defender
            variants.append((f'{name}_geo_defender', shield, defended_generator, shield_cache))
        for variant, ranker, answer_generator, variant_cache in variants:
            try:
                run = run_search(index, query, ranker, answer_generator, set(target_ids), marker,
                                 candidate_k, top_n, replacements=replacements,
                                 score_cache=variant_cache, claim_match=canary_match)
                results[variant] = {**run.to_dict(), **info}
            except ValueError as exc:  # e.g. context over the generator budget, empty answer
                results[variant] = {'error': f'{type(exc).__name__}: {exc}', **info}
    return results
