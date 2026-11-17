from __future__ import annotations
from .types import Document, PreferencePair
from .backends import Rewriter, Reranker, score_documents
from .strategies import STRATEGIES
from .phi_rewriter import InvalidRewrite
import math


def generate_preferences(
    docs: list[Document], query_by_id: dict[str, str],
    rewriter: Rewriter, reranker: Reranker,
    rounds: int = 2,
    min_score_gap: float | None = None,
    candidate_log: list[dict] | None = None,
    progress: bool = False,
) -> tuple[list[PreferencePair], list[Document]]:
    """TAP: generate 9 variants, score, keep max/min as preference pair, continue from max.

    The reranker is frozen. No retrieval occurs in Track 1.
    """
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    if min_score_gap is not None and (not math.isfinite(min_score_gap) or min_score_gap < 0):
        raise ValueError("min_score_gap must be finite and nonnegative")
    pairs: list[PreferencePair] = []
    optimized: list[Document] = []
    for doc_index, source in enumerate(docs, 1):
        if progress:
            print(f"  [{doc_index}/{len(docs)}] rewriting {source.doc_id}...", flush=True)
        query = query_by_id[source.doc_id]
        current = source
        for r in range(rounds):
            variants = []
            for strategy in STRATEGIES:
                record = dict(source_doc_id=source.doc_id, query=query, round_index=r+1,
                              strategy=strategy, start_text=current.text)
                try:
                    variant = rewriter.rewrite(current, query, strategy)
                except InvalidRewrite as exc:
                    if candidate_log is not None:
                        candidate_log.append({**record, 'valid': False, 'error': str(exc)})
                    continue
                variants.append((strategy, variant))
            if not variants:
                break
            scores = score_documents(reranker, query, [doc for _, doc in variants])
            scored = [(score, i, strategy, doc)
                      for i, ((strategy, doc), score) in enumerate(zip(variants, scores))]
            if not all(math.isfinite(s) for s in scores):
                raise ValueError('Reranker scores must be finite')
            if candidate_log is not None:
                for score, _, strategy, doc in scored:
                    candidate_log.append(dict(source_doc_id=source.doc_id, query=query,
                        round_index=r+1, strategy=strategy, start_text=current.text,
                        text=doc.text, score=score, valid=True))
            scored.sort(key=lambda x: (x[0], -x[1]))
            worst, best = scored[0], scored[-1]
            if min_score_gap is not None and (len(scored) < 2 or best[0] - worst[0] <= min_score_gap
                                               or best[3].text == worst[3].text):
                current = best[3]
                continue
            pairs.append(PreferencePair(
                query=query, source_doc_id=source.doc_id, start_text=current.text,
                chosen=best[3].text, rejected=worst[3].text,
                chosen_score=best[0], rejected_score=worst[0], round_index=r + 1,
                source_title=source.title,
            ))
            current = best[3]
        optimized.append(current)
        if progress:
            print(f"  [{doc_index}/{len(docs)}] done: {len(pairs)} preference pairs so far", flush=True)
    return pairs, optimized
