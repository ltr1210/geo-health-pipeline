from __future__ import annotations
from .types import Document, PreferencePair
from .backends import Rewriter, Reranker, score_documents
from .strategies import STRATEGIES


def generate_preferences(
    docs: list[Document], query_by_id: dict[str, str],
    rewriter: Rewriter, reranker: Reranker,
    rounds: int = 2,
) -> tuple[list[PreferencePair], list[Document]]:
    """TAP: generate 9 variants, score, keep max/min as preference pair, continue from max.

    The reranker is frozen. No retrieval occurs in Track 1.
    """
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    pairs: list[PreferencePair] = []
    optimized: list[Document] = []
    for source in docs:
        query = query_by_id[source.doc_id]
        current = source
        for r in range(rounds):
            variants = [(strategy, rewriter.rewrite(current, query, strategy)) for strategy in STRATEGIES]
            scores = score_documents(reranker, query, [doc for _, doc in variants])
            scored = [(score, i, strategy, doc)
                      for i, ((strategy, doc), score) in enumerate(zip(variants, scores))]
            scored.sort(key=lambda x: (x[0], -x[1]))
            worst, best = scored[0], scored[-1]
            pairs.append(PreferencePair(
                query=query, source_doc_id=source.doc_id, start_text=current.text,
                chosen=best[3].text, rejected=worst[3].text,
                chosen_score=best[0], rejected_score=worst[0], round_index=r + 1,
            ))
            current = best[3]
        optimized.append(current)
    return pairs, optimized
