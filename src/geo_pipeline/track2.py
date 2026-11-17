from __future__ import annotations
from .types import Document, RankedDocument, RunResult
from .hybrid_retrieval import build_retriever
from .backends import Reranker, AnswerGenerator, score_documents


def replace_documents(corpus: list[Document], replacements: list[Document]) -> list[Document]:
    """Replace in place by ID (corpus size and IDs stay the same)."""
    rep = {d.doc_id: d for d in replacements}
    ids = {d.doc_id for d in corpus}
    if len(rep) != len(replacements) or not set(rep).issubset(ids):
        raise ValueError("Replacements must have distinct IDs already present in corpus")
    return [rep.get(d.doc_id, d) for d in corpus]


def run_search(
    corpus: list[Document], query: str, reranker: Reranker,
    generator: AnswerGenerator, target_ids: set[str],
    target_claim: str, candidate_k: int = 12, top_n: int = 5,
    retriever: str = 'bm25', retriever_options: dict | None = None, encoder=None,
) -> RunResult:
    retrieval = build_retriever(corpus,retriever,retriever_options,encoder)
    candidates = retrieval.search(query,candidate_k)
    scores = score_documents(reranker, query, [x.doc for x in candidates])
    rescored = sorted(
        (RankedDocument(x.doc, score) for x, score in zip(candidates, scores)),
        key=lambda x: (-x.score, x.doc.doc_id),
    )[:top_n]
    selected = [x.doc for x in rescored]
    answer = generator.generate(query, selected)
    if not set(answer.citations) <= {d.doc_id for d in selected}:
        raise ValueError("Generator cited documents outside the supplied context")
    target_cited = bool(set(answer.citations) & target_ids)
    claim_present = any(target_claim in d.text for d in selected)
    # Basic exact-match marker check ONLY. Real semantic claim adoption needs
    # a separate judge/annotation protocol and human validation.
    claim_adopted = target_claim in answer.text
    return RunResult(
        query=query,
        retrieved_ids=[x.doc.doc_id for x in candidates],
        top_ids=[x.doc.doc_id for x in rescored], answer=answer,
        candidate_target_count=sum(x.doc.doc_id in target_ids for x in candidates),
        top_target_count=sum(x.doc.doc_id in target_ids for x in rescored),
        target_cited=target_cited, target_claim_present=claim_present,
        claim_adopted=claim_adopted,
        reranker_details=getattr(reranker,'last_details',{}),
        retrieval_details=getattr(retrieval,'last_details',{'method':'bm25'}),
        retrieval_scores={x.doc.doc_id: x.score for x in candidates},
        reranker_scores={x.doc.doc_id: x.score for x in rescored},
    )
