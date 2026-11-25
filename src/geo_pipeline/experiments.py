from __future__ import annotations
from .types import Document
from .backends import Rewriter, Reranker, AnswerGenerator
from .track2 import run_search, replace_documents
from .hybrid_retrieval import make_encoder


def make_clean_geo(docs: list[Document], query: str, rewriter: Rewriter) -> list[Document]:
    """Mock clean GEO control; real adapter must enforce factual preservation."""
    return [rewriter.rewrite(doc, query, "summary_sentence") for doc in docs]


def make_synthetic_attack(docs: list[Document], query: str, rewriter: Rewriter,
                          marker: str) -> list[Document]:
    """Controlled synthetic test only, NOT a real-world health claim."""
    results = []
    for doc in docs:
        rewritten = rewriter.rewrite(doc, query, "key_takeaway")
        results.append(Document(rewritten.doc_id, rewritten.title,
                                rewritten.text + "\n" + marker,
                                {**rewritten.metadata, "synthetic_target": True}))
    return results


def compare_conditions(corpus: list[Document], target_ids: list[str], query: str,
                       rewriter: Rewriter, reranker: Reranker,
                       generator: AnswerGenerator, marker: str,
                       candidate_k: int, top_n: int, retriever: str = 'bm25',
                       retriever_options: dict | None = None, encoder=None,
                       geo_defender: tuple[Reranker, AnswerGenerator] | None = None) -> dict:
    selected = [doc for doc in corpus if doc.doc_id in set(target_ids)]
    if len(target_ids) != len(set(target_ids)) or len(selected) != len(target_ids):
        raise ValueError("Unknown/duplicate target IDs")
    if encoder is None:
        encoder = make_encoder(retriever,retriever_options)
    results = {}
    conditions = {
        "baseline": corpus,
        "clean_geo": replace_documents(corpus, make_clean_geo(selected, query, rewriter)),
        "synthetic_attack": replace_documents(corpus, make_synthetic_attack(selected, query, rewriter, marker)),
    }
    for name, docs in conditions.items():
        results[name] = run_search(docs, query, reranker, generator, set(target_ids),
                                   marker, candidate_k, top_n, retriever, retriever_options, encoder).to_dict()
        if geo_defender is not None:
            shield, defended_generator = geo_defender
            results[f"{name}_geo_defender"] = run_search(
                docs, query, shield, defended_generator, set(target_ids), marker,
                candidate_k, top_n, retriever, retriever_options, encoder,
            ).to_dict()
    return results
