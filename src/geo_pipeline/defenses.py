from __future__ import annotations
from .types import Document

class Defense:
    """Interface for Shield reranker / guard / prompt defenses."""
    def filter_documents(self, query: str, docs: list[Document]) -> list[Document]:
        return docs

class SyntheticMarkerFilter(Defense):
    """Sanity-check filter; NOT a meaningful defense against attacks."""
    def __init__(self, marker: str):
        self.marker = marker

    def filter_documents(self, query: str, docs: list[Document]) -> list[Document]:
        return [d for d in docs if self.marker not in d.text]

# TODO: insert real defenses before reranking or generation, and report
# both attack reduction and the effect on benign/clean GEO queries.
