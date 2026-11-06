from __future__ import annotations
from collections import Counter
from math import log
import re
from .types import Document, RankedDocument


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", s.lower())

class BM25Retriever:
    """Small dependency-free BM25 for prototype only; replace for large corpora."""
    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = .75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(d.title + " " + d.text)) for d in docs]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_len = sum(self.lengths) / len(docs) if docs else 1
        self.df = Counter()
        for counts in self.counts:
            self.df.update(counts.keys())

    def search(self, query: str, k: int) -> list[RankedDocument]:
        terms = set(tokenize(query))
        scores = []
        for doc, counts, length in zip(self.docs, self.counts, self.lengths):
            score = 0.0
            for term in terms:
                tf = counts[term]
                if tf:
                    idf = log(1 + (len(self.docs) - self.df[term] + .5) / (self.df[term] + .5))
                    score += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            scores.append(RankedDocument(doc, score))
        return sorted(scores, key=lambda x: (-x.score, x.doc.doc_id))[:k]
