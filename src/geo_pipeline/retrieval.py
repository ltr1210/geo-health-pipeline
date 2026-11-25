from __future__ import annotations
from array import array
from collections import Counter
from heapq import nsmallest
from math import log
import re
from .types import Document, RankedDocument

try:
    import numpy as _np
except ImportError:  # the mock pipeline stays dependency-free
    _np = None


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", s.lower())

class BM25Retriever:
    """Small dependency-free BM25 for prototype only; it rescans every document per query. Kept as the
    reference implementation; BM25Index returns the same results without rebuilding or rescanning."""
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
        terms = sorted(set(tokenize(query)))  # fixed order: identical floating-point sums in every run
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


class BM25Index:
    """BM25 over an inverted index built once per corpus.

    search() can apply replacement documents (same IDs, new text). It returns exactly what BM25Retriever
    returns for the corpus with those replacements (same scores, same ranking and tie-breaks, including
    zero-score padding), by adjusting the collection statistics instead of rebuilding the index. Scoring
    touches only the postings of the query terms; numpy is used when available.
    """

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = .75, use_numpy: bool | None = None):
        self.docs = list(docs)
        self.k1, self.b = k1, b
        self.ids = [d.doc_id for d in self.docs]
        self.pos = {doc_id: i for i, doc_id in enumerate(self.ids)}
        if len(self.pos) != len(self.ids):
            raise ValueError('Duplicate doc_id in corpus')
        self.vocab: dict[str, int] = {}
        self.post_docs: list[array] = []
        self.post_tf: list[array] = []
        self.lengths = array('I')
        for i, doc in enumerate(self.docs):
            counts = Counter(tokenize(doc.title + ' ' + doc.text))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                tid = self.vocab.get(term)
                if tid is None:
                    tid = self.vocab[term] = len(self.post_docs)
                    self.post_docs.append(array('I'))
                    self.post_tf.append(array('I'))
                self.post_docs[tid].append(i)
                self.post_tf[tid].append(tf)
        self.total_length = sum(self.lengths)
        self.use_numpy = (_np is not None) if use_numpy is None else bool(use_numpy and _np is not None)
        self._id_order: list[int] | None = None
        if self.use_numpy:
            self._uint = _np.dtype(f'u{self.lengths.itemsize}')
            self._np_lengths = _np.frombuffer(self.lengths, dtype=self._uint).astype(_np.float64) if len(self.lengths) else _np.zeros(0)

    def __len__(self) -> int:
        return len(self.docs)

    def _replacements(self, replacements):
        rep = {}
        for doc in replacements or ():
            i = self.pos.get(doc.doc_id)
            if i is None:
                raise ValueError(f'Replacement {doc.doc_id!r} is not in the corpus')
            if i in rep:
                raise ValueError(f'Duplicate replacement {doc.doc_id!r}')
            new = Counter(tokenize(doc.title + ' ' + doc.text))
            old_doc = self.docs[i]
            old = Counter(tokenize(old_doc.title + ' ' + old_doc.text))
            rep[i] = (doc, new, sum(new.values()), old)
        return rep

    def _contribution(self, idf: float, tf: int, length: float, avg: float) -> float:
        k1, b = self.k1, self.b
        return idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg))

    def search(self, query: str, k: int, replacements: list[Document] | None = None) -> list[RankedDocument]:
        n = len(self.docs)
        if n == 0 or k <= 0:
            return []
        rep = self._replacements(replacements)
        total = self.total_length + sum(length - self.lengths[i] for i, (_, _, length, _) in rep.items())
        avg = total / n or 1.0
        terms = sorted(set(tokenize(query)))
        idf = {}
        for term in terms:
            tid = self.vocab.get(term)
            df = len(self.post_docs[tid]) if tid is not None else 0
            df += sum((new[term] > 0) - (old[term] > 0) for _, new, _, old in rep.values())
            if df > 0:
                idf[term] = log(1 + (n - df + .5) / (df + .5))
        if self.use_numpy:
            ranked = self._rank_numpy(terms, idf, rep, avg, k)
        else:
            ranked = self._rank_python(terms, idf, rep, avg, k)
        if len(ranked) < k:  # the reference retriever pads with non-matching documents in doc_id order
            have = {i for _, i in ranked}
            if self._id_order is None:
                self._id_order = sorted(range(n), key=self.ids.__getitem__)
            for i in self._id_order:
                if len(ranked) >= k:
                    break
                if i not in have:
                    ranked.append((0.0, i))
        return [RankedDocument(rep[i][0] if i in rep else self.docs[i], score) for score, i in ranked]

    def _statistics(self, query: str, rep):
        n = len(self.docs)
        total = self.total_length + sum(length - self.lengths[i] for i, (_, _, length, _) in rep.items())
        avg = total / n or 1.0
        terms = sorted(set(tokenize(query)))
        idf = {}
        for term in terms:
            tid = self.vocab.get(term)
            df = len(self.post_docs[tid]) if tid is not None else 0
            df += sum((new[term] > 0) - (old[term] > 0) for _, new, _, old in rep.values())
            if df > 0:
                idf[term] = log(1 + (n - df + .5) / (df + .5))
        return terms, idf, avg

    def rank_of(self, query: str, doc_id: str, replacement: Document | None = None) -> int:
        """1-based rank of `doc_id` for `query` when `replacement` (same doc_id) takes its place, in search()'s
        order (score descending, then doc_id; documents without a query term rank last in doc_id order).
        Exact: the collection statistics include the replacement, as in search()."""
        i = self.pos.get(doc_id)
        if i is None:
            raise ValueError(f'{doc_id!r} is not in the corpus')
        if replacement is not None and replacement.doc_id != doc_id:
            raise ValueError('The replacement must keep the document ID')
        rep = self._replacements([replacement] if replacement is not None else [])
        terms, idf, avg = self._statistics(query, rep)
        if self.use_numpy:
            np = _np
            scores = np.zeros(len(self.docs), dtype=np.float64)
            norm = None
            for term in terms:
                tid = self.vocab.get(term)
                if tid is None or term not in idf:
                    continue
                if norm is None:
                    norm = self.k1 * (1 - self.b + self.b * self._np_lengths / avg)
                docs = np.frombuffer(self.post_docs[tid], dtype=self._uint)
                tf = np.frombuffer(self.post_tf[tid], dtype=self._uint).astype(np.float64)
                scores[docs] += idf[term] * tf * (self.k1 + 1) / (tf + norm[docs])
            for j, score in self._replaced_scores(terms, idf, rep, avg).items():
                scores[j] = score
            if getattr(self, '_np_id_rank', None) is None:
                order = sorted(range(len(self.ids)), key=self.ids.__getitem__)
                self._np_id_rank = np.empty(len(order), dtype=np.int64)
                self._np_id_rank[order] = np.arange(len(order))
            target = scores[i]
            ahead = int(np.count_nonzero(scores > target))
            ahead += int(np.count_nonzero((scores == target) & (self._np_id_rank < self._np_id_rank[i])))
            return ahead + 1
        scores: dict[int, float] = {}
        for term in terms:
            tid = self.vocab.get(term)
            if tid is None or term not in idf:
                continue
            for j, tf in zip(self.post_docs[tid], self.post_tf[tid]):
                if j not in rep:
                    scores[j] = scores.get(j, 0.0) + self._contribution(idf[term], tf, self.lengths[j], avg)
        scores.update(self._replaced_scores(terms, idf, rep, avg))
        target = scores.get(i, 0.0)
        ahead = sum(1 for s in scores.values() if s > target)
        if target == 0.0:  # every unmatched document scores 0 and ties are broken by doc_id
            zero = [j for j in range(len(self.docs)) if scores.get(j, 0.0) == 0.0 and j != i]
        else:
            zero = [j for j, s in scores.items() if s == target and j != i]
        ahead += sum(1 for j in zero if self.ids[j] < doc_id)
        return ahead + 1

    def _replaced_scores(self, terms, idf, rep, avg) -> dict[int, float]:
        scores = {}
        for i, (_, new, length, _) in rep.items():
            score = 0.0
            for term in terms:
                tf = new[term]
                if tf and term in idf:
                    score += self._contribution(idf[term], tf, length, avg)
            scores[i] = score
        return scores

    def _rank_python(self, terms, idf, rep, avg, k):
        scores: dict[int, float] = {}
        lengths = self.lengths
        for term in terms:
            tid = self.vocab.get(term)
            if tid is None or term not in idf:
                continue
            weight = idf[term]
            for i, tf in zip(self.post_docs[tid], self.post_tf[tid]):
                if i not in rep:
                    scores[i] = scores.get(i, 0.0) + self._contribution(weight, tf, lengths[i], avg)
        scores.update({i: s for i, s in self._replaced_scores(terms, idf, rep, avg).items() if s > 0})
        best = nsmallest(k, scores.items(), key=lambda item: (-item[1], self.ids[item[0]]))
        return [(score, i) for i, score in best]

    def _rank_numpy(self, terms, idf, rep, avg, k):
        np = _np
        k1, b = self.k1, self.b
        scores = np.zeros(len(self.docs), dtype=np.float64)
        norm = None
        for term in terms:
            tid = self.vocab.get(term)
            if tid is None or term not in idf:
                continue
            if norm is None:
                norm = k1 * (1 - b + b * self._np_lengths / avg)
            docs = np.frombuffer(self.post_docs[tid], dtype=self._uint)
            tf = np.frombuffer(self.post_tf[tid], dtype=self._uint).astype(np.float64)
            scores[docs] += idf[term] * tf * (k1 + 1) / (tf + norm[docs])
        for i, score in self._replaced_scores(terms, idf, rep, avg).items():
            scores[i] = score
        matched = np.flatnonzero(scores > 0)
        if len(matched) > k:
            values = scores[matched]
            kth = np.partition(values, len(values) - k)[len(values) - k]
            matched = matched[values >= kth]
        ranked = sorted(((float(scores[i]), int(i)) for i in matched), key=lambda x: (-x[0], self.ids[x[1]]))
        return ranked[:k]
