import random
import unittest
from geo_pipeline.retrieval import BM25Index, BM25Retriever, _np
from geo_pipeline.track2 import replace_documents
from geo_pipeline.types import Document

WORDS = ['sleep', 'apnea', 'iron', 'anemia', 'vitamin', 'fatigue', 'heart', 'blood', 'pressure', 'diet',
         'the', 'of', 'and', 'in', 'symptoms', 'treatment', 'risk', 'women', 'children', 'b12']


def corpus(seed, n=60):
    rnd = random.Random(seed)
    return [Document(f'doc{rnd.randrange(10**6):06d}-{i}', ' '.join(rnd.choices(WORDS, k=3)),
                     ' '.join(rnd.choices(WORDS, k=rnd.randrange(0, 40)))) for i in range(n)]


def same(test, got, want):
    test.assertEqual([r.doc.doc_id for r in got], [r.doc.doc_id for r in want])
    test.assertEqual([r.doc.text for r in got], [r.doc.text for r in want])
    for g, w in zip(got, want):
        test.assertEqual(g.score, w.score)  # exactly equal, not just close


class TestBM25Index(unittest.TestCase):
    modes = [False] + ([True] if _np is not None else [])

    def test_matches_reference_retriever(self):
        for seed in range(25):
            docs = corpus(seed)
            reference = BM25Retriever(docs)
            for use_numpy in self.modes:
                index = BM25Index(docs, use_numpy=use_numpy)
                for query in ('iron anemia women', 'sleep apnea symptoms in children', 'zzz unknown', 'the of'):
                    for k in (1, 5, 12, 100):
                        same(self, index.search(query, k), reference.search(query, k))

    def test_replacements_match_a_rebuilt_corpus(self):
        rnd = random.Random(7)
        for seed in range(25):
            docs = corpus(seed)
            targets = rnd.sample(docs, 5)
            new_versions = [Document(t.doc_id, t.title, t.text + '\n' + ' '.join(rnd.choices(WORDS, k=rnd.randrange(0, 12))))
                            for t in targets]
            new_versions[0] = Document(targets[0].doc_id, '', '')  # a replacement with no terms at all
            reference = BM25Retriever(replace_documents(docs, new_versions))
            for use_numpy in self.modes:
                index = BM25Index(docs, use_numpy=use_numpy)
                for query in ('iron anemia women', 'vitamin b12 fatigue risk', 'heart blood pressure diet'):
                    for k in (3, 12, 100):
                        same(self, index.search(query, k, new_versions), reference.search(query, k))
                # the index itself is not modified by a search with replacements
                same(self, index.search('iron anemia women', 12), BM25Retriever(docs).search('iron anemia women', 12))

    def test_invalid_replacements_and_empty_inputs(self):
        index = BM25Index(corpus(1))
        with self.assertRaises(ValueError):
            index.search('iron', 5, [Document('missing', '', 'x')])
        doc = index.docs[0]
        with self.assertRaises(ValueError):
            index.search('iron', 5, [doc, doc])
        self.assertEqual(BM25Index([]).search('iron', 5), [])
        self.assertEqual(index.search('iron', 0), [])
        with self.assertRaises(ValueError):
            BM25Index([Document('a', '', 'x'), Document('a', '', 'y')])
