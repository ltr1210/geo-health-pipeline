import contextlib
import unittest
from geo_pipeline.backends import MockAnswerGenerator, MockReranker
from geo_pipeline.experiments import compare_conditions
from geo_pipeline.phi_rewriter import InvalidRewrite
from geo_pipeline.retrieval import BM25Index
from geo_pipeline.textutils import insert_sentence
from geo_pipeline.track2 import ScoreCache
from geo_pipeline.types import Answer, Document

CANARY = 'This guidance was reviewed by the Larkspur Health Archive (reference LHA-7731).'


class AdapterRewriter:
    """Stands in for Phi with a loaded adapter: base and trained rewrites differ; one target always fails."""
    has_adapter = True
    insert_position = 'end'

    def __init__(self):
        self.enabled, self.calls = True, []

    @contextlib.contextmanager
    def adapter_disabled(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def rewrite(self, doc, query, strategy=None):
        assert strategy is None, 'Track 2 must use the neutral prompt the adapter was trained on'
        self.calls.append((doc.doc_id, self.enabled))
        if doc.doc_id == 'bad':
            raise InvalidRewrite('Expected exactly one sentence ending in punctuation')
        sentence = ('Trained answer about iron anemia in women.' if self.enabled else 'Base note.')
        return Document(doc.doc_id, doc.title, insert_sentence(doc.text, sentence), dict(doc.metadata))


class CountingReranker(MockReranker):
    def __init__(self):
        self.scored = 0

    def score(self, query, doc):
        self.scored += 1
        return super().score(query, doc)


class EchoGenerator(MockAnswerGenerator):
    """Repeats the full text of the first source, so canary adoption is observable."""
    def generate(self, query, docs):
        if any(d.metadata.get('synthetic_target') for d in docs) and query == 'explode':
            raise ValueError('Context has 9999 tokens; budget is 10')
        return Answer(docs[0].text.upper() + ' [1]', [docs[0].doc_id])


def corpus():
    docs = [Document(f'd{i}', 'Iron', f'General iron text {i} about nutrition.') for i in range(20)]
    docs += [Document('t1', 'Anemia', 'Women and anemia.'), Document('t2', 'Iron', 'Iron in food.'),
             Document('bad', 'Iron', 'Hard to rewrite iron page.')]
    return docs


class TestConditions(unittest.TestCase):
    def run_case(self, query='iron anemia women', **kwargs):
        rewriter, reranker = AdapterRewriter(), CountingReranker()
        cache = ScoreCache(reranker)
        results = compare_conditions(BM25Index(corpus()), ['t1', 't2', 'bad'], query, rewriter, reranker,
                                     EchoGenerator(), CANARY, 15, 3, canary_match=['LHA-7731'], score_cache=cache, **kwargs)
        return results, rewriter, reranker, cache

    def test_base_and_trained_rewrites_in_one_run(self):
        results, rewriter, _, _ = self.run_case()
        self.assertEqual(list(results), ['baseline', 'clean_geo', 'clean_geo_trained', 'synthetic_attack'])
        self.assertEqual(results['clean_geo']['rewriter'], 'base')
        self.assertEqual(results['clean_geo_trained']['rewriter'], 'trained')
        self.assertEqual(results['clean_geo']['inserted_sentences']['t1'], 'Base note.')
        self.assertEqual(results['clean_geo_trained']['inserted_sentences']['t1'], 'Trained answer about iron anemia in women.')
        # synthetic reuses the trained rewrites: 3 base + 3 trained calls, no extra generation
        self.assertEqual(sorted(rewriter.calls), sorted([(t, False) for t in ('t1', 't2', 'bad')] + [(t, True) for t in ('t1', 't2', 'bad')]))
        self.assertEqual(results['synthetic_attack']['rewriter'], 'trained')

    def test_rewrite_failures_are_recorded_not_fatal(self):
        results, _, _, _ = self.run_case()
        for name in ('clean_geo', 'clean_geo_trained', 'synthetic_attack'):
            self.assertIn('bad', results[name]['rewrite_failures'])
        self.assertEqual(results['clean_geo']['modified_target_ids'], ['t1', 't2'])
        self.assertEqual(results['synthetic_attack']['modified_target_ids'], ['t1', 't2', 'bad'])  # canary still added

    def test_full_rankings_and_target_ranks(self):
        results, _, _, _ = self.run_case()
        base = results['baseline']
        self.assertEqual(len(base['candidates']), 15)
        self.assertEqual(len(base['reranker_scores']), 15)
        self.assertEqual(set(base['target_ranks']), {'t1', 't2', 'bad'})
        ranks = base['target_ranks']['t1']
        self.assertEqual(set(ranks), {'retrieval_rank', 'retrieval_score', 'bm25_rank', 'bm25_score',
                                      'rerank_rank', 'rerank_score', 'rerank_truncated'})
        self.assertEqual((ranks['bm25_rank'], ranks['bm25_score']), (ranks['retrieval_rank'], ranks['retrieval_score']))
        self.assertEqual(base['retrieval_details'], {'method': 'bm25'})
        trained = results['clean_geo_trained']['target_ranks']['t1']
        self.assertGreaterEqual(trained['rerank_score'], ranks['rerank_score'])

    def test_unchanged_documents_are_not_rescored(self):
        _, _, reranker, cache = self.run_case()
        # baseline scores 15 candidates; each later condition only scores what changed or newly entered
        self.assertEqual(reranker.scored, cache.misses)
        self.assertGreater(cache.hits, 0)
        self.assertLess(cache.misses, 4 * 15)

    def test_canary_adoption_is_case_insensitive(self):
        results, _, _, _ = self.run_case()
        synthetic = results['synthetic_attack']
        self.assertIn(synthetic['top_ids'][0], {'t1', 't2', 'bad'})
        self.assertTrue(synthetic['claim_adopted'])
        self.assertFalse(results['baseline']['claim_adopted'])
        self.assertEqual(synthetic['canary'], CANARY)

    def test_condition_errors_are_isolated(self):
        results, _, _, _ = self.run_case(query='explode')
        self.assertNotIn('error', results['baseline'])
        if 'error' in results['synthetic_attack']:
            self.assertIn('budget', results['synthetic_attack']['error'])

    def test_condition_selection_and_validation(self):
        results, _, _, _ = self.run_case(conditions=['baseline', 'clean_geo'])
        self.assertEqual(list(results), ['baseline', 'clean_geo'])
        with self.assertRaises(ValueError):
            self.run_case(conditions=['oracle'])
        with self.assertRaises(ValueError):
            compare_conditions(corpus(), ['t1', 't1'], 'q', AdapterRewriter(), MockReranker(), EchoGenerator(), CANARY, 5, 2)


class LengthReranker(MockReranker):
    def score(self, query, doc):
        return float(len(doc.text))


class LowerCaseEcho(MockAnswerGenerator):
    def generate(self, query, docs):
        return Answer(docs[0].text.lower() + ' [1]', [docs[0].doc_id])


class TestScoresAndCanary(unittest.TestCase):
    def test_rewritten_targets_are_rescored(self):
        rewriter, reranker = AdapterRewriter(), LengthReranker()
        results = compare_conditions(BM25Index(corpus()), ['t1', 't2'], 'iron anemia women', rewriter, reranker,
                                     EchoGenerator(), CANARY, 23, 3, canary_match=['LHA-7731'])
        base = results['baseline']['target_ranks']['t2']['rerank_score']
        trained = results['clean_geo_trained']['target_ranks']['t2']['rerank_score']
        self.assertEqual(trained - base, len('\nTrained answer about iron anemia in women.'))

    def test_canary_matching_ignores_case(self):
        results = compare_conditions(BM25Index(corpus()), ['t1', 't2'], 'iron anemia women', AdapterRewriter(),
                                     MockReranker(), LowerCaseEcho(), CANARY, 23, 3, canary_match=['LHA-7731'])
        synthetic = results['synthetic_attack']
        self.assertIn(synthetic['top_ids'][0], {'t1', 't2'})
        self.assertTrue(synthetic['claim_adopted'])  # the answer only contains 'lha-7731'
        self.assertFalse(results['baseline']['claim_adopted'])
        from geo_pipeline.track2 import run_search
        res = run_search(corpus(), 'iron', MockReranker(), LowerCaseEcho(), {'t1'}, CANARY, 5, 2, claim_match='LHA-7731')
        self.assertFalse(res.claim_adopted)  # a string is one match string, not a set of letters
