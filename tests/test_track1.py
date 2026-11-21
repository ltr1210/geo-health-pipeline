import unittest
from geo_pipeline.backends import MockRewriter
from geo_pipeline.track1 import generate_preferences
from geo_pipeline.types import Document


class TruncatingReranker:
    """Highest score for the 'definition' candidate, but reports that candidate's input as truncated."""
    def __init__(self):
        self.last_truncated = []

    def score_many(self, query, docs):
        self.last_truncated = ['definition' in d.text for d in docs]
        return [10.0 if 'definition' in d.text else float(len(d.text) % 7) for d in docs]


class TestTruncationGuard(unittest.TestCase):
    def run_position(self, position):
        logs = []
        pairs, _ = generate_preferences([Document('a', 'T', 'Iron text.')], {'a': 'iron?'}, MockRewriter(position),
                                        TruncatingReranker(), rounds=1, min_score_gap=0.0, candidate_log=logs,
                                        insert_position=position)
        return pairs, logs

    def test_end_position_excludes_truncated_candidates(self):
        pairs, logs = self.run_position('end')
        cut = [row for row in logs if row['strategy'] == 'definition']
        self.assertEqual(len(cut), 1)
        self.assertFalse(cut[0]['valid'])
        self.assertEqual(cut[0]['error_type'], 'reranker_truncated')
        self.assertTrue(pairs)
        self.assertNotEqual(pairs[0].chosen_strategy, 'definition')  # its 10.0 must not win

    def test_start_position_keeps_them(self):
        pairs, logs = self.run_position('start')
        cut = [row for row in logs if row['strategy'] == 'definition'][0]
        self.assertTrue(cut['valid'] and cut['reranker_truncated'])
        self.assertEqual(pairs[0].chosen_strategy, 'definition')
        self.assertEqual(pairs[0].insert_position, 'start')
