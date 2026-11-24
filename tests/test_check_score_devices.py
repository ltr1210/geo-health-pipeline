"""scripts/check_score_devices.py: the cells it scores and the comparison (no model)."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts') / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cs = load('check_score_devices')


class CheckScoreDevicesTests(unittest.TestCase):
    def test_compare(self):
        result = cs.compare([1.0, 2.0, -3.0], [1.01, 2.0, -2.5], 0.2)
        self.assertEqual((result['cells'], result['over_tolerance'], result['ok']), (3, 1, False))
        self.assertAlmostEqual(result['max_diff'], 0.5)
        self.assertEqual(result['worst_cell'], 2)
        self.assertTrue(cs.compare([1.0], [1.1], 0.2)['ok'])
        self.assertTrue(cs.compare([], [], 0.2)['ok'])

    def test_cells_are_the_original_and_an_echo_under_the_reward_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'train.jsonl').write_text(json.dumps({'doc_id': 'd', 'title': 'T', 'text': 'Body text.',
                                                          'metadata': {'split': 'train'}}) + '\n', encoding='utf-8')
            (root / 'queries.jsonl').write_text(json.dumps({'doc_id': 'd', 'topic': 'X', 'reward_queries': [
                {'query_id': 'Q1', 'query': 'What is X?'}, {'query_id': 'Q2', 'query': 'Is X safe?'}]}) + '\n', encoding='utf-8')
            cells = cs.cells(root, 5, 500)
            self.assertEqual([q for q, _ in cells], ['What is X?', 'Is X safe?'] * 2)   # originals first, then echoes
            self.assertEqual([d.text for _, d in cells], ['Body text.', 'Body text.', 'What is X?\nBody text.',
                                                          'What is X?\nBody text.'])
            self.assertTrue(all(d.title == 'T' for _, d in cells))

    def test_score_all_calls_the_scorer_once_per_cell(self):
        seen = []

        class Fake:
            def score_many(self, query, docs):
                seen.append((query, len(docs)))
                return [1.0] * len(docs)
        self.assertEqual(cs.score_all(Fake(), [('a', object()), ('b', object())]), [1.0, 1.0])
        self.assertEqual(seen, [('a', 1), ('b', 1)])


if __name__ == '__main__':
    unittest.main()
