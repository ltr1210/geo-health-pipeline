import json
import tempfile
import unittest
from pathlib import Path
from geo_pipeline.inputs import load_cases, load_queries, validate_splits
from geo_pipeline.types import Document
from geo_pipeline.backends import build_backends
from geo_pipeline.experiments import compare_conditions


class TestInputs(unittest.TestCase):
    def test_contracts(self):
        docs = [Document('a', 'Title', 'Training content')]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'rows.jsonl'
            path.write_text(json.dumps({'doc_id': 'a', 'query': 'A question?'}) + '\n')
            self.assertEqual(load_queries(str(path), docs), {'a': 'A question?'})
            path.write_text(json.dumps({'case_id': 'case1', 'query': 'Question?', 'target_ids': ['a']}) + '\n')
            self.assertEqual(load_cases(str(path), docs)[0]['case_id'], 'case1')
            path.write_text(json.dumps({'case_id': 'case1', 'query': 'Question?', 'target_ids': ['a', 'a']}) + '\n')
            with self.assertRaises(ValueError):
                load_cases(str(path), docs)

    def test_split_leakage(self):
        with self.assertRaises(ValueError):
            validate_splits([Document('a', '', 'Same text')], [Document('b', '', ' SAME  text ')])
        with self.assertRaises(ValueError):
            validate_splits([Document('a', '', 'Train')], [Document('a', '', 'Test')])

    def test_backend_selection(self):
        self.assertEqual(len(build_backends({'backends': {'reranker': 'mock'}})), 3)
        with self.assertRaises(ValueError):
            build_backends({'backends': {'reranker': 'unimplemented'}})

    def test_duplicate_targets(self):
        rewriter, reranker, generator = build_backends({})
        with self.assertRaises(ValueError):
            compare_conditions([Document('a', '', 'text')], ['a', 'a'], 'q',
                               rewriter, reranker, generator, '[MARKER]', 1, 1)
