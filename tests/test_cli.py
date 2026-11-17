import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from geo_pipeline import cli
from geo_pipeline.backends import MockRewriter, MockReranker, MockAnswerGenerator


class TestCombinedCLI(unittest.TestCase):
    def setup_run(self, root):
        cfg = json.loads(Path('configs/default.json').read_text())
        cfg.update(training_enabled=True, min_score_gap=0.001, tap_rounds=1,
                   backends={'rewriter': 'phi', 'reranker': 'mock', 'generator': 'mock'},
                   trainer_options={'model_name': 'fixture'})
        (root/'config.json').write_text(json.dumps(cfg))
        for split, text in [('train', 'Paris is the capital of France.'), ('test', 'Lyon is a city in France.')]:
            (root/f'{split}.jsonl').write_text(json.dumps({'doc_id': split, 'title': 'France', 'text': text, 'metadata': {'split': split}})+'\n')
        (root/'queries.jsonl').write_text(json.dumps({'doc_id': 'train', 'query': 'France?'})+'\n')
        (root/'cases.jsonl').write_text(json.dumps({'case_id': 'case', 'query': 'France?', 'target_ids': ['test']})+'\n')
        return ['geo-pipeline', 'all', '--config', str(root/'config.json'), '--out', str(root/'out'),
                '--train-data', str(root/'train.jsonl'), '--queries', str(root/'queries.jsonl'),
                '--test-data', str(root/'test.jsonl'), '--cases', str(root/'cases.jsonl')]

    def test_no_pairs_prevents_training_and_track2(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            argv = self.setup_run(root)
            rewriter = MockRewriter()
            rewriter.metadata = {'model_name': 'fixture'}
            with patch('sys.argv', argv), patch.object(cli, 'build_backends', return_value=(rewriter, MockReranker(), MockAnswerGenerator())), patch.object(cli, 'LoraDPOTrainer') as trainer:
                with self.assertRaisesRegex(ValueError, 'No usable preference pairs'):
                    cli.main()
                trainer.assert_not_called()
            self.assertFalse((root/'out/cases').exists())
            self.assertTrue((root/'out/track1_candidates.json').exists())

    def test_combined_training_requires_explicit_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.setup_run(root)
            argv = ['geo-pipeline', 'all', '--config', str(root/'config.json')]
            with patch('sys.argv', argv), contextlib.redirect_stderr(io.StringIO()), patch.object(cli, 'build_backends') as factory:
                with self.assertRaises(SystemExit):
                    cli.main()
                factory.assert_not_called()

    def test_mismatched_base_models_prevent_training(self):
        class Ranked:
            def score(self, query, doc):
                return 0.9 if 'summary sentence' in doc.text else 0.1
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            argv = self.setup_run(root)
            rewriter = MockRewriter()
            rewriter.metadata = {'model_name': 'different-base'}
            with patch('sys.argv', argv), patch.object(cli, 'build_backends', return_value=(rewriter, Ranked(), MockAnswerGenerator())), patch.object(cli, 'LoraDPOTrainer') as trainer:
                with self.assertRaisesRegex(ValueError, 'same base model'):
                    cli.main()
                trainer.assert_not_called()


class TestBatchedTrack1(unittest.TestCase):
    def setup_run(self, root, n_docs=4):
        cfg = json.loads(Path('configs/default.json').read_text())
        cfg.update(tap_rounds=1, min_score_gap=0.001)
        (root / 'config.json').write_text(json.dumps(cfg))
        docs_path = root / 'docs.jsonl'
        with docs_path.open('w') as f:
            for i in range(n_docs):
                row = {'doc_id': f'd{i}', 'title': 'Balanced meal information',
                       'text': f'General discussion of healthy meals, variety and nutrition. Entry {i}.'}
                f.write(json.dumps(row) + '\n')
        return docs_path

    def test_batches_write_separate_subdirectories(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs_path = self.setup_run(root, n_docs=4)
            argv = ['geo-pipeline', 'track1', '--config', str(root / 'config.json'),
                    '--data', str(docs_path), '--out', str(root / 'out'), '--batch-size', '2']
            with patch('sys.argv', argv):
                cli.main()
            for name in ('batch_01', 'batch_02'):
                batch_dir = root / 'out' / name
                self.assertTrue((batch_dir / 'preferences.jsonl').exists())
                summary = json.loads((batch_dir / 'track1_summary.json').read_text())
                self.assertEqual(summary['num_articles'], 2)
            self.assertFalse((root / 'out' / 'batch_03').exists())

    def test_batch_size_rejected_for_track2(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs_path = self.setup_run(root, n_docs=2)
            argv = ['geo-pipeline', 'track2', '--config', str(root / 'config.json'),
                    '--data', str(docs_path), '--out', str(root / 'out'), '--batch-size', '1']
            with patch('sys.argv', argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    cli.main()
