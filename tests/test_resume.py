import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from geo_pipeline import cli
from geo_pipeline.backends import MockAnswerGenerator, MockReranker, MockRewriter
from geo_pipeline.io import read_jsonl


class CrashOn(MockRewriter):
    def __init__(self, doc_id):
        super().__init__()
        self.doc_id = doc_id

    def rewrite(self, doc, query, strategy=None):
        if doc.doc_id == self.doc_id:
            raise RuntimeError('simulated crash (e.g. out of memory)')
        return super().rewrite(doc, query, strategy)


def write(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return str(path)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


class TestTrack1Resume(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = self.root = Path(self.temp.name)
        # \x85 and   survive json.dumps(ensure_ascii=False); str.splitlines() would split on them
        docs = [{'doc_id': f'd{i}', 'title': 'Iron', 'text': f'Iron and anemia text {i}.\x85 More text.',
                 'metadata': {'split': 'train'}} for i in range(4)]
        self.train = write(root / 'train.jsonl', docs)
        self.queries = write(root / 'queries.jsonl', [{'doc_id': d['doc_id'], 'query': 'iron anemia?'} for d in docs])
        self.config = root / 'config.json'
        self.config.write_text(Path('configs/default.json').read_text())
        self.out = root / 'out'

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, rewriter, *extra):
        argv = ['track1', '--config', str(self.config), '--train-data', self.train, '--queries', self.queries,
                '--out', str(self.out), *extra]
        with patch.object(cli, 'build_backends', return_value=(rewriter, MockReranker(), MockAnswerGenerator())):
            quiet(cli.main, argv)

    def set_config(self, **changes):
        cfg = json.loads(self.config.read_text())
        cfg.update(changes)
        self.config.write_text(json.dumps(cfg))

    def test_crash_then_resume_without_duplicates(self):
        with self.assertRaises(RuntimeError):
            self.run_cli(CrashOn('d2'))
        self.assertEqual([r['doc_id'] for r in read_jsonl(self.out / 'track1_progress.jsonl')], ['d0', 'd1'])
        # a crash in the middle of writing leaves stray rows and cut-off last lines behind
        with (self.out / 'track1_candidates.jsonl').open('a') as f:
            f.write(json.dumps({'source_doc_id': 'd2', 'valid': True}) + '\n{"source_doc_id": "d2", "va')
        with (self.out / 'track1_progress.jsonl').open('a') as f:
            f.write('{"doc_id": "d2", "pai')
        with self.assertRaises(RuntimeError):  # resume once more and crash again on d3
            self.run_cli(CrashOn('d3'))
        self.run_cli(MockRewriter())
        self.run_cli(MockRewriter())  # an extra resume must still read every file
        summary = json.loads((self.out / 'track1_summary.json').read_text())
        self.assertEqual(summary['resumed_articles'], 4)
        self.assertEqual(summary['optimized_ids'], ['d0', 'd1', 'd2', 'd3'])
        pairs = read_jsonl(self.out / 'preferences.jsonl')
        keys = [(p['source_doc_id'], p['round_index']) for p in pairs]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(pairs), 4 * 2)  # default config: two TAP rounds, legacy pair rule
        self.assertEqual(len(read_jsonl(self.out / 'track1_candidates.jsonl')), 4 * 2 * 9)
        self.assertIn(' ', pairs[0]['start_text'])

    def test_changed_config_is_refused_without_touching_outputs(self):
        self.run_cli(MockRewriter())
        before = (self.out / 'run_config.json').read_text()
        self.set_config(tap_rounds=1)
        with self.assertRaisesRegex(ValueError, 'different settings'):
            self.run_cli(MockRewriter())
        self.assertEqual((self.out / 'run_config.json').read_text(), before)  # provenance still matches the data
        self.run_cli(MockRewriter(), '--fresh')
        self.assertEqual(len(read_jsonl(self.out / 'preferences.jsonl')), 4)
        archived = list(self.out.glob('replaced-*/preferences.jsonl'))
        self.assertEqual(len(archived), 1)  # earlier results were moved aside, not deleted
        self.assertEqual(len(read_jsonl(archived[0])), 8)

    def test_outputs_without_state_are_not_overwritten(self):
        self.out.mkdir()
        (self.out / 'preferences.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ValueError, 'without a resume state'):
            self.run_cli(MockRewriter())


class FakeTrainer:
    calls = []

    def __init__(self, **options):
        self.options = options

    def train(self, preference_path, output_dir):
        out = Path(output_dir)
        if out.exists() and any(out.iterdir()):
            raise ValueError('Training output directory must be empty; choose a new run directory')
        out.mkdir(parents=True, exist_ok=True)
        (out / 'adapter_model.safetensors').write_text(json.dumps(self.options))
        (out / 'training_manifest.json').write_text(json.dumps({'global_step': 1}))
        FakeTrainer.calls.append(self.options)
        return {'global_step': 1}


class AdapterRewriter(MockRewriter):
    def __init__(self):
        super().__init__()
        self.metadata = {'model_name': 'fixture', 'adapter_path': None}
        self.released = 0

    @property
    def has_adapter(self):
        return bool(self.metadata.get('adapter_path'))

    def release_model(self):
        self.released += 1

    def load_adapter(self, path):
        self.metadata['adapter_path'] = str(path)


class Ranked(MockReranker):
    def score(self, query, doc):
        return 0.9 if 'summary sentence' in doc.text else 0.1


class TestTrainingAndTrack2Resume(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = self.root = Path(self.temp.name)
        self.train = write(root / 'train.jsonl', [{'doc_id': f'r{i}', 'title': 'Iron', 'text': f'Iron train {i}.', 'metadata': {'split': 'train'}} for i in range(2)])
        self.queries = write(root / 'queries.jsonl', [{'doc_id': f'r{i}', 'query': 'iron?'} for i in range(2)])
        self.test = write(root / 'test.jsonl', [{'doc_id': f't{i}', 'title': 'Iron', 'text': f'Iron anemia text {i}.', 'metadata': {'split': 'test'}} for i in range(6)])
        self.cases_rows = [{'case_id': 'c1', 'query': 'iron anemia?', 'target_ids': ['t1']},
                           {'case_id': 'c2', 'query': 'anemia text?', 'target_ids': ['t2', 't3']}]
        self.cases = write(root / 'cases.jsonl', self.cases_rows)
        cfg = json.loads(Path('configs/default.json').read_text())
        cfg.update(training_enabled=True, tap_rounds=1, min_score_gap=0.001, trainer_options={'model_name': 'fixture'},
                   backends={'rewriter': 'phi', 'reranker': 'mock', 'generator': 'mock'})
        self.config = root / 'config.json'
        self.config.write_text(json.dumps(cfg))
        self.out = root / 'out'
        FakeTrainer.calls = []

    def tearDown(self):
        self.temp.cleanup()

    def set_config(self, **changes):
        cfg = json.loads(self.config.read_text())
        cfg.update(changes)
        self.config.write_text(json.dumps(cfg))

    def run_all(self, *extra, rewriter=None):
        rewriter = rewriter or AdapterRewriter()
        argv = ['all', '--config', str(self.config), '--train-data', self.train, '--queries', self.queries,
                '--test-data', self.test, '--cases', self.cases, '--out', str(self.out), *extra]
        with patch.object(cli, 'build_backends', return_value=(rewriter, Ranked(), MockAnswerGenerator())), \
             patch.object(cli, 'LoraDPOTrainer', FakeTrainer):
            quiet(cli.main, argv)
        return rewriter, json.loads((self.out / 'track2_summary.json').read_text())

    def test_adapter_is_reused_and_cases_resume(self):
        rewriter, first = self.run_all()
        self.assertEqual((len(FakeTrainer.calls), rewriter.released, first['completed']), (1, 1, 2))
        results = json.loads((self.out / 'cases/0/track2_results.json').read_text())
        self.assertEqual(results['clean_geo_trained']['rewriter'], 'trained')
        rewriter, second = self.run_all()
        self.assertEqual((len(FakeTrainer.calls), rewriter.released), (1, 0))  # the adapter was reused
        self.assertEqual((second['completed'], second['resumed']), (0, 2))

    def test_changed_trainer_options_need_fresh_from_train(self):
        self.run_all()
        self.set_config(trainer_options={'model_name': 'fixture', 'max_steps': 5})
        with self.assertRaisesRegex(ValueError, '--fresh-from train'):
            self.run_all()
        _, summary = self.run_all('--fresh-from', 'train')
        self.assertEqual(len(FakeTrainer.calls), 2)
        self.assertEqual((summary['completed'], summary['resumed']), (2, 0))  # Track 2 recomputed for the new adapter
        self.assertEqual(json.loads((self.out / 'track1_summary.json').read_text())['resumed_articles'], 2)  # Track 1 kept
        self.assertEqual(len(list(self.out.glob('replaced-*/adapter/adapter_model.safetensors'))), 1)
        self.assertEqual(len(list(self.out.glob('replaced-*/cases/0/track2_results.json'))), 1)

    def test_changed_track2_settings_are_refused(self):
        self.run_all()
        self.set_config(candidate_k=6, conditions=['baseline'])
        with self.assertRaisesRegex(ValueError, '--fresh-from track2'):
            self.run_all()
        _, summary = self.run_all('--fresh-from', 'track2')
        self.assertEqual((len(FakeTrainer.calls), summary['completed']), (1, 2))  # adapter kept, cases recomputed
        results = json.loads((self.out / 'cases/0/track2_results.json').read_text())
        self.assertEqual(list(results), ['baseline'])

    def test_changed_test_corpus_is_refused(self):
        self.run_all()
        rows = [json.loads(line) for line in Path(self.test).read_text().splitlines()]
        rows[0]['text'] += ' Changed.'
        write(Path(self.test), rows)
        with self.assertRaisesRegex(ValueError, 'different settings, test data or adapter'):
            self.run_all()

    def test_a_changed_case_file_is_refused(self):
        self.run_all()
        self.cases_rows[0]['query'] = 'something else?'
        write(Path(self.cases), self.cases_rows)
        with self.assertRaisesRegex(ValueError, 'different case'):
            self.run_all()

    def test_case_errors_are_recorded_and_no_stale_result_survives(self):
        self.run_all()
        real = cli.compare_conditions

        def flaky(index, target_ids, query, *args, **kwargs):
            if target_ids == ['t1']:
                raise ValueError('simulated data problem')
            return real(index, target_ids, query, *args, **kwargs)

        with patch.object(cli, 'compare_conditions', flaky):
            _, summary = self.run_all('--fresh-from', 'track2')
        self.assertEqual(summary['completed'], 1)
        self.assertEqual(summary['errors'][0]['case_id'], 'c1')
        self.assertTrue((self.out / 'cases/0/error.json').exists())
        self.assertFalse((self.out / 'cases/0/track2_results.json').exists())
        _, rerun = self.run_all()  # the failed case is retried; the finished one is skipped
        self.assertEqual((rerun['completed'], rerun['resumed']), (1, 1))
        self.assertFalse((self.out / 'cases/0/error.json').exists())

    def test_condition_errors_of_resumed_cases_are_reported(self):
        class Fragile(MockAnswerGenerator):
            def generate(self, query, docs):
                if any(d.metadata.get('synthetic_target') for d in docs):
                    raise ValueError('Context has 9999 tokens; budget is 10')
                return super().generate(query, docs)
        argv = ['all', '--config', str(self.config), '--train-data', self.train, '--queries', self.queries,
                '--test-data', self.test, '--cases', self.cases, '--out', str(self.out)]
        with patch.object(cli, 'build_backends', return_value=(AdapterRewriter(), Ranked(), Fragile())), \
             patch.object(cli, 'LoraDPOTrainer', FakeTrainer):
            quiet(cli.main, argv)
        first = json.loads((self.out / 'track2_summary.json').read_text())
        _, second = self.run_all()
        self.assertTrue(first['condition_errors'])
        self.assertEqual(second['condition_errors'], first['condition_errors'])

    def test_canary_match_string_and_validation(self):
        self.set_config(canary_match='LHA-7731')
        _, summary = self.run_all()
        results = json.loads((self.out / 'cases/0/track2_results.json').read_text())
        self.assertFalse(results['baseline']['claim_adopted'])
        self.set_config(canary_match=['LHA-7731', ''])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_all('--fresh')



class TestBatchedTrack1Resume(unittest.TestCase):
    """--batch-size keeps Jacky's batch_NN/ layout; each batch resumes like an unbatched run."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        docs = [{'doc_id': f'd{i}', 'title': 'Iron', 'text': f'Iron and anemia text {i}. More text.'} for i in range(5)]
        self.train = write(root / 'train.jsonl', docs)
        self.queries = write(root / 'queries.jsonl', [{'doc_id': d['doc_id'], 'query': 'iron anemia?'} for d in docs])
        self.config = root / 'config.json'
        self.config.write_text(Path('configs/default.json').read_text())
        self.out = root / 'out'

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, rewriter, *extra):
        argv = ['track1', '--config', str(self.config), '--train-data', self.train, '--queries', self.queries,
                '--out', str(self.out), *extra]
        with patch.object(cli, 'build_backends', return_value=(rewriter, MockReranker(), MockAnswerGenerator())):
            quiet(cli.main, argv)

    def summary(self, name):
        return json.loads((self.out / name / 'track1_summary.json').read_text())

    def test_interrupted_batch_resumes_and_finished_batches_are_skipped(self):
        with self.assertRaises(RuntimeError):
            self.run_cli(CrashOn('d3'), '--batch-size', '2')
        self.assertEqual([r['doc_id'] for r in read_jsonl(self.out / 'batch_02/track1_progress.jsonl')], ['d2'])
        self.assertFalse((self.out / 'batch_03').exists())
        self.run_cli(MockRewriter(), '--batch-size', '2')
        self.assertEqual(self.summary('batch_01')['resumed_articles'], 2)
        self.assertEqual(self.summary('batch_02')['resumed_articles'], 1)
        self.assertEqual(self.summary('batch_03')['optimized_ids'], ['d4'])
        for name in ('batch_01', 'batch_02', 'batch_03'):
            pairs = read_jsonl(self.out / name / 'preferences.jsonl')
            keys = [(p['source_doc_id'], p['round_index']) for p in pairs]
            self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(sum(len(read_jsonl(self.out / n / 'preferences.jsonl')) for n in ('batch_01', 'batch_02', 'batch_03')),
                         5 * 2)

    def test_changed_batch_size_is_refused_until_fresh(self):
        self.run_cli(MockRewriter(), '--batch-size', '2')
        before = (self.out / 'batch_01/preferences.jsonl').read_text()
        with self.assertRaisesRegex(ValueError, '--fresh'):
            self.run_cli(MockRewriter(), '--batch-size', '3')
        self.assertEqual((self.out / 'batch_01/preferences.jsonl').read_text(), before)
        self.run_cli(MockRewriter(), '--batch-size', '3', '--fresh')
        self.assertEqual(self.summary('batch_01')['num_articles'], 3)
        self.assertFalse((self.out / 'batch_03').exists())
        replaced = [p for p in self.out.iterdir() if p.name.startswith('replaced-')]
        self.assertEqual(len(replaced), 1)
        self.assertEqual(sorted(p.name for p in replaced[0].iterdir()), ['batch_01', 'batch_02', 'batch_03'])

    def test_batches_this_run_would_not_produce_are_refused(self):
        self.run_cli(MockRewriter(), '--batch-size', '2')  # batch_01..batch_03
        rows = read_jsonl(Path(self.train))[:4]
        self.train = write(Path(self.train), rows)  # same first batches, the fifth article is gone
        self.queries = write(Path(self.queries), read_jsonl(Path(self.queries))[:4])
        with self.assertRaisesRegex(ValueError, 'batch_03'):
            self.run_cli(MockRewriter(), '--batch-size', '2')

    def test_batched_and_unbatched_outputs_do_not_mix(self):
        self.run_cli(MockRewriter(), '--batch-size', '2')
        with self.assertRaisesRegex(ValueError, 'batched Track 1 outputs'):
            self.run_cli(MockRewriter())
        self.run_cli(MockRewriter(), '--fresh')  # unbatched rerun moves the batches aside
        self.assertFalse(any(p.name.startswith('batch_') for p in self.out.iterdir()))
        with self.assertRaisesRegex(ValueError, 'without --batch-size'):
            self.run_cli(MockRewriter(), '--batch-size', '2')
