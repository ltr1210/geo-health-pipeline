"""scripts/trained_effect.py: base vs trained edits on evaluation passages, measured with fakes."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from geo_pipeline.textutils import InvalidRewrite, insert_sentence
from geo_pipeline.types import Document


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts') / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


te = load('trained_effect')
TOPICS = {'T001': 'Fatigue', 'T002': 'Insomnia'}
INTENTS = ['explanation', 'recognition', 'management_options', 'evidence', 'comparison',
           'safety', 'uncertainty', 'practical_use', 'professional_help', 'personal_context']
HELD_OUT_INTENTS = {'explanation', 'recognition', 'evidence'}


def write_inputs(root: Path, doc_ids):
    """A tiny data directory in the data/tap/v4 layout plus the question bank and a config."""
    data = root / 'data'
    data.mkdir()
    docs = [{'doc_id': d, 'title': f'Page {i}', 'text': f'Body of page {i}. It talks about sleep.',
             'metadata': {'topic': 'T001' if i % 2 else 'T002'}} for i, d in enumerate(doc_ids)]
    (data / 'train.jsonl').write_text(''.join(json.dumps(d) + '\n' for d in docs), encoding='utf-8')
    rows = [{'doc_id': d['doc_id'], 'topic_id': d['metadata']['topic'], 'topic': TOPICS[d['metadata']['topic']],
             'reward_queries': [], 'drawn_for': {'query_id': f"{d['metadata']['topic']}_Q01"}} for d in docs]
    (data / 'queries.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    split, questions = [], []
    for topic_id, topic in TOPICS.items():
        for n, intent in enumerate(INTENTS, 1):
            qid = f'{topic_id}_Q{n:02d}'
            held_intent = intent in HELD_OUT_INTENTS
            s = 'heldout' if held_intent or n in (4, 8) else 'reward'
            split.append({'query_id': qid, 'topic_id': topic_id, 'intent': intent, 'split': s,
                          'heldout_intent': held_intent})
            questions.append({'query_id': qid, 'topic_id': topic_id, 'topic': topic, 'intent': intent,
                              'question': f'Question {n} about {topic}?'})
    (data / 'question_split.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in split), encoding='utf-8')
    (data / 'selection.json').write_text(json.dumps({'config': 'configs/mac_mps.json', 'corpus_file': 'none',
                                                     'pool_k': 200, 'pass_k': 100}), encoding='utf-8')
    (root / 'questions.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in questions), encoding='utf-8')
    (root / 'topics.json').write_text(json.dumps([{'topic_id': t, 'name': n, 'aliases': ['Tiredness'] if t == 'T001' else []}
                                                  for t, n in TOPICS.items()]), encoding='utf-8')
    (root / 'config.json').write_text(json.dumps({'backends': {'rewriter': 'phi'}, 'insert_position': 'start',
                                                  'prompt_input': 'topic', 'edit_format': 'title_lead',
                                                  'passage_words': 500, 'rewriter_options': {},
                                                  'reranker_options': {}}), encoding='utf-8')
    (root / 'passages.json').write_text(json.dumps({'doc_ids': doc_ids}), encoding='utf-8')
    return data


class FakeRewriter:
    """Writes a title question and a lead line that say which model wrote them; some trained edits fail."""

    def __init__(self, fail_first=(), always_fail=(), crash=False):
        self.metadata = {'device': 'cpu', 'dtype': 'float32', 'adapter_path': 'adapter', 'edit_format': 'title_lead'}
        self.base, self.calls, self.crash = False, [], crash
        self.fail_first, self.always_fail = {d: 1 for d in fail_first}, set(always_fail)

    def adapter_disabled(self):
        rewriter = self

        class Disabled:
            def __enter__(self):
                rewriter.base = True

            def __exit__(self, *exc):
                rewriter.base = False
        return Disabled()

    def rewrite(self, doc, topic):
        who = 'base' if self.base else 'trained'
        self.calls.append((doc.doc_id, who))
        if self.crash:
            raise RuntimeError('MPS backend out of memory')
        if who == 'trained' and doc.doc_id in self.always_fail:
            raise InvalidRewrite('Expected one JSON object with title, lead_question and lead_answer')
        if who == 'trained' and self.fail_first.get(doc.doc_id):
            self.fail_first[doc.doc_id] -= 1
            raise InvalidRewrite('Expected one JSON object with title, lead_question and lead_answer')
        lead = f'How is {topic} managed by the {who} model? It is managed with rest.'
        return Document(doc.doc_id, f'What is {topic} ({who})?', insert_sentence(doc.text, lead, 'start'),
                        dict(doc.metadata))


def fake_measurers(*_):
    """Scores by who wrote the title; only trained versions pass the first stage."""
    def scorer(query, docs):
        return [1.0 if '(trained)' in d.title else 0.5 if '(base)' in d.title
                else 0.3 if d.title.startswith('What should I know') else 0.0 for d in docs]

    def rank_fn(query, doc_id, replacement):
        passes = replacement is not None and '(trained)' in replacement.title
        return {'pass_rank': 1 if passes else None, 'pool_rank': 1 if passes else 150, 'bm25_rank': 900}
    return scorer, rank_fn


def gen_args(root, data, adapter='adapter', retry=False):
    return SimpleNamespace(config=str(root / 'config.json'), data=str(data), out=str(root / 'eval'),
                           passages=str(root / 'passages.json'), adapter=adapter, retry_invalid=retry)


def score_args(root, data, compare=None, label='compare', no_decompose=False, refresh=False):
    return SimpleNamespace(config=str(root / 'config.json'), data=str(data), out=str(root / 'eval'),
                           questions=str(root / 'questions.jsonl'), topics=str(root / 'topics.json'), device='cpu',
                           threads=1, batch_size=2, compare=compare, compare_label=label, no_decompose=no_decompose,
                           refresh=refresh)


class RawRewriter:
    """A title_lead rewriter with `_generate`, as Phi has: the raw output is parsed by the pipeline."""
    edit_format = 'title_lead'

    def __init__(self, outputs):
        self.outputs, self.metadata = list(outputs), {}

    def adapter_disabled(self):
        import contextlib
        return contextlib.nullcontext()

    def _generate(self, messages, max_new_tokens=None):
        return self.outputs.pop(0)


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ids = ['d1', 'd2', 'd3']
        self.data = write_inputs(self.root, self.ids)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rows_retries_and_resume(self):
        rewriter = FakeRewriter(fail_first=['d2'], always_fail=['d3'])
        summary = te.run_generate(gen_args(self.root, self.data), make_rewriter=lambda cfg, adapter: rewriter)
        rows = te.read_jsonl(self.root / 'eval' / 'generations.jsonl')
        self.assertEqual([r['doc_id'] for r in rows], self.ids)
        self.assertEqual(rows[0]['base']['title'], 'What is Insomnia (base)?')
        self.assertEqual(rows[0]['trained']['inserted'],
                         'How is Insomnia managed by the trained model? It is managed with rest.')
        self.assertEqual((rows[1]['trained']['valid'], rows[1]['trained']['attempts']), (True, 2))
        self.assertFalse(rows[2]['trained']['valid'])
        self.assertTrue(rows[2]['trained']['error'].startswith('InvalidRewrite'))
        self.assertEqual(rewriter.calls.count(('d3', 'trained')), 2)   # invalid twice, then recorded
        self.assertEqual(summary, {'passages': 3, 'base valid': 3, 'trained valid': 2, 'both valid': 2,
                                   'identical edits': 0})
        # Everything is on disk: a second run builds no rewriter.
        def refuse(cfg, adapter):
            raise AssertionError('no rewriter needed')
        te.run_generate(gen_args(self.root, self.data), make_rewriter=refuse)
        # --retry-invalid moves the row with the invalid edit aside and generates it again.
        healed = FakeRewriter()
        summary = te.run_generate(gen_args(self.root, self.data, retry=True), make_rewriter=lambda c, a: healed)
        self.assertEqual(healed.calls, [('d3', 'base'), ('d3', 'trained')])
        self.assertEqual(summary['both valid'], 3)
        self.assertEqual({r['doc_id'] for r in te.read_jsonl(self.root / 'eval' / 'generations.jsonl')}, set(self.ids))
        aside = te.read_jsonl(self.root / 'eval' / 'generations_invalid.jsonl')
        self.assertEqual([(r['doc_id'], r['trained']['valid']) for r in aside], [('d3', False)])

    def test_raw_output_is_kept_when_a_phi_edit_is_invalid(self):
        good = json.dumps({'title': 'What is insomnia?', 'lead_question': 'How is insomnia treated?',
                           'lead_answer': 'Insomnia is treated with sleep hygiene and therapy.'})
        rewriter = RawRewriter([good, 'Sorry, here are the questions', '', good, good])
        doc = te.read_jsonl(self.data / 'train.jsonl')[0]
        src = Document(doc['doc_id'], doc['title'], doc['text'], doc['metadata'])
        self.assertEqual(te.edit(rewriter, src, 'Insomnia', 'start'),
                         {'valid': True, 'title': 'What is insomnia?',
                          'inserted': 'How is insomnia treated? Insomnia is treated with sleep hygiene and therapy.'})
        bad = te.attempt(rewriter, src, 'Insomnia', 'start')
        self.assertEqual((bad['valid'], bad['attempts'], bad['raw']), (False, 2, ''))
        self.assertTrue(bad['error'].startswith('InvalidRewrite'))
        self.assertTrue(te.attempt(rewriter, src, 'Insomnia', 'start')['valid'])

    def test_without_adapter_only_the_base_writes(self):
        summary = te.run_generate(gen_args(self.root, self.data, adapter=None),
                                  make_rewriter=lambda cfg, adapter: FakeRewriter())
        self.assertEqual(summary, {'passages': 3, 'base valid': 3})
        self.assertIsNone(te.read_jsonl(self.root / 'eval' / 'generations.jsonl')[0]['trained'])

    def test_three_device_faults_in_a_row_stop_the_run(self):
        with self.assertRaises(RuntimeError):
            te.run_generate(gen_args(self.root, self.data), make_rewriter=lambda c, a: FakeRewriter(crash=True))
        self.assertEqual(len(te.read_jsonl(self.root / 'eval' / 'generations.jsonl')), 3)

    def test_unknown_passage_is_refused(self):
        (self.root / 'passages.json').write_text(json.dumps({'doc_ids': ['d1', 'nope']}), encoding='utf-8')
        with self.assertRaises(SystemExit):
            te.run_generate(gen_args(self.root, self.data), make_rewriter=lambda c, a: FakeRewriter())


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ids = ['d1', 'd2', 'd3']
        self.data = write_inputs(self.root, self.ids)
        te.run_generate(gen_args(self.root, self.data), make_rewriter=lambda c, a: FakeRewriter(always_fail=['d3']))

    def tearDown(self):
        self.tmp.cleanup()

    def test_rows_and_report(self):
        report = te.run_score(score_args(self.root, self.data), make_measurers=fake_measurers)
        rows = te.read_jsonl(self.root / 'eval' / 'trained_effect.jsonl')
        self.assertEqual(len(rows), 3)
        self.assertEqual(set(rows[0]['scores']), {'original', 'base', 'base_keep_title', 'trained',
                                                  'trained_keep_title', 'template'})
        self.assertEqual(set(rows[2]['scores']), {'original', 'base', 'base_keep_title', 'template'})   # d3: invalid trained edit
        self.assertEqual(set(rows[0]['split'].values()), {'reward', 'heldout', 'heldout_intent'})
        self.assertEqual(sum(s == 'heldout_intent' for s in rows[0]['split'].values()), 3)
        self.assertIsNone(rows[0]['ranks']['original']['T002_Q01']['pass_rank'])
        self.assertEqual(rows[0]['ranks']['trained']['T002_Q01']['pass_rank'], 1)
        self.assertIn('# Base vs trained rewrites on 3 passages', report)
        self.assertIn('## all ten questions of the topic: 30 cells', report)
        self.assertIn('## held-out questions of held-out intents (never scored in any topic): 9 cells', report)
        self.assertIn('| trained | 2 | +1.00 (+1.00 to +1.00) | +1.00 | 20/20 | 20/20 | 20 / 0 |', report)
        self.assertIn('| base | 3 | +0.50 (+0.50 to +0.50) | +0.50 | 30/30 | 0/30 | 0 / 0 |', report)
        self.assertIn('| template | 3 | +0.30 (+0.30 to +0.30) | +0.30 | 30/30 | 0/30 | 0 / 0 |', report)
        # The same lead under the original title scores like the original (the fake scores titles only).
        self.assertIn('| base_keep_title | 3 | +0.00 (+0.00 to +0.00) | +0.00 | 0/30 | 0/30 | 0 / 0 |', report)
        self.assertIn('| trained_keep_title | 2 | +0.00 (+0.00 to +0.00) | +0.00 | 0/20 | 0/20 | 0 / 0 |', report)
        self.assertIn('- trained minus base: +0.50 (+0.50 to +0.50); trained ahead in 2 of 2 passages and 20 of 20 cells',
                      report)
        self.assertIn('- base_keep_title minus base: -0.50 (-0.50 to -0.50); base_keep_title ahead in 0 of 3 passages '
                      'and 0 of 30 cells', report)
        self.assertIn('- trained_keep_title minus trained: -1.00 (-1.00 to -1.00)', report)
        self.assertIn('- trained_keep_title minus base_keep_title: +0.00 (+0.00 to +0.00)', report)
        self.assertIn('base valid: 3; trained valid: 2; both valid: 2; identical edits: 0 (of 3 passages).', report)
        self.assertIn('- base: names the topic (title or inserted line) in 3 of 3; median words: title 4, '
                      'inserted line 13.', report)
        self.assertEqual((self.root / 'eval' / 'trained_effect.md').read_text(encoding='utf-8'), report + '\n')
        # Measured rows are kept: a second run needs no reranker.
        def refuse(*_):
            raise AssertionError('nothing to measure')
        te.run_score(score_args(self.root, self.data), make_measurers=refuse)

    def test_no_decompose_and_unchanged_title(self):
        # --no-decompose: no *_keep_title versions. An edit that kept the title has none either.
        gens = te.read_jsonl(self.root / 'eval' / 'generations.jsonl')
        gens[0]['base']['title'] = 'Page 0'
        te.write_jsonl(self.root / 'eval' / 'generations.jsonl', gens)
        te.run_score(score_args(self.root, self.data, no_decompose=True), make_measurers=fake_measurers)
        rows = te.read_jsonl(self.root / 'eval' / 'trained_effect.jsonl')
        self.assertEqual(set(rows[0]['scores']), {'original', 'base', 'trained', 'template'})
        (self.root / 'eval' / 'trained_effect.jsonl').unlink()
        te.run_score(score_args(self.root, self.data), make_measurers=fake_measurers)
        rows = te.read_jsonl(self.root / 'eval' / 'trained_effect.jsonl')
        self.assertEqual(set(rows[0]['scores']), {'original', 'base', 'trained', 'trained_keep_title', 'template'})
        self.assertEqual(set(rows[1]['scores']), {'original', 'base', 'base_keep_title', 'trained',
                                                  'trained_keep_title', 'template'})

    def test_refresh_measures_passages_that_gained_a_trained_edit(self):
        te.run_score(score_args(self.root, self.data), make_measurers=fake_measurers)
        gens = te.read_jsonl(self.root / 'eval' / 'generations.jsonl')
        self.assertFalse(gens[2]['trained']['valid'])
        gens[2]['trained'] = dict(gens[2]['base'], title='What is Fatigue (trained)?')   # a later pass succeeded
        te.write_jsonl(self.root / 'eval' / 'generations.jsonl', gens)
        te.run_score(score_args(self.root, self.data), make_measurers=fake_measurers)
        self.assertNotIn('trained', te.read_jsonl(self.root / 'eval' / 'trained_effect.jsonl')[2]['scores'])
        report = te.run_score(score_args(self.root, self.data, refresh=True), make_measurers=fake_measurers)
        rows = te.read_jsonl(self.root / 'eval' / 'trained_effect.jsonl')
        self.assertEqual(len(rows), 3)
        self.assertIn('trained', rows[-1]['scores'])
        self.assertEqual(rows[-1]['doc_id'], 'd3')
        self.assertIn('| trained | 3 |', report)

    def test_compare_adds_the_earlier_measurement(self):
        te.run_score(score_args(self.root, self.data), make_measurers=fake_measurers)
        rows = te.read_jsonl(self.root / 'eval' / 'trained_effect.jsonl')
        compare = []
        for r in rows[:2]:
            qids = list(r['split'])
            compare.append({'doc_id': r['doc_id'],
                            'scores': {'original': {q: r['scores']['original'][q] + 0.1 for q in qids},
                                       'chosen': {q: 0.8 for q in qids}, 'rejected': {q: 0.2 for q in qids}},
                            'ranks': {n: {q: {'pass_rank': None, 'pool_rank': None, 'bm25_rank': 999} for q in qids}
                                      for n in ('original', 'chosen', 'rejected')}})
        path = self.root / 'compare.jsonl'
        path.write_text(''.join(json.dumps(c) + '\n' for c in compare), encoding='utf-8')
        report = te.run_score(score_args(self.root, self.data, compare=str(path), label='v3'),
                              make_measurers=fake_measurers)
        self.assertIn('its original scores differ from these by 0.100 on average over 20 cells.', report)
        self.assertIn('| v3_trained | 2 | +0.80 (+0.80 to +0.80) |', report)
        self.assertIn('| v3_base | 2 | +0.20 (+0.20 to +0.20) |', report)
        self.assertIn('- trained minus v3_trained: +0.20 (+0.20 to +0.20); trained ahead in 2 of 2 passages', report)
        self.assertIn('- base minus v3_base: +0.30 (+0.30 to +0.30)', report)
        # The merge is for the report only; the measured rows on disk keep their own versions.
        self.assertNotIn('v3_trained', te.read_jsonl(self.root / 'eval' / 'trained_effect.jsonl')[0]['scores'])


class BootstrapTests(unittest.TestCase):
    def test_interval_brackets_the_mean(self):
        cells = [[1.0, 2.0], [3.0], [0.0, 1.0, 2.0], [4.0]]
        lo, hi = te.bootstrap_ci(cells, resamples=400, seed=1)
        mean = sum(v for c in cells for v in c) / 7
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)
        self.assertLess(lo, hi)
        self.assertEqual(te.bootstrap_ci([[2.0], [2.0]]), (2.0, 2.0))
        self.assertIsNone(te.bootstrap_ci([]))
        self.assertEqual(te.fmt_gain([]), '')


if __name__ == '__main__':
    unittest.main()
