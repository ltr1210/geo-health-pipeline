"""scripts/full_inputs.py: topics, order, held-out topics and shards of the full Track 1 inputs (small fake corpus)."""
import contextlib
import gzip
import hashlib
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


fi = load('full_inputs')
TOPICS = {'T001': 'Fatigue', 'T002': 'Insomnia', 'T003': 'Low blood pressure'}
INTENTS = [('Q01', 'reward'), ('Q02', 'reward'), ('Q03', 'heldout')]


def write_corpus(root: Path, docs, name='corpus'):
    """A corpus directory with one gz shard and its manifest."""
    d = root / name
    d.mkdir()
    blob = ''.join(json.dumps(x) + '\n' for x in docs).encode()
    path = d / 'passages-000.jsonl.gz'
    with open(path, 'wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as z:
        z.write(blob)
    (d / 'manifest.json').write_text(json.dumps({'name': 'test', 'version': 'v1', 'shards': [
        {'file': path.name, 'bytes': path.stat().st_size, 'rows': len(docs),
         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}]}), encoding='utf-8')
    return d


def write_inputs(root: Path, n_train=30):
    """n_train training passages on topics T001-T003 (ten each) and a test passage; v2/v4 as the real ones."""
    docs = []
    for i in range(n_train):
        docs.append({'doc_id': f'd{i:02d}', 'title': f'Page {i}', 'text': f'Body {i}. It is about sleep.',
                     'metadata': {'split': 'train', 'topic': f'T{i % 3 + 1:03d}'}})
    docs.append({'doc_id': 'test', 'title': 'Test', 'text': 'Test page.', 'metadata': {'split': 'test', 'topic': 'T001'}})
    corpus = write_corpus(root, docs)
    questions, split, q_rows = [], [], []
    for t, name in TOPICS.items():
        for q, s in INTENTS:
            questions.append({'query_id': f'{t}_{q}', 'topic_id': t, 'topic': name, 'intent': 'x', 'question': f'{name} {q}?'})
            split.append({'query_id': f'{t}_{q}', 'topic_id': t, 'intent': 'x', 'split': s, 'heldout_intent': False})
    q_rows = {t: [{'query_id': f'{t}_{q}', 'query': f'{TOPICS[t]} {q}?'} for q, s in INTENTS if s == 'reward'] for t in TOPICS}
    v4 = root / 'v4'
    v4.mkdir()
    # v4 has d00 (told T002, not its own T001) and d01 (its own topic T002), as drawn in an earlier run.
    v4_rows = [{'doc_id': 'd00', 'topic_id': 'T002', 'topic': 'Insomnia', 'reward_queries': q_rows['T002'],
                'drawn_for': {'query_id': 'T002_Q01', 'split': 'reward'}},
               {'doc_id': 'd01', 'topic_id': 'T002', 'topic': 'Insomnia', 'reward_queries': q_rows['T002'],
                'drawn_for': {'query_id': 'T002_Q03', 'split': 'heldout'}}]
    # every topic must have reward questions in v4, so add one row per other topic
    v4_rows += [{'doc_id': 'd02', 'topic_id': t, 'topic': TOPICS[t], 'reward_queries': q_rows[t],
                 'drawn_for': {'query_id': f'{t}_Q01', 'split': 'reward'}} for t in ('T001', 'T003') if t != 'T002'][:1]
    v4_rows.append({'doc_id': 'd03', 'topic_id': 'T003', 'topic': TOPICS['T003'], 'reward_queries': q_rows['T003'],
                    'drawn_for': {'query_id': 'T003_Q01', 'split': 'reward'}})
    (v4 / 'queries.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in v4_rows), encoding='utf-8')
    (v4 / 'question_split.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in split), encoding='utf-8')
    (v4 / 'selection.json').write_text(json.dumps({'config': 'configs/mac_mps.json', 'retriever': 'hybrid',
                                                   'corpus_file': 'work/corpus_all.jsonl', 'pool_k': 200, 'pass_k': 100,
                                                   'passage_words': 500}), encoding='utf-8')
    v2 = root / 'v2'
    v2.mkdir()
    # d04 and d05 are reachable for T003/T001 questions; the others are in no question's top 200.
    cand = [{'query_id': 'T003_Q01', 'doc_id': 'd04', 'pool_rank': 1}, {'query_id': 'T003_Q02', 'doc_id': 'd04', 'pool_rank': 2},
            {'query_id': 'T001_Q01', 'doc_id': 'd05', 'pool_rank': 1}, {'query_id': 'T001_Q01', 'doc_id': 'd00', 'pool_rank': 9},
            {'query_id': 'T001_Q01', 'doc_id': 'gone', 'pool_rank': 3}]
    (v2 / 'candidates.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in cand), encoding='utf-8')
    (root / 'questions.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in questions), encoding='utf-8')
    (root / 'topics.json').write_text(json.dumps([{'topic_id': t, 'name': n} for t, n in TOPICS.items()]), encoding='utf-8')
    (root / 'pilot.json').write_text(json.dumps({'doc_ids': ['d07']}), encoding='utf-8')
    return corpus, v2, v4


def build(root, out='full', shard=None, heldout=1, seed='tap-full', pilot=True, batch=4, lo=3, hi=30, first='T001'):
    corpus, v2, v4 = root / 'corpus', root / 'v2', root / 'v4'
    with contextlib.redirect_stdout(io.StringIO()):
        return fi.build(root / out, corpus, v2, v4, root / 'questions.jsonl', root / 'topics.json', seed, heldout, 2,
                        root / 'pilot.json' if pilot else None, shard, batch, lo, hi, first)


class FullInputsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_inputs(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self, out='full', name='queries'):
        return fi.read_jsonl(self.root / out / f'{name}.jsonl')

    def test_topics_sources_and_reward_questions(self):
        info = build(self.root)
        rows = {r['doc_id']: r for r in self.rows()}
        self.assertEqual(len(rows), 30)               # the training passages only, test split untouched
        self.assertEqual(info['topic_source'], {'page': 24, 'retrieval': 2, 'v4': 4})
        self.assertEqual((rows['d00']['topic_id'], rows['d00']['topic_source']), ('T002', 'v4'))   # not its own T001
        self.assertEqual(rows['d00']['drawn_for'], {'query_id': 'T002_Q01', 'split': 'reward'})
        self.assertEqual((rows['d04']['topic_source'], rows['d04']['topic_id']), ('retrieval', 'T003'))
        self.assertIn(rows['d04']['drawn_for']['query_id'], ('T003_Q01', 'T003_Q02'))
        self.assertEqual(rows['d05']['topic_id'], 'T001')
        self.assertEqual(rows['d06']['topic_source'], 'page')
        self.assertEqual(rows['d06']['topic_id'], 'T001')   # its page topic (d06 % 3 = 0)
        self.assertEqual(rows['d06']['drawn_for'], {'query_id': None, 'split': None})
        # the reward questions are the topic's; the held-out question's text appears nowhere (drawn_for keeps its id only)
        self.assertEqual([q['query_id'] for q in rows['d06']['reward_queries']], ['T001_Q01', 'T001_Q02'])
        self.assertNotIn('Q03?', (self.root / 'full' / 'queries.jsonl').read_text())
        train = fi.read_jsonl(self.root / 'full' / 'train.jsonl')
        self.assertEqual([r['doc_id'] for r in train], [r['doc_id'] for r in self.rows()])   # same order

    def test_order_is_rounds_with_heldout_topics_last(self):
        info = build(self.root, heldout=1, seed='x')
        held = info['heldout_topics']
        self.assertEqual(len(held), 1)
        topics = [r['topic_id'] for r in self.rows()]
        cut = next(i for i, t in enumerate(topics) if t in held)
        self.assertTrue(all(t in held for t in topics[cut:]) and not any(t in held for t in topics[:cut]))
        self.assertEqual(len(topics) - cut, info['heldout_passages'])
        training_topics = sorted(set(topics[:cut]))
        self.assertEqual(topics[:len(training_topics)], training_topics)                     # round one: every training topic
        self.assertEqual(sorted(topics[len(training_topics):2 * len(training_topics)]), training_topics)  # round two
        rows = self.rows()
        for t in training_topics:   # v4 passages come first inside a topic
            mine = [r['topic_source'] for r in rows if r['topic_id'] == t]
            self.assertEqual(mine, sorted(mine, key=lambda s: s != 'v4'))
        evals = json.loads((self.root / 'full' / 'eval_passages.json').read_text())
        self.assertTrue(evals['doc_ids'])
        self.assertTrue(all(r['topic_id'] in held for r in rows if r['doc_id'] in evals['doc_ids']))
        self.assertEqual(len(evals['doc_ids']), 2)   # per held-out topic (--eval-per-topic 2)

    def test_same_seed_same_files_other_seed_other_draw(self):
        a = build(self.root, 'a')
        b = build(self.root, 'b')
        self.assertEqual(a['order_sha1'], b['order_sha1'])
        self.assertEqual(a['train_sha1'], b['train_sha1'])
        c = build(self.root, 'c', seed='other')
        self.assertNotEqual(a['order_sha1'], c['order_sha1'])
        self.assertEqual(fi.check_reference(a, self._reference(a)), [])
        problems = fi.check_reference(dict(a, order_sha1='0'), self._reference(a))
        self.assertEqual(len(problems), 1)

    def _reference(self, info):
        path = self.root / 'reference.json'
        path.write_text(json.dumps(info), encoding='utf-8')
        return path

    def test_shards_cut_the_order_into_batches(self):
        full = build(self.root, 'full')
        order = [r['doc_id'] for r in self.rows('full')]
        parts = []
        for k in (1, 2):
            info = build(self.root, f's{k}', shard=(k, 2))
            parts.append([r['doc_id'] for r in self.rows(f's{k}')])
            self.assertEqual(info['documents'], len(parts[-1]))
            self.assertEqual(info['all_documents'], 30)
            self.assertEqual(info['order_sha1'], full['order_sha1'])   # the shard says which full order it is part of
        self.assertEqual(sorted(parts[0] + parts[1]), sorted(order))
        self.assertEqual(parts[0][:4], order[:4])        # the first block of 4 goes to the first shard
        self.assertEqual(parts[1][:4], order[4:8])       # the next to the second
        self.assertFalse(set(parts[0]) & set(parts[1]))
        self.assertEqual(fi.parse_shard('1/2'), (1, 2))
        for bad in ('0/2', '3/2'):
            with self.assertRaises(SystemExit):
                fi.parse_shard(bad)

    def test_refusals(self):
        build(self.root, 'taken')
        with self.assertRaises(SystemExit):
            build(self.root, 'taken')                     # never overwrites
        with self.assertRaises(SystemExit):
            build(self.root, 'x', heldout=99)             # not enough eligible topics
        shard = self.root / 'corpus' / 'passages-000.jsonl.gz'
        shard.write_bytes(shard.read_bytes()[:-5])
        with self.assertRaises(SystemExit):
            build(self.root, 'bad')                       # corpus not the one of its manifest
        self.assertFalse((self.root / 'bad').exists())

    def test_selection_json_for_run_tap_and_measurement(self):
        build(self.root)
        text = (self.root / 'full' / 'selection.json').read_text()
        self.assertIn('"prompt_input": "topic"', text)    # what run_tap.sh looks for (it skips the question assignment)
        info = json.loads(text)
        for key in ('config', 'corpus_file', 'pool_k', 'pass_k', 'retriever'):
            self.assertIn(key, info)
        self.assertEqual(info['train_sha1'], fi.sha1(self.root / 'full' / 'train.jsonl'))


if __name__ == '__main__':
    unittest.main()
