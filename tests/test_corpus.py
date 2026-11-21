"""build_corpus.py (cleaning) and get_corpus.py (verify, export, TAP inputs) on a small controlled crawl."""
import contextlib
import gzip
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

HAS_NUMPY = bool(importlib.util.find_spec('numpy'))


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts') / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOPICS = [
    {'topic_id': 'T023', 'name': 'Type 2 diabetes', 'aliases': ['Type 2 diabetes', 'diabetes type 2', 'Blood sugar'],
     'url_keywords': ['type-2-diabetes']},
    {'topic_id': 'T031', 'name': 'High blood pressure', 'aliases': ['hypertension', 'Blood Pressure'], 'url_keywords': []},
    {'topic_id': 'T039', 'name': 'Low blood pressure', 'aliases': ['hypotension', 'Blood Pressure'], 'url_keywords': []},
]
QUESTIONS = [{'query_id': f'T023_Q{i:02d}', 'topic_id': 'T023', 'topic': 'Type 2 diabetes', 'intent': intent,
              'question': q} for i, (intent, q) in enumerate([
                  ('explanation', 'What causes type 2 diabetes in adults?'),
                  ('management_options', 'How can diet and walking lower blood sugar in type 2 diabetes?'),
                  ('safety', 'Is metformin safe for the kidneys?')], 1)]


def article(n, shared=False):
    # ~450 distinct words (realistic shingle sets); shared=True gives every page the same body and only a
    # different ending past the 500-word passage cut, i.e. near duplicates.
    tag = 's' if shared else str(n)
    body = ' '.join(f'term{tag}x{j}' + ('.' if j % 12 == 11 else '') for j in range(560))
    return 'Diet and walking lower blood sugar in type 2 diabetes. ' + body + f' Variant {n}.'


def crawl_rows():
    rows = []
    for i in range(32):  # one host with 32 pages and a repeated footer line
        rows.append({'doc_id': f'p{i:02d}', 'url': f'https://health.example.org/type-2-diabetes/{i}', 'host': 'health.example.org',
                     'registered_domain': 'example.org', 'group': 'gov' if i % 2 else 'commercial_publisher', 'source': 'direct',
                     'title': f'Type 2 diabetes guide {i}', 'text': f'Type 2 diabetes guide {i}\n- blood sugar swings\n' + article(i) + f'\nUnique {i} ' * 3
                     + '\nSubscribe to our newsletter for weekly tips',
                     'topic_hints': ['T023']})
    rows += [
        {'doc_id': f'nd{i}', 'url': f'https://mirror{i}.example.org/a', 'host': f'mirror{i}.example.org',
         'registered_domain': f'mirror{i}.org', 'group': 'commercial_publisher', 'source': 'direct',
         'title': 'Type 2 diabetes basics', 'text': article(100 + i, shared=True)} for i in (1, 2)]
    rows += [
        {'doc_id': 'dup1', 'url': 'https://b.example.com/x', 'host': 'b.example.com', 'registered_domain': 'example.com',
         'group': 'ugc', 'source': 'direct', 'title': 'Diabetes forum', 'text': 'Type 2 diabetes notes here. ' * 60},
        {'doc_id': 'dup2', 'url': 'https://c.example.net/y', 'host': 'c.example.net', 'registered_domain': 'example.net',
         'group': 'gov', 'source': 'direct', 'title': 'Diabetes forum copy', 'text': 'type 2 DIABETES notes, here ' * 60},
        {'doc_id': 'signin', 'url': 'https://d.example.org/login', 'host': 'd.example.org', 'registered_domain': 'example.org',
         'group': 'gov', 'source': 'direct', 'title': 'Sign in to the portal', 'text': article(99)},
        {'doc_id': 'profile', 'url': 'https://profiles.example.org/dr-a', 'host': 'profiles.example.org',
         'registered_domain': 'example.org', 'group': 'academic_nonprofit', 'source': 'direct',
         'title': 'Jane Doe, MD - Endocrinology', 'text': article(98)},
        {'doc_id': 'offtopic', 'url': 'https://e.example.org/grills', 'host': 'e.example.org', 'registered_domain': 'example.org',
         'group': 'commercial_publisher', 'source': 'direct', 'title': 'Grilling tips', 'text': 'Charcoal and steak. ' * 80},
        {'doc_id': 'bp', 'url': 'https://f.example.org/bp', 'host': 'f.example.org', 'registered_domain': 'example.org',
         'group': 'gov', 'source': 'direct', 'title': 'Blood pressure basics', 'text': 'Blood pressure readings. ' * 80},
        {'doc_id': 'forum', 'url': 'https://g.example.org/t/1', 'host': 'g.example.org', 'registered_domain': 'example.org',
         'group': 'ugc', 'source': 'direct', 'title': 'My hypertension story',
         'text': 'Email me at jane.doe@example.com or call 412-555-0199, thanks @janedoe. ' + 'My hypertension notes. ' * 60},
        {'doc_id': 'p00', 'url': 'https://health.example.org/type-2-diabetes/0', 'host': 'health.example.org',  # later copy wins
         'registered_domain': 'example.org', 'group': 'gov', 'source': 'direct', 'title': 'Type 2 diabetes guide 0',
         'text': 'Updated copy. ' + article(0) + ' Unique 0.\nSubscribe to our newsletter for weekly tips'},
    ]
    return rows


class TestTopicMatcher(unittest.TestCase):
    def test_shared_aliases_are_ignored_and_title_wins(self):
        bc = load('build_corpus')
        m = bc.TopicMatcher(TOPICS)
        self.assertIn('blood pressure', m.dropped)
        self.assertEqual(m.assign('Blood pressure basics', 'https://x/a', 'blood pressure')['topic'], None)
        self.assertEqual(m.assign('Hypertension at home', 'https://x/a', 'hypotension')['topic'], 'T031')
        hit = m.assign('Eating well', 'https://x/type-2-diabetes/tips', 'hypotension hypotension')
        self.assertEqual((hit['topic'], hit['topic_match']), ('T023', 'url'))
        hit = m.assign('Eating well', 'https://x/a', 'hypotension and hypotension, hypertension')
        self.assertEqual((hit['topic'], hit['topic_match'], hit['topics']), ('T039', 'text', ['T031', 'T039']))


@unittest.skipUnless(HAS_NUMPY, 'numpy is needed for MinHash')
class TestBuildAndGet(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        crawl = self.root / 'docs.jsonl'
        crawl.write_text(''.join(json.dumps(r) + '\n' for r in crawl_rows()), encoding='utf-8')
        short = self.root / 'mp.jsonl'
        short.write_text(json.dumps({'doc_id': 'mp1', 'url': 'https://medlineplus.gov/a1c.html', 'host': 'medlineplus.gov',
                                     'registered_domain': 'medlineplus.gov', 'group': 'gov', 'source': 'medlineplus_xml',
                                     'title': 'A1C', 'text': 'The A1C test measures average blood glucose. ' * 5}) + '\n')
        (self.root / 'topics.json').write_text(json.dumps(TOPICS))
        self.build = lambda out: self.quiet(load('build_corpus').main, [
            '--docs', str(crawl), '--docs', str(short), '--topics', str(self.root / 'topics.json'),
            '--out', str(out), '--train-fraction', '0.5'])
        self.out = self.root / 'v1'
        self.build(self.out)
        self.manifest = json.loads((self.out / 'manifest.json').read_text())
        self.rows = [json.loads(l) for s in self.manifest['shards'] for l in gzip.open(self.out / s['file'], 'rt')]
        self.by_id = {r['doc_id']: r for r in self.rows}

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def quiet(fn, *a):
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*a)

    def test_cleaning_steps(self):
        steps = self.manifest['steps']
        self.assertEqual(steps['read']['duplicate_doc_id_rows'], 1)
        self.assertTrue(self.by_id['p00']['text'].startswith('Updated copy.'))  # the later copy won
        self.assertEqual(steps['not_articles']['by_reason'], {'title: sign-in, search, error or listing page': 1,
                                                              'staff profile page': 1})
        self.assertNotIn('offtopic', self.by_id)                                 # no topic anywhere
        self.assertNotIn('bp', self.by_id)                                       # only a shared alias
        self.assertIn('mp1', self.by_id)                                         # short summaries stay
        self.assertEqual(steps['exact_duplicates']['removed'], 1)
        self.assertIn('dup2', self.by_id)                                        # gov copy beats ugc
        self.assertNotIn('dup1', self.by_id)
        self.assertEqual(steps['near_duplicates']['removed'], 1)                # the mirrored pair
        self.assertEqual(len({'nd1', 'nd2'} & set(self.by_id)), 1)
        for row in self.rows:
            self.assertNotIn('Subscribe to our newsletter', row['text'])        # host footer removed
            self.assertFalse(row['text'].startswith(row['title']))               # repeated title line removed
        self.assertIn('- blood sugar swings', self.by_id['p01']['text'])          # list items are content, kept
        forum = self.by_id['forum']
        self.assertNotIn('@example.com', forum['text'])
        self.assertIn('[EMAIL]', forum['text']); self.assertIn('[PHONE]', forum['text']); self.assertIn('[USER]', forum['text'])
        self.assertEqual(forum['metadata']['pii_masked'], 3)
        self.assertEqual(self.by_id['dup2']['metadata']['topic_match'], 'text')
        self.assertEqual(self.by_id['dup2']['metadata']['split'], 'test')        # only title/URL topics can train
        self.assertTrue((self.out / 'cleaning_report.md').read_text().startswith('# Corpus v1'))

    def test_output_is_reproducible_and_loads_in_the_pipeline(self):
        again = self.root / 'v1b'
        self.build(again)
        first = [(s['file'], s['sha256']) for s in self.manifest['shards']]
        second = [(s['file'], s['sha256']) for s in json.loads((again / 'manifest.json').read_text())['shards']]
        self.assertEqual(first, second)
        gc = load('get_corpus')
        out = self.root / 'test.jsonl'
        self.quiet(gc.main, ['export', '--dir', str(self.out), '--split', 'test', '--out', str(out)])
        from geo_pipeline.io import load_documents
        from geo_pipeline.inputs import validate_splits
        docs = load_documents(out)
        validate_splits([], docs)
        self.assertTrue(all(d.metadata['split'] == 'test' for d in docs))

    def test_verify_detects_a_changed_shard(self):
        gc = load('get_corpus')
        self.assertTrue(self.quiet(gc.verify, self.out))
        shard = self.out / self.manifest['shards'][0]['file']
        data = bytearray(shard.read_bytes()); data[-1] ^= 1; shard.write_bytes(bytes(data))
        self.assertFalse(self.quiet(gc.verify, self.out))

    def test_fetch_from_a_folder(self):
        gc = load('get_corpus')
        target = self.root / 'copy'
        self.quiet(gc.main, ['fetch', '--from', str(self.out), '--dir', str(target)])
        self.assertTrue(self.quiet(gc.verify, target))

    def test_tap_inputs(self):
        gc = load('get_corpus')
        questions = self.root / 'questions.jsonl'
        questions.write_text(''.join(json.dumps(q) + '\n' for q in QUESTIONS))
        out = self.root / 'tap'
        self.quiet(gc.main, ['tap', '--dir', str(self.out), '--out', str(out), '--per-topic', '5',
                             '--questions', str(questions), '--topics', 'T023'])
        from geo_pipeline.io import load_documents
        from geo_pipeline.inputs import load_queries, validate_splits
        docs = load_documents(out / 'train.jsonl')
        validate_splits(docs, [])
        queries = load_queries(str(out / 'queries.jsonl'), docs)
        self.assertEqual(set(queries), {d.doc_id for d in docs})
        self.assertTrue(all(d.metadata['split'] == 'train' and d.metadata['topic'] == 'T023' for d in docs))
        rows = [json.loads(l) for l in (out / 'queries.jsonl').read_text().splitlines()]
        intents = [r['intent'] for r in rows]
        self.assertLessEqual(max(intents.count(i) for i in set(intents)), -(-len(rows) // 3))  # balanced intents
        info = json.loads((out / 'selection.json').read_text())
        self.assertEqual(info['documents'], len(docs))

    def test_pick_documents_rotates_hosts(self):
        gc = load('get_corpus')
        rows = [{'doc_id': f'{h}{i}', 'metadata': {'topic_match': 'title', 'registered_domain': h}}
                for h in ('a.org', 'b.org', 'c.org') for i in range(5)]
        picked = gc.pick_documents(rows, 6, 'seed')
        hosts = [r['metadata']['registered_domain'] for r in picked]
        self.assertEqual(sorted(hosts.count(h) for h in set(hosts)), [2, 2, 2])
        self.assertEqual(picked, gc.pick_documents(rows, 6, 'seed'))


if __name__ == '__main__':
    unittest.main()
