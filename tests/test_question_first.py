"""question_first: question-first selection, the embedding cache and ranks before/after a rewrite; then
select_by_retrieval.py and retrieval_effect.py end to end on a small BM25 corpus."""
import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from geo_pipeline.question_first import CachedEncoder, draw, pool_for, ranks
from geo_pipeline.retrieval import BM25Index
from geo_pipeline.types import Document

HAS_NUMPY = bool(importlib.util.find_spec('numpy'))


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path('scripts') / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Words:
    """Deterministic bag-of-words vectors that count what they encode."""
    def __init__(self, max_length=64):
        self.metadata = {'model_name': 'words', 'resolved_revision': 'r1', 'max_length': max_length,
                         'pooling': 'sum', 'similarity': 'cosine', 'truncation': 'right'}
        self.texts = 0

    def encode(self, texts):
        self.texts += len(texts)
        out = []
        for t in texts:
            v = [0.0] * 16
            for w in t.lower().split():
                v[hashlib.sha1(w.encode()).digest()[0] % 16] += 1.0
            v[15] += 0.5
            out.append(v)
        return out


TEXTS = [
    ('Walking after meals lowers blood sugar in type 2 diabetes.', 'train'),
    ('Type 2 diabetes care includes diet, walking and medicines that lower blood sugar.', 'train'),
    ('Blood sugar checks help people with diabetes see what walking does.', 'test'),
    ('High blood pressure is often treated with less salt and regular exercise.', 'train'),
    ('Sleep problems can make daytime fatigue worse.', 'train'),
    ('Diabetes education programs teach meal planning.', 'test'),
    ('Low blood pressure can cause dizziness when standing up.', 'train'),
    ('Regular walking improves fitness and mood.', 'train'),
]
DOCS = [Document(f'd{i}', f'Page {i}', text, {'split': split}) for i, (text, split) in enumerate(TEXTS)]
QUERY = 'Does walking lower blood sugar in type 2 diabetes?'


class TestCache(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, 'numpy')
    def test_encodes_each_text_once_and_round_trips(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'emb.npz'
            words = Words()
            cache = CachedEncoder(words, path, chunk=2)
            first = cache.encode(['a b', 'c d', 'a b'])
            self.assertEqual(words.texts, 2)
            cache.encode(['c d'])
            self.assertEqual(words.texts, 2)
            # numpy byte strings drop trailing zero bytes; a digest ending in one must still round-trip
            zero = next(t for t in (f'text {i}' for i in range(5000)) if hashlib.sha1(t.encode()).digest()[-1] == 0)
            cache.encode([zero])
            cache.save()
            again = Words()
            reloaded = CachedEncoder(again, path)
            self.assertEqual(reloaded.loaded, 3)
            vectors = reloaded.encode([zero, 'a b'])
            self.assertEqual(again.texts, 0)
            self.assertEqual(list(vectors[1]), list(first[0]))
            with self.assertRaises(ValueError):
                CachedEncoder(Words(max_length=32), path)


class TestSelection(unittest.TestCase):
    def test_pool_for_records_the_first_stage_ranks(self):
        index = BM25Index(DOCS)
        rows = pool_for(index, QUERY, 6, 3, lambda d: d.metadata['split'] == 'train')
        order = [r.doc.doc_id for r in index.search(QUERY, 6)]
        passing = [r.doc.doc_id for r in index.search(QUERY, 3)]
        self.assertEqual([r['doc_id'] for r in rows], [d for d in order if DOCS[int(d[1:])].metadata['split'] == 'train'])
        for r in rows:
            self.assertEqual(r['pool_rank'], order.index(r['doc_id']) + 1)
            self.assertEqual(r['pass_rank'], passing.index(r['doc_id']) + 1 if r['doc_id'] in passing else None)
            self.assertEqual(r['bm25_rank'], index.rank_of(QUERY, r['doc_id']))
            self.assertIsNone(r['dense_rank'])

    @unittest.skipUnless(HAS_NUMPY, 'numpy')
    def test_pool_for_with_hybrid_matches_search(self):
        from geo_pipeline.hybrid_retrieval import HybridIndex
        index = HybridIndex(DOCS, Words(), branch_k=3)
        rows = pool_for(index, QUERY, 6, 3, lambda d: True)
        order = [r.doc.doc_id for r in index.search(QUERY, 6)]
        dense = [r['doc_id'] for r in index.last_details['dense']]
        passing = [r.doc.doc_id for r in index.search(QUERY, 3)]
        self.assertEqual([r['doc_id'] for r in rows], order)
        for r in rows:
            self.assertEqual(r['pass_rank'], passing.index(r['doc_id']) + 1 if r['doc_id'] in passing else None)
            self.assertEqual(r['dense_rank'], dense.index(r['doc_id']) + 1 if r['doc_id'] in dense else None)
            self.assertEqual(r['bm25_rank'], index.sparse.rank_of(QUERY, r['doc_id']))

    def test_draw_uses_each_passage_once(self):
        pools = {'q1': [{'doc_id': 'a'}, {'doc_id': 'b'}], 'q2': [{'doc_id': 'a'}], 'q3': [{'doc_id': 'a'}, {'doc_id': 'c'}]}
        picks, short = draw(pools, 'seed')
        docs = [row['doc_id'] for _, row in picks]
        self.assertEqual(len(docs), len(set(docs)))
        self.assertEqual(len(picks) + len(short), 3)
        self.assertEqual(draw(pools, 'seed'), (picks, short))
        _, short2 = draw(pools, 'seed', per_question=2)
        self.assertIn('q2', short2)

    def test_ranks_with_a_rewritten_passage(self):
        index = BM25Index(DOCS)
        before = ranks(index, QUERY, 'd4', 6, 3)
        self.assertEqual(before['pass_rank'], None)
        rewritten = Document('d4', DOCS[4].title, 'Walking lowers blood sugar in type 2 diabetes.\n' + DOCS[4].text,
                             DOCS[4].metadata)
        after = ranks(index, QUERY, 'd4', 6, 3, rewritten)
        found = [r.doc.doc_id for r in index.search(QUERY, 3, [rewritten])]
        self.assertEqual(after['pass_rank'], found.index('d4') + 1 if 'd4' in found else None)
        self.assertLess(after['bm25_rank'], before['bm25_rank'])
        with self.assertRaises(ValueError):
            ranks(index, QUERY, 'd3', 6, 3, rewritten)


class TestScripts(unittest.TestCase):
    def test_select_then_measure(self):
        select, effect = load('select_by_retrieval'), load('retrieval_effect')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{'doc_id': d.doc_id, 'title': d.title, 'text': d.text, 'metadata': d.metadata} for d in DOCS]
            (root / 'corpus.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            questions = [{'query_id': 'T023_Q01', 'topic_id': 'T023', 'intent': 'explanation', 'question': QUERY},
                         {'query_id': 'T031_Q01', 'topic_id': 'T031', 'intent': 'management_options',
                          'question': 'How is high blood pressure treated?'},
                         {'query_id': 'T001_Q01', 'topic_id': 'T001', 'intent': 'explanation',
                          'question': 'Why do sleep problems cause fatigue?'}]
            (root / 'questions.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in questions))
            (root / 'config.json').write_text(json.dumps({'retriever': 'bm25', 'candidate_k': 3, 'passage_words': 500}))
            (root / 'val').mkdir()
            (root / 'val/train.jsonl').write_text(json.dumps(rows[0]) + '\n')
            out = root / 'v2'
            args = ['--config', str(root / 'config.json'), '--corpus', str(root / 'corpus.jsonl'),
                    '--questions', str(root / 'questions.jsonl'), '--out', str(out), '--pool-k', '5',
                    '--exclude', str(root / 'val')]
            with contextlib.redirect_stdout(io.StringIO()):
                select.main(args)
            docs = [json.loads(l) for l in (out / 'train.jsonl').read_text().splitlines()]
            queries = [json.loads(l) for l in (out / 'queries.jsonl').read_text().splitlines()]
            self.assertEqual([d['doc_id'] for d in docs], [q['doc_id'] for q in queries])
            self.assertEqual(len(docs), len({d['doc_id'] for d in docs}))
            self.assertTrue(all(d['metadata']['split'] == 'train' and d['doc_id'] != 'd0' for d in docs))
            selection_text = (out / 'selection.json').read_text()
            self.assertIn('"question_first": true', selection_text)   # what run_tap.sh looks for
            info = json.loads(selection_text)
            self.assertEqual((info['pool_k'], info['pass_k'], info['documents']), (5, 3, len(docs)))
            self.assertEqual(info['passing_before'], sum(q['passes_retrieval'] for q in queries))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                select.main(args)   # never overwrites inputs

            run = root / 'run'
            (run / 'batch_01').mkdir(parents=True)
            # As in Track 1 preferences: chosen / rejected are the whole passage with the sentence inserted.
            text = {d['doc_id']: d['text'] for d in docs}
            pairs = [{'source_doc_id': q['doc_id'], 'query': q['query'], 'start_text': text[q['doc_id']],
                      'chosen': q['query'].replace('?', '.') + '\n' + text[q['doc_id']],
                      'rejected': 'This page has more information.\n' + text[q['doc_id']],
                      'insert_position': 'start', 'chosen_strategy': 'direct_answer',
                      'rejected_strategy': 'cite_sources', 'chosen_score': 2.0, 'rejected_score': 1.0}
                     for q in queries]
            bad = run.parent / 'bad'
            (bad / 'batch_01').mkdir(parents=True)
            (bad / 'batch_01/preferences.jsonl').write_text(json.dumps({**pairs[0], 'chosen': 'Only a sentence.'}) + '\n')
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                effect.main(['--data', str(out), '--run', str(bad)])   # not the passage plus one sentence
            (run / 'batch_01/preferences.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in pairs))
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                effect.main(['--data', str(out), '--run', str(run)])
            measured = [json.loads(l) for l in (run / 'retrieval_effect.jsonl').read_text().splitlines()]
            self.assertEqual(len(measured), len(pairs))
            by_doc = {q['doc_id']: q for q in queries}
            bm25 = BM25Index([Document(d['doc_id'], d['title'], d['text'], d['metadata']) for d in rows])
            pair_of = {p['source_doc_id']: p for p in pairs}
            title = {d['doc_id']: d['title'] for d in rows}   # BM25 scores the title with the text
            for m in measured:
                self.assertEqual(m['original']['pass_rank'], by_doc[m['doc_id']]['pass_rank'])
                self.assertLessEqual(m['chosen']['bm25_rank'], m['original']['bm25_rank'])
                p = pair_of[m['doc_id']]
                for v in ('chosen', 'rejected'):   # the pair's text as it is, not inserted a second time
                    self.assertEqual(m[v]['bm25_rank'], bm25.rank_of(p['query'], m['doc_id'],
                                                                     Document(m['doc_id'], title[m['doc_id']], p[v], {})))
            self.assertIn('Retrieval before and after the rewrite', printed.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                effect.main(['--data', str(out), '--run', str(run)])   # nothing new to measure
            self.assertEqual(len((run / 'retrieval_effect.jsonl').read_text().splitlines()), len(pairs))


if __name__ == '__main__':
    unittest.main()
