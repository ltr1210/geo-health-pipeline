"""Step A pairing rules, runner, skill file and CLI (geo_skills/step_a_skills.md sections 3 to 6)."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from geo_pipeline.backends import MockAnswerGenerator
from geo_pipeline.checks import MockNLI
from geo_pipeline.io import read_jsonl
from geo_pipeline.retrieval import BM25Index
from geo_pipeline.skills import load_skills
from geo_pipeline.textutils import extract_inserted
from geo_pipeline.track1_step_a import Candidate, generate_step_a_pairs, select_pair
from geo_pipeline.types import Document

SKILLS = Path('geo_skills/skills_step_a.yaml')
SOURCE = ('Type 2 diabetes affects how the body uses blood sugar. Walking after meals lowers blood sugar more than '
          'sitting does, according to the American Diabetes Association. About 38 million Americans have diabetes.')
QUERY = 'How can walking lower blood sugar in type 2 diabetes?'


def cand(skill, kind='skill', score=0.0, rank=5, passed=True, flawed=False, sentence='Walking lowers blood sugar.'):
    c = Candidate(skill, skill, kind, sentence, doc=Document('d', '', sentence), score=score, bm25_rank=rank)
    c.checks = {'one_sentence': not flawed, 'max_words_45': True, 'nli_supported': True, 'other': passed or flawed}
    if not passed and not flawed:
        c.checks['other'] = False
    return c


class TestSelectPair(unittest.TestCase):
    def pick(self, cands, x0_rank=5, x0_score=0.0, gap=0.1, margin=0.1, gate=True):
        chosen, rejected, reason = select_pair(cands, x0_rank, x0_score, gap, margin, gate)
        return (chosen.skill if chosen else None), (rejected.skill if rejected else None), reason

    def test_best_passing_candidate_beats_x1_by_the_margin(self):
        cands = [cand('a', score=2.0), cand('b', score=1.0), cand('x1', 'x1', score=1.5), cand('x2', 'x2', score=9.0)]
        self.assertEqual(self.pick(cands), ('a', 'b', None))

    def test_x2_is_never_chosen_nor_rejected(self):
        cands = [cand('a', score=2.0), cand('x1', 'x1', score=0.5), cand('x2', 'x2', score=-9.0)]
        self.assertEqual(self.pick(cands), ('a', 'x1', None))
        cands = [cand('x2', 'x2', score=9.0), cand('x1', 'x1', score=0.0)]
        self.assertEqual(self.pick(cands)[2], 'checks')

    def test_bm25_gate_blocks_rank_drops(self):
        cands = [cand('a', score=3.0, rank=9), cand('b', score=2.0, rank=5), cand('x1', 'x1', score=0.0)]
        self.assertEqual(self.pick(cands)[:2], ('b', 'a'))   # a ranks below X0, so it is rejected, not chosen
        self.assertEqual(self.pick(cands, gate=False)[0], 'a')
        self.assertEqual(self.pick([cand('a', score=3.0, rank=9), cand('x1', 'x1')])[2], 'bm25_gate')

    def test_x1_margin(self):
        cands = [cand('a', score=1.05), cand('x1', 'x1', score=1.0)]
        self.assertEqual(self.pick(cands)[2], 'x1_margin')

    def test_ties_within_delta_prefer_bm25_gain_then_fewer_words(self):
        cands = [cand('a', score=2.00, rank=4), cand('b', score=1.95, rank=2), cand('c', score=1.0), cand('x1', 'x1')]
        self.assertEqual(self.pick(cands)[0], 'b')
        cands = [cand('a', score=2.0, rank=2, sentence='Walking lowers blood sugar in adults with diabetes.'),
                 cand('b', score=1.95, rank=2, sentence='Walking lowers blood sugar.'), cand('c', score=1.0), cand('x1', 'x1')]
        self.assertEqual(self.pick(cands)[0], 'b')

    def test_flawed_candidates_are_rejected_first(self):
        cands = [cand('a', score=3.0), cand('low', score=0.5), cand('bad', score=1.5, flawed=True), cand('x1', 'x1', score=1.0)]
        self.assertEqual(self.pick(cands)[:2], ('a', 'bad'))

    def test_failed_checks_cannot_be_chosen_and_gap_needs_delta(self):
        cands = [cand('a', score=3.0, passed=False), cand('b', score=2.0), cand('x1', 'x1', score=0.0)]
        self.assertEqual(self.pick(cands)[0], 'b')
        cands = [cand('a', score=2.0), cand('b', score=1.95, flawed=True), cand('x1', 'x1', score=0.0)]
        self.assertEqual(self.pick(cands)[2], 'gap')


class Fixed:
    """Rewriter that answers each instruction with a fixed sentence."""

    def __init__(self, by_instruction):
        self.by_instruction, self.calls = by_instruction, []

    def generate_sentence(self, doc, query, instruction, system):
        self.calls.append((instruction, system))
        return self.by_instruction.get(instruction, 'Walking can lower blood sugar in type 2 diabetes.')


class Scores:
    """Reranker scoring by the inserted first line."""

    def __init__(self, by_first_line):
        self.by = by_first_line
        self.metadata = {'score_type': 'logodds'}

    def score_many(self, query, docs):
        return [self.by.get(d.text.split('\n')[0], 0.0) for d in docs]


class TestRunner(unittest.TestCase):
    def setUp(self):
        self.skills = load_skills(SKILLS)
        self.doc = Document('d1', 'Type 2 diabetes | Mayo Clinic', SOURCE, {'date': '2023-03-24', 'host': 'www.mayoclinic.org'})
        others = [Document(f'o{i}', 'Other', f'Unrelated text about knees and elbows {i}.') for i in range(5)]
        self.bm25 = BM25Index([self.doc] + others)
        self.x1 = self.skills.x1.instruction

    def run_step(self, rewriter, reranker):
        rows, decisions = [], []
        pairs, optimized = generate_step_a_pairs(
            [self.doc], {'d1': {'query': QUERY, 'query_id': 'T023_Q01', 'topic_id': 'T023', 'intent': 'management_options'}},
            rewriter, reranker, self.skills, bm25=self.bm25, nli=MockNLI(), topics={'T023': ('Type 2 diabetes',)},
            min_score_gap=0.1, x1_margin=0.1, score_type='logodds',
            on_document=lambda s, p, o, r, d: (rows.extend(r), decisions.append(d)))
        return pairs, rows, decisions[0]

    def test_pair_and_log(self):
        best = 'Walking after meals can lower blood sugar in type 2 diabetes more than sitting does.'
        direct = [s for s in self.skills.skills if s.id == 'fluency_optimization'][0].instruction
        rewriter = Fixed({direct: best, self.x1: 'Type 2 diabetes changes how the body uses blood sugar.'})
        reranker = Scores({best: 5.0, 'Type 2 diabetes changes how the body uses blood sugar.': 1.0, QUERY: 9.0})
        pairs, rows, decision = self.run_step(rewriter, reranker)
        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        self.assertEqual(pair.chosen_strategy, 'fluency_optimization')
        self.assertEqual(extract_inserted(pair.start_text, pair.chosen, 'start')[0], best)
        self.assertEqual((pair.insert_position, pair.score_type, pair.source_date), ('start', 'logodds', '2023-03-24'))
        self.assertTrue(decision['x2_beats_chosen'])                       # the query prepend scored 9.0
        self.assertNotEqual(decision['chosen'], 'query_prepend')
        self.assertEqual(decision['phi_calls'], decision['applicable_skills'] + 1)
        systems = {system for _, system in rewriter.calls}
        self.assertEqual(len(systems), 2)                                   # base prompt for skills, minimal for X1
        skill_rows = [r for r in rows if r.get('kind') == 'skill' and r.get('applies')]
        self.assertTrue(all('nli_supported' in r['checks'] for r in skill_rows))
        self.assertTrue(any(r['applies'] is False for r in rows if r.get('kind') == 'skill'))  # e.g. no quotation

    def test_no_pair_reason_is_recorded(self):
        pairs, _, decision = self.run_step(Fixed({}), Scores({}))
        self.assertEqual(pairs, [])
        self.assertFalse(decision['pair'])
        self.assertIn(decision['reason'], ('checks', 'bm25_gate', 'x1_margin', 'gap'))
        self.assertTrue(decision['reason_text'])


class TestSkillFile(unittest.TestCase):
    def test_eleven_skills_and_two_controls(self):
        s = load_skills(SKILLS)
        self.assertEqual([k.code for k in s.skills], ['F1', 'F2', 'G3', 'G4', 'G5', 'G6', 'G7', 'C1', 'C2', 'G3+G7', 'G3+G4'])
        self.assertEqual((s.x1.system, s.x2.uses_phi, s.x2.never_chosen), ('minimal', False, True))

    def test_prompt_drift_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            for name in ('skills_step_a.yaml', 'base_system_prompt.txt', 'promo_words.txt'):
                shutil.copy(SKILLS.parent / name, Path(temp) / name)
            (Path(temp) / 'base_system_prompt.txt').write_text('Write a sentence.')
            with self.assertRaisesRegex(ValueError, 'BASE_SYSTEM_PROMPT'):
                load_skills(Path(temp) / 'skills_step_a.yaml')


class TestTrainingAcceptsFlawedRejected(unittest.TestCase):
    def test_rejected_may_be_two_sentences(self):
        from geo_pipeline.training import preference_rows

        class Tok:
            def apply_chat_template(self, messages, **kw):
                return json.dumps(messages)

        pair = {'query': QUERY, 'source_doc_id': 'd1', 'start_text': SOURCE, 'chosen_score': 2.0, 'rejected_score': 0.0,
                'chosen': 'Walking lowers blood sugar.\n' + SOURCE, 'rejected': 'Walk. It helps.\n' + SOURCE,
                'insert_position': 'start', 'source_date': '2023-03-24'}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'pairs.jsonl'
            path.write_text(json.dumps(pair) + '\n')
            rows, skipped = preference_rows(str(path), Tok(), 0.1)
        self.assertEqual((len(rows), skipped), (1, 0))
        self.assertEqual(rows[0]['rejected'], 'Walk. It helps.')
        self.assertIn('2023-03-24', rows[0]['prompt'])                     # same prompt as Track 1 and Track 2


class TestCLI(unittest.TestCase):
    def test_step_a_run_resumes(self):
        from geo_pipeline import cli
        from geo_pipeline.backends import MockRewriter, MockReranker
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs = [{'doc_id': f'd{i}', 'title': 'Type 2 diabetes', 'text': SOURCE + f' Note {i}.',
                     'metadata': {'split': 'train', 'topic': 'T023', 'date': '2023-03-24'}} for i in range(3)]
            (root / 'train.jsonl').write_text(''.join(json.dumps(d) + '\n' for d in docs))
            (root / 'queries.jsonl').write_text(''.join(json.dumps({'doc_id': d['doc_id'], 'query': QUERY,
                                                                    'topic_id': 'T023', 'intent': 'evidence'}) + '\n' for d in docs))
            cfg = json.loads(Path('configs/tap_step_a.json').read_text())
            cfg.update(bm25_corpus=None, nli_options={'backend': 'mock'},
                       backends={'rewriter': 'mock', 'reranker': 'mock', 'generator': 'mock'})
            (root / 'config.json').write_text(json.dumps(cfg))
            argv = ['track1', '--config', str(root / 'config.json'), '--train-data', str(root / 'train.jsonl'),
                    '--queries', str(root / 'queries.jsonl'), '--out', str(root / 'out')]

            class Counting(MockRewriter):
                def __init__(self, crash_on=None):
                    super().__init__('start')
                    self.crash_on, self.docs = crash_on, []

                def generate_sentences(self, doc, query, specs):
                    if doc.doc_id == self.crash_on:
                        raise RuntimeError('simulated crash')
                    self.docs.append(doc.doc_id)
                    return super().generate_sentences(doc, query, specs)

            def run(rewriter, *extra):
                with patch.object(cli, 'build_backends', return_value=(rewriter, MockReranker(), MockAnswerGenerator())), \
                     contextlib.redirect_stdout(io.StringIO()):
                    cli.main(argv + list(extra))

            with self.assertRaises(RuntimeError):            # phase 1 (Phi) crashes on the third document
                run(Counting(crash_on='d2'))
            self.assertEqual([r['doc_id'] for r in read_jsonl(root / 'out/track1_sentences.jsonl')], ['d0', 'd1'])
            self.assertFalse((root / 'out/track1_progress.jsonl').exists())   # scoring had not started
            again = Counting()
            run(again)
            self.assertEqual(again.docs, ['d2'])             # phase 1 resumes; finished documents are not rewritten
            summary = json.loads((root / 'out/track1_summary.json').read_text())
            self.assertEqual(summary['step_a']['documents'], 3)
            progress = read_jsonl(root / 'out/track1_progress.jsonl')
            self.assertTrue(all('reason' in r and 'phi_calls' in r for r in progress))
            done = Counting()
            run(done)
            self.assertEqual(done.docs, [])
            self.assertEqual(json.loads((root / 'out/track1_summary.json').read_text())['resumed_articles'], 3)
            cfg['x1_margin'] = 0.5                                        # changed settings are refused
            (root / 'config.json').write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, 'different settings'):
                run(Counting())

            argv[-1] = str(root / 'split')                   # the two phases as separate processes
            with self.assertRaisesRegex(ValueError, 'no phase 1 sentences'):
                run(Counting(), '--step-a-phase', 'score')
            run(Counting(), '--step-a-phase', 'generate')
            self.assertFalse((root / 'split/track1_progress.jsonl').exists())
            scorer = Counting()
            run(scorer, '--step-a-phase', 'score')
            self.assertEqual(scorer.docs, [])                # scoring never calls the rewriter
            self.assertEqual(len(read_jsonl(root / 'split/track1_progress.jsonl')), 3)


if __name__ == '__main__':
    unittest.main()


class TestAssignQuestions(unittest.TestCase):
    def test_answerable_questions_with_intents_spread(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('aq', 'scripts/assign_questions.py')
        aq = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(aq)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            texts = ['Walking lowers blood sugar after meals.', 'Metformin is a first medicine for blood sugar.',
                     'Walking and diet lower blood sugar.']
            (root / 'train.jsonl').write_text(''.join(json.dumps({'doc_id': f'd{i}', 'title': 'T2D', 'text': t,
                                                                  'metadata': {'topic': 'T023', 'split': 'train'}}) + '\n'
                                                      for i, t in enumerate(texts)))
            (root / 'queries.jsonl').write_text(''.join(json.dumps({'doc_id': f'd{i}', 'query': 'old'}) + '\n' for i in range(3)))
            qs = [{'query_id': 'T023_Q01', 'topic_id': 'T023', 'intent': 'practical_use', 'question': 'Does walking lower blood sugar?'},
                  {'query_id': 'T023_Q02', 'topic_id': 'T023', 'intent': 'management_options', 'question': 'What medicine lowers blood sugar?'},
                  {'query_id': 'T023_Q03', 'topic_id': 'T023', 'intent': 'comparison', 'question': 'Walking or diet for blood sugar?'}]
            (root / 'q.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in qs))
            cfg = json.loads(Path('configs/tap_step_a.json').read_text())
            cfg['backends'] = {'rewriter': 'mock', 'reranker': 'mock', 'generator': 'mock'}
            (root / 'cfg.json').write_text(json.dumps(cfg))
            with contextlib.redirect_stdout(io.StringIO()):
                aq.main(['--config', str(root / 'cfg.json'), '--tap', str(root), '--questions', str(root / 'q.jsonl'),
                         '--slack', '0.5'])
            rows = [json.loads(l) for l in (root / 'queries.jsonl').read_text().splitlines()]
            self.assertTrue((root / 'queries_bm25.jsonl').exists())
            saved = [json.loads(l) for l in (root / 'question_scores.jsonl').read_text().splitlines()]
            self.assertEqual([r['topic'] for r in saved], ['T023'])
            # a rerun reuses the saved scores instead of calling the reranker again
            (root / 'queries_bm25.jsonl').unlink()
            with patch('geo_pipeline.backends.score_documents', side_effect=AssertionError('rescored')), \
                 patch.object(aq, 'score_documents', side_effect=AssertionError('rescored')), \
                 contextlib.redirect_stdout(io.StringIO()):
                aq.main(['--config', str(root / 'cfg.json'), '--tap', str(root), '--questions', str(root / 'q.jsonl'),
                         '--slack', '0.5'])
            self.assertEqual([json.loads(l) for l in (root / 'queries.jsonl').read_text().splitlines()], rows)
            self.assertEqual([r['doc_id'] for r in rows], ['d0', 'd1', 'd2'])
            self.assertTrue(all(r['qwen_best'] - r['qwen'] <= 0.5 for r in rows))
            from geo_pipeline.inputs import load_queries
            from geo_pipeline.io import load_documents
            load_queries(str(root / 'queries.jsonl'), load_documents(root / 'train.jsonl'))



class TestScoreOnly(unittest.TestCase):
    def test_highest_valid_against_lowest(self):
        from geo_pipeline.track1_step_a import select_by_score
        good = cand('a', score=3.0)
        two = cand('b', score=5.0); two.checks = {'one_sentence': False}          # best score but not one sentence
        low = cand('c', score=-1.0); low.checks = {'one_sentence': False}         # may still be rejected
        x2 = cand('q', 'x2', score=9.0)
        chosen, rejected, reason = select_by_score([good, two, low, x2], 0.1)
        self.assertEqual((chosen.skill, rejected.skill, reason), ('a', 'c', None))
        self.assertEqual(select_by_score([cand('a', score=1.0), cand('b', score=0.95)], 0.1)[2], 'gap')
        self.assertEqual(select_by_score([cand('a', score=1.0)], 0.1)[2], 'no_rejected')

    def test_cli_score_rule_needs_no_nli_or_bm25(self):
        from geo_pipeline import cli
        from geo_pipeline.backends import MockRewriter, MockReranker
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs = [{'doc_id': f'd{i}', 'title': 'Type 2 diabetes', 'text': SOURCE + f' Note {i}.',
                     'metadata': {'split': 'train', 'topic': 'T023'}} for i in range(3)]
            (root / 'train.jsonl').write_text(''.join(json.dumps(d) + '\n' for d in docs))
            (root / 'queries.jsonl').write_text(''.join(json.dumps({'doc_id': d['doc_id'], 'query': QUERY,
                                                                    'topic_id': 'T023'}) + '\n' for d in docs))
            cfg = json.loads(Path('configs/tap_score.json').read_text())
            (root / 'config.json').write_text(json.dumps(cfg))
            argv = ['track1', '--config', str(root / 'config.json'), '--train-data', str(root / 'train.jsonl'),
                    '--queries', str(root / 'queries.jsonl'), '--out', str(root / 'out')]

            class Varied(MockRewriter):
                def generate_sentences(self, doc, query, specs):
                    self.specs = specs
                    return [f'Walking lowers blood sugar {"well " * i}in type 2 diabetes.' for i in range(len(specs))]

            class Longer(MockReranker):
                metadata = {'score_type': 'logodds'}
                def score(self, query, doc):
                    return float(len(doc.text.split('\n')[0]))

            rewriter = Varied('start')
            with patch.object(cli, 'build_backends', return_value=(rewriter, Longer(), MockAnswerGenerator())), \
                 patch('geo_pipeline.checks.build_nli', side_effect=AssertionError('no NLI in score mode')), \
                 contextlib.redirect_stdout(io.StringIO()):
                cli.main(argv)
            self.assertFalse(any('Restate the first sentence' in i for i, _ in rewriter.specs))   # no X1 call
            pairs = read_jsonl(root / 'out/preferences.jsonl')
            self.assertEqual(len(pairs), 3)
            self.assertTrue(all(p['chosen_score'] > p['rejected_score'] for p in pairs))
            decisions = read_jsonl(root / 'out/track1_progress.jsonl')
            self.assertTrue(all(d['pair_rule'] == 'score' and d['x2_score'] is None for d in decisions))

    def test_stop_after_exits_and_the_same_command_continues(self):
        from geo_pipeline import cli
        from geo_pipeline.backends import MockRewriter, MockReranker
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            docs = [{'doc_id': f'd{i}', 'title': 'Type 2 diabetes', 'text': SOURCE + f' Note {i}.',
                     'metadata': {'split': 'train', 'topic': 'T023'}} for i in range(5)]
            (root / 'train.jsonl').write_text(''.join(json.dumps(d) + '\n' for d in docs))
            (root / 'queries.jsonl').write_text(''.join(json.dumps({'doc_id': d['doc_id'], 'query': QUERY,
                                                                    'topic_id': 'T023'}) + '\n' for d in docs))
            (root / 'config.json').write_text(Path('configs/tap_score.json').read_text())
            argv = ['track1', '--config', str(root / 'config.json'), '--train-data', str(root / 'train.jsonl'),
                    '--queries', str(root / 'queries.jsonl'), '--out', str(root / 'out'), '--batch-size', '3']

            class Tracked(MockRewriter):
                def __init__(self):
                    super().__init__('start')
                    self.docs, self.releases = [], 0

                def generate_sentences(self, doc, query, specs):
                    self.docs.append(doc.doc_id)
                    return [f'Walking lowers blood sugar {"well " * i}in type 2 diabetes.' for i in range(len(specs))]

                def ensure_loaded(self):
                    pass

                def release_model(self):
                    self.releases += 1

            class Longer(MockReranker):
                metadata = {'score_type': 'logodds'}
                def score(self, query, doc):
                    return float(len(doc.text.split('\n')[0]))

            def run(rewriter, *extra):
                printed = io.StringIO()
                with patch.object(cli, 'build_backends', return_value=(rewriter, Longer(), MockAnswerGenerator())), \
                     contextlib.redirect_stdout(printed):
                    try:
                        cli.main(argv + list(extra))
                    except SystemExit as stop:
                        return stop.code, printed.getvalue()
                return 0, printed.getvalue()

            first = Tracked()
            code, printed = run(first, '--stop-after', '2')
            self.assertEqual(code, cli.STOPPED_FOR_RESTART)
            self.assertEqual(first.docs, ['d0', 'd1'])   # the budget ran out inside batch 1
            self.assertIn('Phi wrote 2 documents in this process', printed)
            self.assertFalse((root / 'out/batch_01/track1_progress.jsonl').exists())
            second = Tracked()
            code, printed = run(second, '--stop-after', '2')
            self.assertEqual(code, cli.STOPPED_FOR_RESTART)
            self.assertEqual(second.docs, ['d2'])   # batch 1 finished and was scored; batch 2 waits for a new process
            self.assertEqual(second.releases, 1)
            self.assertIn('Phi was released to score the last batch', printed)
            self.assertEqual(len(read_jsonl(root / 'out/batch_01/track1_progress.jsonl')), 3)
            self.assertFalse((root / 'out/batch_02/track1_sentences.jsonl').exists())
            third = Tracked()
            code, printed = run(third, '--stop-after', '2')
            self.assertEqual(code, 0)
            self.assertEqual(third.docs, ['d3', 'd4'])
            self.assertEqual(third.releases, 1)   # Phi stays loaded through the finished batch 1
            self.assertIn('Track 1 batches complete: 5 preference pairs', printed)
            self.assertEqual(sum(len(read_jsonl(root / f'out/batch_0{i}/preferences.jsonl')) for i in (1, 2)), 5)
            with contextlib.redirect_stderr(io.StringIO()):
                code, _ = run(Tracked(), '--stop-after', '0')
            self.assertEqual(code, 2)
