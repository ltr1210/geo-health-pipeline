"""Title and lead questions (TAP v4, edit_format title_lead): prompts and parsers, the skill file, the two-stage
step A, DPO rows, Track 2 rewrites, the CLI, the held-out-intent split and the transfer measurement."""
import contextlib
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from geo_pipeline.backends import MockAnswerGenerator, MockReranker, MockRewriter, build_backends
from geo_pipeline.experiments import compare_conditions
from geo_pipeline.io import read_jsonl
from geo_pipeline.phi_rewriter import (BASE_SYSTEM_PROMPT, QUESTIONS_SYSTEM_PROMPT, TITLE_LEAD_INSTRUCTION,
                                       TITLE_LEAD_SYSTEM_PROMPT, InvalidRewrite, check_edit_format, lead_line,
                                       parse_questions, parse_title_lead, questions_messages, render_title_lead,
                                       split_lead, title_lead_messages)
from geo_pipeline.retrieval import BM25Index
from geo_pipeline.skills import load_skills
from geo_pipeline.textutils import extract_inserted
from geo_pipeline.track1_step_a import generate_title_lead_pairs
from geo_pipeline.types import Document

SKILLS = Path('geo_skills/skills_title_lead.yaml')
QUERY_SKILLS = Path('geo_skills/skills_step_a.yaml')
TOPIC_SKILLS = Path('geo_skills/skills_step_a_topic.yaml')
SOURCE = ('Type 2 diabetes affects how the body uses blood sugar. Walking after meals lowers blood sugar more than '
          'sitting does, according to the American Diabetes Association. About 38 million Americans have diabetes.')
TOPIC = 'Type 2 diabetes'
Q1, Q2 = 'How can walking lower blood sugar?', 'How many Americans have diabetes?'
REWARD = [{'query_id': 'T023_Q02', 'query': Q1}, {'query_id': 'T023_Q05', 'query': Q2}]
HELD_OUT = 'Is it safe to stop my diabetes medicine when my sugar is normal?'
INTENTS = ['explanation: why', 'evidence: what the evidence shows', 'safety: risks']
# What the fake Phi lists: the second scores best (title), the first second-best (lead), the third worst.
WHY = 'Why does walking lower blood sugar in type 2 diabetes?'
MANY = 'How many Americans have type 2 diabetes?'
SAFE = 'Is walking safe for people with type 2 diabetes?'
RAW = f'1. explanation: {WHY}\n- Evidence: {MANY}\n**safety**: {SAFE}\nNot a question at all.\nexplanation: {WHY}'
TITLE = 'Type 2 diabetes | Mayo Clinic'


def topic_row(**extra):
    return {'doc_id': 'd1', 'topic_id': 'T023', 'topic': TOPIC, 'reward_queries': REWARD, **extra}


class Listing:
    """Phi without weights: a fixed question list, then one sentence per skill instruction; records every call."""
    prompt_input, insert_position, edit_format = 'topic', 'start', 'title_lead'

    def __init__(self, raw=RAW, sentences=None):
        self.raw, self.sentences, self.calls = raw, sentences or {}, []

    def generate_questions(self, doc, topic, intents, count, max_new_tokens=None, system=None):
        self.calls.append(('questions', topic, tuple(intents), count, max_new_tokens))
        return self.raw

    def generate_sentences(self, doc, query, specs, prompt_input=None):
        self.calls.append(('sentences', query, prompt_input, [system for _, system in specs]))
        return [self.sentences.get(instruction, f'Walking lowers blood sugar in type 2 diabetes {n}.')
                for n, (instruction, _) in enumerate(specs)]


class TitleScores:
    """Reranker scoring by (question, title, first line); records every question it is asked about."""
    metadata = {'score_type': 'logodds'}

    def __init__(self, table):
        self.table, self.asked = table, []

    def score_many(self, query, docs):
        self.asked.append(query)
        return [self.table.get((query, d.title, d.text.split('\n')[0]), 0.0) for d in docs]


class TestParsers(unittest.TestCase):
    def test_question_list(self):
        expected = [{'intent': 'explanation', 'question': WHY}, {'intent': 'evidence', 'question': MANY},
                    {'intent': 'safety', 'question': SAFE}]
        as_json = json.dumps([{'intent': 'explanation', 'question': WHY}, {'intent': 'Evidence', 'question': MANY},
                              {'intent': 'safety: risks', 'question': SAFE}, {'intent': 'safety', 'question': 'Walk.'},
                              {'intent': 'evidence', 'question': MANY.lower()}])
        self.assertEqual(parse_questions(as_json, INTENTS), expected)                 # the JSON the prompt asks for
        self.assertEqual(parse_questions('```json\n' + as_json + '\n```', INTENTS), expected)
        self.assertEqual(parse_questions('Here you go: ' + as_json, INTENTS), expected)
        self.assertEqual(parse_questions(json.dumps({'questions': [{'intent': 'x', 'question': WHY}]}), INTENTS),
                         [{'intent': '', 'question': WHY}])                            # unknown intent name
        self.assertEqual(parse_questions(json.dumps([WHY, MANY]), INTENTS), [{'intent': '', 'question': WHY},
                                                                               {'intent': '', 'question': MANY}])
        # What the first smoke run got back: the intent list echoed, no questions.
        self.assertEqual(parse_questions('intent: why or how it happens\nintent: recognition: how to tell', INTENTS), [])
        parsed = parse_questions(RAW, INTENTS)
        self.assertEqual(parsed, expected)                                             # lines: numbering, bullets, bold stripped
        self.assertEqual(parse_questions(RAW, INTENTS, count=2), parsed[:2])
        self.assertEqual(parse_questions('Comparison: how do they differ?\n"Is it safe?"\nWhat? Really?\nIs it?', INTENTS),
                         [{'intent': '', 'question': 'Comparison: how do they differ?'},   # unknown intent kept as text
                          {'intent': '', 'question': 'Is it safe?'}])                       # quotes stripped; 2 words dropped
        self.assertEqual(parse_questions('', INTENTS), [])

    def test_title_and_lead(self):
        answer = 'Walking after meals lowers blood sugar more than sitting does.'
        lead = lead_line(WHY, answer)
        rendered = render_title_lead(MANY, lead)                                      # the JSON the prompt asks for
        self.assertEqual(json.loads(rendered), {'title': MANY, 'lead_question': WHY, 'lead_answer': answer})
        self.assertEqual(parse_title_lead(rendered), (MANY, lead))
        self.assertEqual(parse_title_lead('```json\n' + rendered + '\n```'), (MANY, lead))
        self.assertEqual(parse_title_lead(json.dumps({'title': MANY, 'lead': lead})), (MANY, lead))
        self.assertEqual(parse_title_lead(f'Title: {MANY}\nLead: {lead}'), (MANY, lead))            # the old two lines
        self.assertEqual(parse_title_lead(f'**Title:** {MANY}\n\n**Lead:** {lead}\n'), (MANY, lead))
        self.assertEqual(split_lead(lead), (WHY, answer))
        for bad in (json.dumps({'title': MANY, 'lead_question': '', 'lead_answer': answer}),   # what the probe got: no question
                    json.dumps({'title': MANY, 'lead_question': WHY, 'lead_answer': 'Walk. It helps.'}),
                    json.dumps({'title': MANY, 'lead_question': MANY, 'lead_answer': answer}),
                    json.dumps({'title': 'Walking helps.', 'lead_question': WHY, 'lead_answer': answer}),
                    json.dumps({'title': MANY}), f'Title: {MANY}', f'{MANY}\n{lead}', f'Title: {MANY}\nLead: {WHY}',
                    f'Title: {MANY}\nLead: {lead}\nNote: more'):
            with self.assertRaises(InvalidRewrite, msg=bad):
                parse_title_lead(bad)

    def test_messages(self):
        doc = Document('d1', TITLE, SOURCE, {'date': '2023-03-24'})
        system, user = questions_messages(doc, TOPIC, INTENTS, 8)
        payload = json.loads(user['content'])
        self.assertEqual(system['content'], QUESTIONS_SYSTEM_PROMPT)
        self.assertEqual(list(payload), ['topic', 'intents', 'count', 'title', 'date', 'source'])
        self.assertEqual((payload['intents'], payload['count']),
                         ({'explanation': 'why', 'evidence': 'what the evidence shows', 'safety': 'risks'}, 8))
        system, user = title_lead_messages(doc, TOPIC)
        payload = json.loads(user['content'])
        self.assertEqual(system['content'], TITLE_LEAD_SYSTEM_PROMPT)
        self.assertEqual(list(payload), ['strategy', 'topic', 'title', 'date', 'source'])
        self.assertEqual((payload['strategy'], payload['topic']), (TITLE_LEAD_INSTRUCTION, TOPIC))
        self.assertNotIn('intents', payload)                         # the policy prompt carries no intent list
        with self.assertRaises(ValueError):
            check_edit_format('title_lead', 'start', 'query')
        with self.assertRaises(ValueError):
            check_edit_format('paragraph')


class TestSkillFile(unittest.TestCase):
    def test_loads_with_the_question_stage(self):
        s, q = load_skills(SKILLS), load_skills(QUERY_SKILLS)
        self.assertEqual((s.prompt_input, s.edit_format), ('topic', 'title_lead'))
        self.assertEqual((s.questions.count, s.questions.max_new_tokens), (8, 400))
        self.assertEqual(s.questions.names, ('explanation', 'recognition', 'management_options', 'evidence', 'comparison',
                                             'safety', 'personal_context', 'practical_use', 'professional_help', 'uncertainty'))
        # Stage 2 answers the lead question, so the skills are the query-phrased ones.
        self.assertEqual([(k.id, k.code, k.applies_if, k.instruction) for k in s.skills],
                         [(k.id, k.code, k.applies_if, k.instruction) for k in q.skills])
        self.assertEqual((load_skills(TOPIC_SKILLS).edit_format, load_skills(TOPIC_SKILLS).questions), ('sentence', None))

    def test_drift_and_omissions_are_refused(self):
        import yaml
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ('skills_title_lead.yaml', 'base_system_prompt.txt', 'questions_system_prompt.txt',
                         'title_lead_system_prompt.txt', 'promo_words.txt'):
                shutil.copy(SKILLS.parent / name, root / name)
            load_skills(root / 'skills_title_lead.yaml')
            data = yaml.safe_load((root / 'skills_title_lead.yaml').read_text())
            for file, constant in (('questions_system_prompt.txt', 'QUESTIONS_SYSTEM_PROMPT'),
                                   ('title_lead_system_prompt.txt', 'TITLE_LEAD_SYSTEM_PROMPT')):
                original = (root / file).read_text()
                (root / file).write_text(original + '\n- Also mention the weather.')
                with self.assertRaisesRegex(ValueError, constant):
                    load_skills(root / 'skills_title_lead.yaml')
                (root / file).write_text(original)
            for change, message in (({'questions': None}, 'questions section'), ({'prompt_input': 'query'}, 'prompt_input topic'),
                                    ({'questions': {**data['questions'], 'count': 1}}, 'count'),
                                    ({'questions': {**data['questions'], 'intents': ['a: x', 'a: y']}}, 'intents')):
                (root / 'bad.yaml').write_text(yaml.safe_dump({**data, **change}))
                with self.assertRaisesRegex(ValueError, message):
                    load_skills(root / 'bad.yaml')


class TestTwoStages(unittest.TestCase):
    def setUp(self):
        self.skills = load_skills(SKILLS)
        self.doc = Document('d1', TITLE, SOURCE, {'date': '2023-03-24', 'host': 'www.mayoclinic.org'})
        by_id = {k.id: k.instruction for k in self.skills.skills}
        self.fluent = 'Walking after meals lowers blood sugar more than sitting does in type 2 diabetes.'
        self.short = 'Walking lowers blood sugar.'
        self.two = 'Walk. It helps.'
        sentences = {by_id[k]: f'Walking lowers blood sugar in type 2 diabetes via {k}.' for k in by_id}
        sentences.update({by_id['fluency_optimization']: self.fluent, by_id['direct_answer']: self.short,
                          by_id['easy_to_understand']: self.two})
        self.rewriter = Listing(sentences=sentences)
        first = SOURCE.split('\n')[0]
        table = {(Q1, TITLE, first): 1.0, (Q2, TITLE, first): 3.0,                     # the original
                 (Q1, TITLE, WHY): 8.0, (Q2, TITLE, WHY): 2.0,                           # mean 5.0: lead question
                 (Q1, TITLE, MANY): 2.0, (Q2, TITLE, MANY): 9.0,                         # mean 5.5: title
                 (Q1, TITLE, SAFE): 1.0, (Q2, TITLE, SAFE): 1.0,                         # mean 1.0: rejected title
                 (Q1, MANY, lead_line(WHY, self.fluent)): 9.0, (Q2, MANY, lead_line(WHY, self.fluent)): 6.0,   # 7.5
                 (Q1, MANY, lead_line(WHY, self.short)): 3.0, (Q2, MANY, lead_line(WHY, self.short)): 2.0,     # 2.5
                 (Q1, MANY, lead_line(WHY, self.two)): 10.0, (Q2, MANY, lead_line(WHY, self.two)): 10.0,       # invalid
                 (Q1, SAFE, lead_line(WHY, 'Walking lowers blood sugar in type 2 diabetes via cite_sources.')): -1.0,
                 (Q2, SAFE, lead_line(WHY, 'Walking lowers blood sugar in type 2 diabetes via cite_sources.')): -3.0}
        self.reranker = TitleScores(table)

    def run_step(self, row=None, rewriter=None, reranker=None, gap=0.1, skills=None):
        rows, decisions = [], []
        pairs, optimized = generate_title_lead_pairs(
            [self.doc], {'d1': row or topic_row()}, rewriter or self.rewriter, reranker or self.reranker,
            skills or self.skills, topics={'T023': (TOPIC,)}, min_score_gap=gap, score_type='logodds',
            on_document=lambda s, p, o, r, d: (rows.extend(r), decisions.append(d)))
        return pairs, optimized, rows, decisions[0]

    def test_best_question_titles_second_leads_worst_rejects(self):
        pairs, optimized, rows, decision = self.run_step()
        pair = pairs[0]
        self.assertEqual((pair.chosen_title, pair.lead_question, pair.rejected_title), (MANY, WHY, SAFE))
        self.assertEqual(extract_inserted(SOURCE, pair.chosen, 'start')[0], lead_line(WHY, self.fluent))
        self.assertEqual(extract_inserted(SOURCE, pair.rejected, 'start')[0],
                         lead_line(WHY, 'Walking lowers blood sugar in type 2 diabetes via cite_sources.'))
        self.assertEqual((pair.chosen_strategy, pair.rejected_strategy), ('fluency_optimization', 'cite_sources'))
        self.assertEqual((pair.chosen_score, pair.rejected_score), (7.5, -2.0))
        self.assertEqual((pair.edit_format, pair.prompt_input, pair.topic, pair.query, pair.source_title),
                         ('title_lead', 'topic', TOPIC, '', TITLE))
        self.assertEqual(pair.reward_query_ids, ('T023_Q02', 'T023_Q05'))
        self.assertEqual((optimized[0].title, optimized[0].text), (MANY, pair.chosen))
        # Stage 1 saw the topic, the intents and the count; stage 2 answered the lead question with the query prompt.
        spec = self.skills.questions
        self.assertEqual(self.rewriter.calls[0], ('questions', TOPIC, spec.intents, spec.count, spec.max_new_tokens))
        kind, question, prompt_input, systems = self.rewriter.calls[1]
        self.assertEqual((kind, question, prompt_input, set(systems)), ('sentences', WHY, 'query', {BASE_SYSTEM_PROMPT}))
        self.assertEqual(set(self.reranker.asked), {Q1, Q2})               # never a held-out or predicted question
        questions = [r for r in rows if r['kind'] == 'question']
        self.assertEqual([(r['sentence'], r['intent'], r['role']) for r in questions],
                         [(WHY, 'explanation', 'lead'), (MANY, 'evidence', 'title'), (SAFE, 'safety', 'rejected_title')])
        self.assertEqual([r['score'] for r in questions], [5.0, 5.5, 1.0])
        leads = [r for r in rows if r['kind'] == 'skill' and r.get('applies')]
        self.assertTrue(all((r['title'], r['lead_question']) == (MANY, WHY) for r in leads))
        easy = next(r for r in leads if r['strategy'] == 'easy_to_understand')
        self.assertEqual((easy['valid'], easy['chosen'], easy['score']), (False, False, 10.0))   # best score, not one sentence
        rejected = [r for r in rows if r['kind'] == 'rejected']
        self.assertEqual((len(rejected), rejected[0]['title'], rejected[0]['score']), (1, SAFE, -2.0))
        self.assertEqual((decision['pair'], decision['questions_written'], decision['title_question'],
                          decision['lead_question'], decision['rejected_title']), (True, 3, MANY, WHY, SAFE))
        self.assertEqual(decision['phi_calls'], 1 + len(leads))
        self.assertEqual((decision['x0_score'], decision['edit_format']), (2.0, 'title_lead'))

    def test_no_pair_reasons(self):
        pairs, optimized, rows, decision = self.run_step(rewriter=Listing(raw=f'explanation: {WHY}'))
        self.assertEqual((pairs, decision['reason'], decision['questions_written']), ([], 'questions', 1))
        self.assertEqual(optimized[0].title, TITLE)
        self.assertEqual(len([r for r in rows if r['kind'] == 'question']), 1)
        _, _, _, decision = self.run_step(gap=100.0)
        self.assertEqual((decision['reason'], decision['chosen']), ('gap', 'fluency_optimization'))
        _, _, _, decision = self.run_step(rewriter=Listing(sentences={k.instruction: 'Walk. It helps.' for k in self.skills.skills}))
        self.assertEqual(decision['reason'], 'checks')

    def test_mismatches_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'edit_format'):
            self.run_step(skills=load_skills(TOPIC_SKILLS))
        sentence_rewriter = Listing()
        sentence_rewriter.edit_format = 'sentence'
        with self.assertRaisesRegex(ValueError, 'title_lead'):
            self.run_step(rewriter=sentence_rewriter)
        with self.assertRaisesRegex(ValueError, 'no question'):
            self.run_step(row=topic_row(reward_queries=[]))


class TestTraining(unittest.TestCase):
    def pair(self, **extra):
        lead = lead_line(WHY, 'Walking lowers blood sugar.')
        return {'query': '', 'prompt_input': 'topic', 'topic': TOPIC, 'edit_format': 'title_lead', 'source_doc_id': 'd1',
                'source_title': TITLE, 'start_text': SOURCE, 'chosen_score': 2.0, 'rejected_score': 0.0,
                'chosen': lead + '\n' + SOURCE, 'rejected': lead_line(WHY, 'Diabetes.') + '\n' + SOURCE,
                'chosen_title': MANY, 'rejected_title': SAFE, 'lead_question': WHY, 'insert_position': 'start',
                'source_date': '2023-03-24', **extra}

    def rows(self, *pairs):
        from geo_pipeline.training import preference_rows

        class Tok:
            def apply_chat_template(self, messages, **kw):
                return json.dumps(messages)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'pairs.jsonl'
            path.write_text(''.join(json.dumps(p) + '\n' for p in pairs))
            return preference_rows(str(path), Tok(), 0.1)

    def test_two_line_completions_under_the_title_lead_prompt(self):
        rows, skipped = self.rows(self.pair())
        messages = json.loads(rows[0]['prompt'])
        self.assertEqual(messages[0]['content'], TITLE_LEAD_SYSTEM_PROMPT)
        payload = json.loads(messages[1]['content'])
        self.assertEqual((payload['strategy'], payload['topic'], payload['date']), (TITLE_LEAD_INSTRUCTION, TOPIC, '2023-03-24'))
        self.assertEqual(json.loads(rows[0]['chosen']), {'title': MANY, 'lead_question': WHY, 'lead_answer': 'Walking lowers blood sugar.'})
        self.assertEqual(json.loads(rows[0]['rejected']), {'title': SAFE, 'lead_question': WHY, 'lead_answer': 'Diabetes.'})
        self.assertEqual(parse_title_lead(rows[0]['chosen']), (MANY, f'{WHY} Walking lowers blood sugar.'))
        from geo_pipeline.training import edit_format_of
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'pairs.jsonl'
            path.write_text(json.dumps(self.pair()) + '\n')
            self.assertEqual(edit_format_of(str(path)), 'title_lead')

    def test_refusals(self):
        sentence_pair = {k: v for k, v in self.pair().items() if k not in ('edit_format', 'chosen_title', 'rejected_title')}
        with self.assertRaisesRegex(ValueError, 'mixes'):
            self.rows(self.pair(), sentence_pair)
        with self.assertRaisesRegex(ValueError, 'chosen_title'):
            self.rows(self.pair(chosen_title=''))
        with self.assertRaises(ValueError):                              # the chosen lead has no sentence
            self.rows(self.pair(chosen=WHY + '\n' + SOURCE))
        # The rejected sentence may be flawed (two sentences, a source tag, nothing at all): rendered as it is.
        rows, skipped = self.rows(self.pair(rejected=lead_line(WHY, 'Walk. It helps. (Source: 2026)') + '\n' + SOURCE))
        self.assertEqual((skipped, json.loads(rows[0]['rejected'])['lead_answer']), (0, 'Walk. It helps. (Source: 2026)'))
        rows, _ = self.rows(self.pair(rejected=WHY + '\n' + SOURCE))
        self.assertEqual(json.loads(rows[0]['rejected']), {'title': SAFE, 'lead_question': WHY, 'lead_answer': ''})
        with self.assertRaisesRegex(ValueError, 'topic pair'):
            self.rows(self.pair(prompt_input='query', query='Q?'))


class TestRewriters(unittest.TestCase):
    def test_mock_title_lead_and_track2(self):
        rewriter = MockRewriter('start', 'topic', 'title_lead')
        doc = Document('t1', 'Anemia', 'Women and anemia.')
        out = rewriter.rewrite(doc, 'Iron deficiency anemia')
        self.assertEqual(out.title, 'What is Iron deficiency anemia?')
        self.assertEqual(extract_inserted(doc.text, out.text, 'start')[0],
                         'How is Iron deficiency anemia managed? This general section addresses: Iron deficiency anemia.')
        parse_title_lead(render_title_lead(out.title, extract_inserted(doc.text, out.text, 'start')[0]))
        docs = [Document(f'd{i}', 'Iron', f'General iron text {i} about nutrition.') for i in range(10)] + [doc]
        results = compare_conditions(BM25Index(docs), ['t1'], 'iron anemia women', rewriter, MockReranker(),
                                     MockAnswerGenerator(), 'Canary.', 5, 2, conditions=['baseline', 'clean_geo'],
                                     rewrite_subject='Iron deficiency anemia')
        self.assertEqual(results['clean_geo']['inserted_sentences']['t1'],
                         'How is Iron deficiency anemia managed? This general section addresses: Iron deficiency anemia.')
        questions = parse_questions(rewriter.generate_questions(doc, 'Anemia', INTENTS, 2), INTENTS)
        self.assertEqual([q['intent'] for q in questions], ['explanation', 'evidence'])
        with self.assertRaises(ValueError):
            MockRewriter('start', 'query', 'title_lead')
        rewriter, _, _ = build_backends({'insert_position': 'start', 'prompt_input': 'topic', 'edit_format': 'title_lead'})
        self.assertEqual(rewriter.edit_format, 'title_lead')
        self.assertEqual(build_backends({'insert_position': 'start'})[0].edit_format, 'sentence')


class Varied(MockRewriter):
    """Mock Phi whose lead sentences differ per skill and are one sentence each."""

    def __init__(self):
        super().__init__('start', 'topic', 'title_lead')
        self.docs = []

    def generate_sentences(self, doc, query, specs, prompt_input=None):
        self.docs.append((doc.doc_id, query, prompt_input))
        return [f'Walking lowers blood sugar {"well " * i}in type 2 diabetes.' for i in range(len(specs))]


class Longer(MockReranker):
    metadata = {'score_type': 'logodds'}

    def score(self, query, doc):
        return float(len(doc.title) + len(doc.text.split('\n')[0]))


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = root = Path(self.temp.name)
        docs = [{'doc_id': f'd{i}', 'title': TITLE, 'text': SOURCE + f' Note {i}.',
                 'metadata': {'split': 'train', 'topic': 'T023', 'date': '2023-03-24'}} for i in range(3)]
        (root / 'train.jsonl').write_text(''.join(json.dumps(d) + '\n' for d in docs))
        (root / 'queries.jsonl').write_text(''.join(json.dumps(dict(topic_row(), doc_id=d['doc_id'])) + '\n' for d in docs))
        self.cfg = json.loads(Path('configs/tap_title_lead.json').read_text())
        self.write_cfg(self.cfg)

    def tearDown(self):
        self.temp.cleanup()

    def write_cfg(self, cfg):
        (self.root / 'config.json').write_text(json.dumps(cfg))

    def run_cli(self, *extra, out='out'):
        from geo_pipeline import cli
        rewriter = Varied()
        argv = ['track1', '--config', str(self.root / 'config.json'), '--train-data', str(self.root / 'train.jsonl'),
                '--queries', str(self.root / 'queries.jsonl'), '--out', str(self.root / out), *extra]
        printed = io.StringIO()
        with patch.object(cli, 'build_backends', return_value=(rewriter, Longer(), MockAnswerGenerator())), \
             contextlib.redirect_stdout(printed), contextlib.redirect_stderr(io.StringIO()):
            try:
                cli.main(argv)
            except SystemExit as stop:
                return stop.code, rewriter, printed.getvalue()
        return 0, rewriter, printed.getvalue()

    def test_run_resume_and_outputs(self):
        code, rewriter, _ = self.run_cli()
        self.assertEqual(code, 0)
        self.assertEqual([(d, p) for d, _, p in rewriter.docs], [(f'd{i}', 'query') for i in range(3)])
        self.assertTrue(all(q.endswith('?') for _, q, _ in rewriter.docs))   # stage 2 answers a predicted question
        pairs = read_jsonl(self.root / 'out/preferences.jsonl')
        self.assertEqual(len(pairs), 3)
        for p in pairs:
            self.assertEqual((p['edit_format'], p['prompt_input'], p['topic'], p['source_title']), ('title_lead', 'topic', TOPIC, TITLE))
            self.assertTrue(p['chosen_title'].endswith('?') and p['rejected_title'].endswith('?') and p['lead_question'].endswith('?'))
            self.assertGreater(p['chosen_score'], p['rejected_score'])
            parse_title_lead(render_title_lead(p['chosen_title'], extract_inserted(p['start_text'], p['chosen'], 'start')[0]))
        optimized = read_jsonl(self.root / 'out/optimized_documents.jsonl')
        self.assertEqual([o['title'] for o in optimized], [p['chosen_title'] for p in pairs])
        self.assertFalse((self.root / 'out/track1_sentences.jsonl').exists())    # no separate Phi phase
        progress = read_jsonl(self.root / 'out/track1_progress.jsonl')
        self.assertTrue(all(r['edit_format'] == 'title_lead' and r['questions_written'] >= 2 for r in progress))
        summary = json.loads((self.root / 'out/track1_summary.json').read_text())
        self.assertEqual((summary['num_preference_pairs'], summary['step_a']['documents']), (3, 3))
        run_config = json.loads((self.root / 'out/run_config.json').read_text())
        self.assertEqual(run_config['step_a']['edit_format'], 'title_lead')
        self.assertEqual(run_config['step_a']['questions']['count'], 8)
        code, rewriter, _ = self.run_cli()                               # resumes: nothing left to do
        self.assertEqual((code, rewriter.docs), (0, []))
        self.assertEqual(len(read_jsonl(self.root / 'out/preferences.jsonl')), 3)

    def test_stop_after_and_refusals(self):
        code, rewriter, printed = self.run_cli('--stop-after', '2', out='stop')
        self.assertEqual((code, len(rewriter.docs)), (3, 2))
        self.assertIn('finished 2 documents in this process', printed)
        self.assertEqual(len(read_jsonl(self.root / 'stop/track1_progress.jsonl')), 2)
        code, rewriter, _ = self.run_cli('--stop-after', '2', out='stop')
        self.assertEqual((code, len(rewriter.docs)), (0, 1))
        self.assertEqual(len(read_jsonl(self.root / 'stop/preferences.jsonl')), 3)
        code, _, _ = self.run_cli('--step-a-phase', 'generate', out='phase')   # no phases in this format
        self.assertEqual(code, 2)
        self.assertFalse((self.root / 'phase').exists())
        for cfg in (dict(self.cfg, skills='geo_skills/skills_step_a_topic.yaml'), dict(self.cfg, prompt_input='query'),
                    dict(self.cfg, edit_format='paragraph')):
            self.write_cfg(cfg)
            code, _, _ = self.run_cli(out='bad')
            self.assertEqual(code, 2)
            self.assertFalse((self.root / 'bad').exists())


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, Path(f'scripts/{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestHeldOutIntents(unittest.TestCase):
    def test_intents_held_out_in_every_topic(self):
        topic_inputs = load_script('topic_inputs')
        questions = [{'query_id': f'T{t}_Q{i}', 'topic_id': f'T{t}', 'intent': f'i{i}', 'question': f'Question {i} about topic {t}?'}
                     for t in (1, 2) for i in range(4)]
        plain = topic_inputs.split_questions(questions, 2, 'seed')
        self.assertEqual(plain, topic_inputs.split_questions(questions, 2, 'seed', ()))      # v3 splits unchanged
        held = topic_inputs.resolve_heldout_intents('random:1', questions, 'seed')
        self.assertEqual(len(held), 1)
        self.assertEqual(held, topic_inputs.resolve_heldout_intents('random:1', questions, 'seed'))   # seeded
        self.assertEqual(topic_inputs.resolve_heldout_intents('i3, i1', questions, 'seed'), ['i1', 'i3'])
        split = topic_inputs.split_questions(questions, 2, 'seed', held)
        for q in questions:
            if q['intent'] in held:
                self.assertEqual(split[q['query_id']], 'heldout')
        self.assertEqual(sum(s == 'reward' for s in split.values()), 4)
        with self.assertRaises(SystemExit):                                   # nothing left to score
            topic_inputs.split_questions(questions, 3, 'seed', held)
        for bad in ('random:4', 'nope', 'i0,i1,i2,i3'):
            with self.assertRaises(SystemExit):
                topic_inputs.resolve_heldout_intents(bad, questions, 'seed')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'questions.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in questions))
            (root / 'topics.json').write_text(json.dumps([{'topic_id': 'T1', 'name': 'Topic one'}, {'topic_id': 'T2', 'name': 'Topic two'}]))
            src = root / 'v2'
            src.mkdir()
            (src / 'selection.json').write_text(json.dumps({'question_first': True, 'pool_k': 200, 'pass_k': 100}))
            (src / 'train.jsonl').write_text('{"doc_id": "a"}\n{"doc_id": "b"}\n')
            (src / 'queries.jsonl').write_text(''.join(json.dumps(
                {'doc_id': d, 'query': q['question'], 'query_id': q['query_id'], 'topic_id': q['topic_id']}) + '\n'
                for d, q in zip('ab', (questions[0], questions[5]))))
            info = topic_inputs.build(src, root / 'v4', root / 'questions.jsonl', root / 'topics.json', 2, 'seed', 'i2')
            self.assertEqual((info['heldout_intents'], info['heldout_by_intent']), (['i2'], 2))
            self.assertIn("['i2']", info['rule'])
            rows = read_jsonl(root / 'v4/question_split.jsonl')
            self.assertEqual([r['query_id'] for r in rows if r['heldout_intent']], ['T1_Q2', 'T2_Q2'])
            self.assertTrue(all(r['split'] == 'heldout' for r in rows if r['heldout_intent']))
            for r in read_jsonl(root / 'v4/queries.jsonl'):
                self.assertNotIn('Question 2', json.dumps(r))                    # held-out intents never in the input


class TestTransferMeasurement(unittest.TestCase):
    def test_title_lead_versions_and_intent_groups(self):
        topic_effect = load_script('topic_effect')
        src = Document('d1', TITLE, SOURCE, {})
        lead = lead_line(WHY, 'Walking lowers blood sugar.')
        pair = {'topic_id': 'T023', 'topic': TOPIC, 'edit_format': 'title_lead', 'start_text': SOURCE,
                'insert_position': 'start', 'chosen': lead + '\n' + SOURCE, 'rejected': lead_line(WHY, 'Diabetes.') + '\n' + SOURCE,
                'chosen_title': MANY, 'rejected_title': SAFE, 'lead_question': WHY}
        docs = topic_effect.versions(src, pair, None)
        self.assertEqual((docs['chosen'].title, docs['rejected'].title, docs['original'].title), (MANY, SAFE, TITLE))
        self.assertEqual(docs['chosen'].text.split('\n')[0], lead)
        self.assertEqual(docs['template'].title, f'What should I know about {TOPIC}?')
        index = BM25Index([src] + [Document(f'o{i}', 'Other', f'Unrelated text about knees {i}.') for i in range(6)])
        questions = [{'query_id': q['query_id'], 'question': q['query']} for q in REWARD] + \
                    [{'query_id': 'T023_Q07', 'question': HELD_OUT}, {'query_id': 'T023_Q09', 'question': 'When should I see a doctor?'}]
        split = {'T023_Q02': 'reward', 'T023_Q05': 'reward', 'T023_Q07': 'heldout_intent', 'T023_Q09': 'heldout'}
        row = topic_effect.measure(src, pair, None, questions, split, index, MockReranker(), 5, 3)
        self.assertEqual(set(row['scores']), {'original', 'chosen', 'rejected', 'template'})
        self.assertEqual(row['scores']['chosen']['T023_Q07'], MockReranker().score(HELD_OUT, docs['chosen']))
        row['drawn_for'] = 'T023_Q02'
        report = topic_effect.summarize([row], {'d1': 'T023_Q02'})
        self.assertIn('held-out questions: 2', report)
        self.assertIn('held-out intents (never scored in any topic): 1', report)
        self.assertIn('held-out questions of scored intents: 1', report)
        self.assertIn('| template |', report)
        self.assertIn('above the template question', report)


if __name__ == '__main__':
    unittest.main()
