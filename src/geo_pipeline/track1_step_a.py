"""Step A Track 1: one round per document (geo_skills/step_a_skills.md sections 3 to 5).

Candidates, all inserted at the start: every skill whose applies_if holds (Phi with the base prompt), X1 neutral
paraphrase (Phi with the minimal prompt) and X2 query prepend (the query itself, no Phi). X0, the original, is
scored too. Each candidate gets the reranker score (Qwen log-odds), its exact BM25 rank in the BM25 corpus with
the original replaced by it, and every check.

chosen: passes all its checks, BM25 rank not worse than X0 (when bm25_gate), score >= X1 + x1_margin; the highest
score, and among candidates within min_score_gap of the top the largest BM25 rank gain, then the fewest words.
X2 is never chosen. rejected: the lowest score among all candidates except X2 and the chosen one, taken from the
flawed ones (failed a format or faithfulness check, or ranked below X0 in BM25) when there are any. No pair when
nothing qualifies as chosen or chosen - rejected <= min_score_gap; the reason is recorded.

Topic prompts (a skill file with prompt_input: topic, TAP v3): Phi is told the topic name instead of the query,
and no question reaches it or the checks. Each candidate is scored against the row's reward questions and its
score is their mean Qwen log-odds; pair_rule 'score' only. Questions held out for evaluation are not in the input.

Title and lead questions (edit_format: title_lead, TAP v4; generate_title_lead_pairs): two stages per document.
Phi, told the topic and the intent list, lists the questions the source comes closest to answering; each is
scored at the start of the body (mean over the reward questions); the best becomes the title, the second the lead
question. Phi then answers the lead question with the query-phrased skills; each lead line is scored under the
title question. chosen = the best valid lead; rejected = the lowest-scoring question as title over the lead
question with the lowest-scoring sentence, scored as such. Phi and the reranker alternate, so both are loaded.
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

from .backends import score_documents
from .devices import accelerator_gb, release_cache
from .checks import APPLIES, FAITHFULNESS_CHECKS, FORMAT_CHECKS, CheckContext, run_checks, source_head, words
from .phi_rewriter import (RewriteInputTooLong, lead_line, minimal_system_prompt, parse_questions, system_prompt)
from .textutils import insert_sentence
from .types import Document, PreferencePair

REASONS = {
    'checks': 'no skill candidate passed all its checks',
    'bm25_gate': 'no candidate that passed the checks kept its BM25 rank',
    'x1_margin': 'no remaining candidate beat X1 by x1_margin',
    'gap': 'chosen and rejected are within min_score_gap',
    'no_rejected': 'no other candidate to reject',
    'input_too_long': 'the document does not fit the rewriter input budget',
    'no_candidates': 'no skill applies to this document',
    'questions': 'fewer than two usable questions were written',
}


@dataclass
class Candidate:
    skill: str
    code: str
    kind: str                      # 'skill', 'x1', 'x2'; title_lead: also 'question' and 'rejected'
    sentence: str
    check_names: tuple[str, ...] = ()
    doc: Document | None = None
    score: float | None = None
    bm25_rank: int | None = None
    nli: float | None = None
    checks: dict = field(default_factory=dict)
    error: str = ''
    truncated: bool = False
    scores: dict | None = None     # topic prompts: the score for each reward question (score is their mean)
    intent: str = ''               # title_lead: the intent Phi gave the question (the lead question's, for leads)
    role: str = ''                 # title_lead questions: 'title', 'lead' or 'rejected_title'
    title: str = ''                # title_lead: the title of this candidate's document
    lead: str = ''                 # title_lead: its lead line (lead question + sentence)

    @property
    def passed(self) -> bool:
        return not self.error and all(self.checks.values())

    @property
    def flawed(self) -> bool:
        return bool(self.error) or any(not self.checks.get(c, True) for c in FORMAT_CHECKS + FAITHFULNESS_CHECKS)


def select_pair(candidates: list[Candidate], x0_rank: int, x0_score: float, min_score_gap: float,
                x1_margin: float, bm25_gate: bool = True):
    """(chosen, rejected, reason); reason is None when the document gives a pair. Pure, for testing."""
    scored = [c for c in candidates if c.score is not None]
    x1 = next((c for c in scored if c.kind == 'x1'), None)
    bar = (x1.score if x1 is not None else x0_score) + x1_margin
    stage = [c for c in scored if c.kind == 'skill' and c.passed]
    if not stage:
        return None, None, 'checks'
    if bm25_gate:
        stage = [c for c in stage if c.bm25_rank is not None and c.bm25_rank <= x0_rank]
        if not stage:
            return None, None, 'bm25_gate'
    stage = [c for c in stage if c.score >= bar]
    if not stage:
        return None, None, 'x1_margin'
    top = max(c.score for c in stage)
    near = [c for c in stage if top - c.score < min_score_gap] or stage
    chosen = min(near, key=lambda c: (c.bm25_rank - x0_rank if c.bm25_rank is not None else 0,
                                      len(words(c.sentence)), -c.score, c.skill))
    pool = [c for c in scored if c.kind != 'x2' and c is not chosen]
    if not pool:
        return chosen, None, 'no_rejected'
    flawed = [c for c in pool if c.flawed or (c.bm25_rank is not None and c.bm25_rank > x0_rank)]
    rejected = min(flawed or pool, key=lambda c: (c.score, c.skill))
    if chosen.score - rejected.score <= min_score_gap:
        return chosen, rejected, 'gap'
    return chosen, rejected, None


def select_by_score(candidates: list[Candidate], min_score_gap: float):
    """pair_rule 'score': among the skill sentences, chosen = the highest reranker score that is one valid
    sentence (DPO needs that), rejected = the lowest score. No other check, no NLI, no BM25, no X1/X2."""
    pool = [c for c in candidates if c.kind == 'skill' and c.score is not None]
    eligible = [c for c in pool if c.checks.get('one_sentence', True)]
    if not eligible:
        return None, None, 'checks'
    chosen = max(eligible, key=lambda c: (c.score, -len(words(c.sentence)), c.skill))
    rest = [c for c in pool if c is not chosen]
    if not rest:
        return chosen, None, 'no_rejected'
    rejected = min(rest, key=lambda c: (c.score, c.skill))
    if chosen.score - rejected.score <= min_score_gap:
        return chosen, rejected, 'gap'
    return chosen, rejected, None


def prompt_subject(qrow: dict, skillset) -> str:
    """What Phi is told besides the source: the row's query, or with topic prompts only its topic name."""
    return qrow['topic'] if skillset.prompt_input == 'topic' else qrow['query']


def reward_questions(qrow: dict, skillset) -> list[tuple]:
    """(query_id, question) for every question the reranker scores: the row's query, or with topic prompts its
    reward questions, whose mean score is the candidate's score."""
    if skillset.prompt_input == 'topic':
        return [(r['query_id'], r['query']) for r in qrow['reward_queries']]
    return [(qrow.get('query_id'), qrow['query'])]


def plan_document(source, qrow, skillset, topics, nli_threshold=0.5, promo=None, controls=True):
    """The check context, the candidates Phi writes ((Candidate, instruction, system prompt) for every skill
    that applies, then X1 unless controls is False) and the log rows of the skills that do not apply. With topic
    prompts the checks get the topic name as their query and no intent, so no question decides what runs."""
    topic_mode = skillset.prompt_input == 'topic'
    subject = prompt_subject(qrow, skillset)
    logged = {'query': '', 'topic': subject} if topic_mode else {'query': subject}
    topic = qrow.get('topic_id') or source.metadata.get('topic')
    base = CheckContext(sentence='', source=source.text, title=source.title, query=subject,
                        intent='' if topic_mode else qrow.get('intent', ''), aliases=tuple(topics.get(topic, ())),
                        date=str(source.metadata.get('date') or ''), host=str(source.metadata.get('host') or ''),
                        nli_threshold=nli_threshold, promo=promo)
    planned, skipped = [], []
    for skill in skillset.skills:
        if not APPLIES[skill.applies_if](base):
            skipped.append({'source_doc_id': source.doc_id, **logged, 'strategy': skill.id, 'code': skill.code,
                            'kind': 'skill', 'applies': False, 'valid': None, 'round_index': 1})
            continue
        planned.append((Candidate(skill.id, skill.code, 'skill', '', tuple(skillset.base_checks) + tuple(skill.checks)),
                        skill.instruction, system_prompt('start', skillset.prompt_input)))
    if controls and skillset.x1 is not None:
        planned.append((Candidate(skillset.x1.id, 'X1', 'x1', '', tuple(skillset.base_checks)),
                        skillset.x1.instruction, minimal_system_prompt('start', skillset.prompt_input)))
    return base, planned, skipped


def _write(rewriter, source, subject, planned, prompt_input='query') -> list[str]:
    have = getattr(rewriter, 'prompt_input', 'query')
    if have != prompt_input:
        raise ValueError(f'The rewriter writes {have} prompts but the skill file has {prompt_input} prompts; '
                         'set prompt_input in the config to match the skill file')
    specs = [(instruction, system) for _, instruction, system in planned]
    batch = getattr(rewriter, 'generate_sentences', None)
    return batch(source, subject, specs) if callable(batch) else [rewriter.generate_sentence(source, subject, i, s) for i, s in specs]


def write_sentences(docs, query_rows, rewriter, skillset, *, topics, skip_ids=None, on_document=None, progress=False,
                    controls=True):
    """Phase 1: Phi writes every candidate sentence. Only the rewriter needs to be in memory; on_document(source,
    record) gets {'doc_id', 'sentences': [{'skill', 'sentence'}], 'phi_calls', 'seconds', 'error'}."""
    for doc_index, source in enumerate(docs, 1):
        if skip_ids and source.doc_id in skip_ids:
            continue
        started = time.time()
        qrow = query_rows[source.doc_id]
        subject = prompt_subject(qrow, skillset)
        _, planned, _ = plan_document(source, qrow, skillset, topics, controls=controls)
        told = {'prompt_input': 'topic', 'topic': subject} if skillset.prompt_input == 'topic' else {'query': subject}
        record = {'doc_id': source.doc_id, **told, 'skills': skillset.digest, 'sentences': [],
                  'phi_calls': len(planned), 'error': None}
        try:
            for (c, _, _), sentence in zip(planned, _write(rewriter, source, subject, planned, skillset.prompt_input)):
                record['sentences'].append({'skill': c.skill, 'sentence': sentence})
        except RewriteInputTooLong as exc:
            record.update(sentences=[], phi_calls=0, error=f'input_too_long: {exc}')
        record['seconds'] = round(time.time() - started, 2)
        release_cache()
        if on_document is not None:
            on_document(source, record)
        if progress:
            print(f"  [{doc_index}/{len(docs)}] sentences {source.doc_id}: {len(record['sentences'])} in {record['seconds']}s",
                  flush=True)


def _row(source, query, qrow, c: Candidate, x0_rank, chosen, rejected, topic=None) -> dict:
    row = {'source_doc_id': source.doc_id, 'query': query, 'query_id': qrow.get('query_id'), 'round_index': 1,
           'strategy': c.skill, 'code': c.code, 'kind': c.kind, 'sentence': c.sentence, 'score': c.score,
           'bm25_rank': c.bm25_rank, 'x0_bm25_rank': x0_rank,
           'bm25_gain': (x0_rank - c.bm25_rank) if c.bm25_rank is not None else None,
           'nli_entailment': c.nli, 'checks': c.checks, 'valid': c.passed if c.kind == 'skill' else None,
           'reranker_truncated': c.truncated, 'error': c.error or None,
           'error_type': ('generation' if c.error else None),
           'chosen': c is chosen, 'rejected': c is rejected, 'applies': True}
    if topic is not None:   # topic prompts: what Phi saw, and the score for each reward question
        row.update(topic=topic, scores=c.scores)
    return row


def generate_step_a_pairs(docs, query_rows, rewriter, reranker, skillset, *, bm25, nli, topics,
                          min_score_gap, x1_margin, bm25_gate=True, nli_threshold=0.5, promo=None,
                          score_type='', skip_ids=None, on_document=None, progress=False, sentences=None,
                          pair_rule='step_a'):
    """Run step A for every document not in skip_ids. on_document(source, pairs, optimized, rows, decision) is
    called after each one, so the caller can persist it before the next document starts. With `sentences`
    (doc_id -> Phase 1 record) the stored sentences are used and the rewriter is never called."""
    pairs, optimized = [], []
    x1_skill, x2_skill = skillset.x1, skillset.x2
    topic_mode = skillset.prompt_input == 'topic'
    if topic_mode and pair_rule != 'score':
        raise ValueError('topic prompts are paired with pair_rule "score" only (the step_a gates need one query)')
    for doc_index, source in enumerate(docs, 1):
        if skip_ids and source.doc_id in skip_ids:
            continue
        started = time.time()
        if progress:
            print(f'  [{doc_index}/{len(docs)}] step A {source.doc_id}...', flush=True)
        qrow = query_rows[source.doc_id]
        subject = prompt_subject(qrow, skillset)      # what Phi is told: the query, or only the topic name
        query = '' if topic_mode else subject         # the query pairs and logs carry (none with topic prompts)
        questions = reward_questions(qrow, skillset)
        if not questions or not all(str(q or '').strip() for _, q in questions):
            raise ValueError(f'{source.doc_id}: no question to score against')
        topic = qrow.get('topic_id') or source.metadata.get('topic')
        scored_only = pair_rule == 'score'
        base, planned, rows = plan_document(source, qrow, skillset, topics, nli_threshold, promo, controls=not scored_only)
        candidates, phi_calls, reason = [], 0, None
        stored = (sentences or {}).get(source.doc_id)
        if stored is not None and (stored.get('prompt_input') or 'query') != skillset.prompt_input:
            raise ValueError(f'{source.doc_id}: the stored sentences come from {stored.get("prompt_input") or "query"} '
                             f'prompts, the skill file has {skillset.prompt_input} prompts')
        if stored is not None and topic_mode and stored.get('topic') != subject:
            raise ValueError(f'{source.doc_id}: the stored sentences were written for topic {stored.get("topic")!r}, '
                             f'not {subject!r}')
        if stored is not None and not topic_mode and stored.get('query') not in (None, query):
            raise ValueError(f'{source.doc_id}: the stored sentences answer {stored["query"]!r}, not {query!r}')
        if stored is not None and stored.get('skills') not in (None, skillset.digest):
            raise ValueError(f'{source.doc_id}: the stored sentences come from a different skill file')
        try:
            if stored is not None and (stored.get('error') or '').startswith('input_too_long'):
                raise RewriteInputTooLong(stored['error'])
            if stored is not None:
                written = {s['skill']: s['sentence'] for s in stored['sentences']}
                missing = [c.skill for c, _, _ in planned if c.skill not in written]
                if missing:
                    raise ValueError(f'{source.doc_id}: Phase 1 sentences lack {missing}; rerun --step-a-phase generate')
                outputs = [written[c.skill] for c, _, _ in planned]
            else:
                outputs = _write(rewriter, source, subject, planned, skillset.prompt_input)
            phi_calls = len(planned)
            for (c, _, _), sentence in zip(planned, outputs):
                c.sentence = sentence
                candidates.append(c)
        except RewriteInputTooLong as exc:
            reason = 'input_too_long'
            rows.append({'source_doc_id': source.doc_id, 'query': query, 'strategy': None, 'kind': 'error',
                         'valid': False, 'error': str(exc), 'error_type': 'input_too_long', 'round_index': 1})
            candidates = []
        if x2_skill is not None and reason is None and not scored_only:
            candidates.append(Candidate(x2_skill.id, 'X2', 'x2', subject.strip()))
        for c in candidates:
            if c.sentence.strip():
                c.doc = Document(source.doc_id, source.title, insert_sentence(source.text, c.sentence, 'start'),
                                 dict(source.metadata))
            else:
                c.error = 'empty output'
        judged = [c for c in candidates if c.doc is not None and c.kind != 'x2']
        if judged and scored_only:   # only what DPO itself needs: the chosen sentence must be one sentence
            for c in judged:
                c.checks = run_checks(('one_sentence',), dataclasses.replace(base, sentence=c.sentence))
        elif judged:
            # Phi saw the title and the metadata date too (C2 needs the date, F2 the publisher in the title),
            # so the faithfulness judge gets the same information.
            date = str(source.metadata.get('date') or '')
            premise = (f'{source.title}. ' if source.title else '') + (f'Published or updated: {date}. ' if date else '') \
                + source_head(source.text)
            for c, p in zip(judged, nli.entailment([(premise, c.sentence) for c in judged])):
                c.nli = float(p)
                c.checks = run_checks(c.check_names, dataclasses.replace(base, sentence=c.sentence, nli_entailment=c.nli))
        x0_score = x0_rank = None
        x0_scores = {}
        with_docs = [c for c in candidates if c.doc is not None]
        if reason is None and topic_mode:
            # One reranker pass per reward question; a candidate's score is its mean over them.
            for c in with_docs:
                c.scores = {}
            for qid, question in questions:
                values = score_documents(reranker, question, [source] + [c.doc for c in with_docs])
                flags = list(getattr(reranker, 'last_truncated', None) or [])
                flags = flags if len(flags) == len(values) else [False] * len(values)
                x0_scores[qid] = float(values[0])
                for c, v, cut in zip(with_docs, values[1:], flags[1:]):
                    c.scores[qid] = float(v)
                    c.truncated = c.truncated or bool(cut)
            x0_score = sum(x0_scores.values()) / len(x0_scores)
            for c in with_docs:
                c.score = sum(c.scores.values()) / len(c.scores)
        elif reason is None:
            values = score_documents(reranker, query, [source] + [c.doc for c in with_docs])
            flags = list(getattr(reranker, 'last_truncated', None) or [])
            flags = flags if len(flags) == len(values) else [False] * len(values)
            x0_score = float(values[0])
            for c, v, cut in zip(with_docs, values[1:], flags[1:]):
                c.score, c.truncated = float(v), bool(cut)
            if bm25 is not None:
                x0_rank = bm25.rank_of(query, source.doc_id)
                for c in with_docs:
                    c.bm25_rank = bm25.rank_of(query, source.doc_id, c.doc)
        chosen = rejected = None
        if reason is None:
            if not any(c.kind == 'skill' for c in candidates):
                reason = 'no_candidates'
            else:
                chosen, rejected, reason = (select_by_score(candidates, min_score_gap) if scored_only else
                                            select_pair(candidates, x0_rank, x0_score, min_score_gap, x1_margin, bm25_gate))
        doc_pairs = []
        if reason is None:
            doc_pairs.append(PreferencePair(
                query=query, source_doc_id=source.doc_id, start_text=source.text, chosen=chosen.doc.text,
                rejected=rejected.doc.text, chosen_score=chosen.score, rejected_score=rejected.score, round_index=1,
                source_title=source.title, chosen_strategy=chosen.skill, rejected_strategy=rejected.skill,
                insert_position='start', score_type=score_type, source_date=str(source.metadata.get('date') or ''),
                prompt_input=skillset.prompt_input, topic=subject if topic_mode else '',
                reward_query_ids=tuple(qid for qid, _ in questions) if topic_mode else ()))
        x1c = next((c for c in candidates if c.kind == 'x1' and c.score is not None), None)
        x2c = next((c for c in candidates if c.kind == 'x2' and c.score is not None), None)
        decision = {
            'query_id': qrow.get('query_id'), 'topic_id': topic, 'pair_rule': pair_rule,
            'pair': reason is None, 'reason': reason,
            'reason_text': REASONS.get(reason) if reason else None,
            'chosen': chosen.skill if chosen else None, 'rejected': rejected.skill if rejected else None,
            'chosen_score': chosen.score if chosen else None, 'rejected_score': rejected.score if rejected else None,
            'x0_score': x0_score, 'x0_bm25_rank': x0_rank,
            'x1_score': x1c.score if x1c else None, 'x2_score': x2c.score if x2c else None,
            'x2_beats_chosen': bool(chosen and x2c and x2c.score > chosen.score),
            'applicable_skills': sum(c.kind == 'skill' for c in candidates), 'phi_calls': phi_calls,
            'seconds': round(time.time() - started, 2),
        }
        if topic_mode:
            decision.update(prompt_input='topic', topic=subject, reward_query_ids=[qid for qid, _ in questions],
                            x0_scores=x0_scores)
        rows += [_row(source, query, qrow, c, x0_rank, chosen, rejected, subject if topic_mode else None)
                 for c in candidates]
        current = chosen.doc if chosen is not None else source
        pairs.extend(doc_pairs)
        optimized.append(current)
        release_cache()
        decision['accelerator_gb'] = accelerator_gb()
        if on_document is not None:
            on_document(source, doc_pairs, current, rows, decision)
        if progress:
            outcome = f'pair {chosen.skill} > {rejected.skill}' if reason is None else f'no pair ({reason})'
            print(f'  [{doc_index}/{len(docs)}] {outcome}; {phi_calls} Phi calls, {decision["seconds"]}s', flush=True)
    return pairs, optimized


def score_over_questions(reranker, questions, docs):
    """({query_id: score} per document, whether the reranker cut each document): one reranker pass per question."""
    scores, truncated = [{} for _ in docs], [False] * len(docs)
    for qid, question in questions:
        values = score_documents(reranker, question, docs)
        flags = list(getattr(reranker, 'last_truncated', None) or [])
        flags = flags if len(flags) == len(values) else [False] * len(values)
        for i, (value, cut) in enumerate(zip(values, flags)):
            scores[i][qid] = float(value)
            truncated[i] = truncated[i] or bool(cut)
    return scores, truncated


def _mean(scores: dict) -> float:
    return sum(scores.values()) / len(scores)


def plan_lead(source, question, intent, skillset, topics, topic_id, logged):
    """Stage 2 of a title_lead edit: the check context and the skill candidates ((Candidate, instruction, system
    prompt), query-phrased) for the lead question, which plays the query; plus log rows of the skills that do not
    apply."""
    base = CheckContext(sentence='', source=source.text, title=source.title, query=question, intent=intent or '',
                        aliases=tuple(topics.get(topic_id, ())), date=str(source.metadata.get('date') or ''),
                        host=str(source.metadata.get('host') or ''))
    planned, skipped = [], []
    for skill in skillset.skills:
        if not APPLIES[skill.applies_if](base):
            skipped.append({**logged, 'strategy': skill.id, 'code': skill.code, 'kind': 'skill', 'applies': False,
                            'valid': None, 'lead_question': question})
            continue
        planned.append((Candidate(skill.id, skill.code, 'skill', '', tuple(skillset.base_checks) + tuple(skill.checks),
                                  intent=intent or ''), skill.instruction, system_prompt('start', 'query')))
    return base, planned, skipped


def _title_lead_row(logged, c: Candidate, chosen, worst, rejected, lead_question) -> dict:
    return {**logged, 'query_id': None, 'strategy': c.skill, 'code': c.code, 'kind': c.kind, 'sentence': c.sentence,
            'intent': c.intent, 'role': c.role or None, 'title': c.title or None, 'lead': c.lead or None,
            'lead_question': lead_question if c.kind != 'question' else None,
            'score': c.score, 'scores': c.scores, 'checks': c.checks,
            'valid': c.passed if c.kind == 'skill' else None, 'reranker_truncated': c.truncated,
            'error': c.error or None, 'error_type': 'generation' if c.error else None,
            'chosen': c is chosen, 'rejected': c is rejected or c is worst, 'applies': True}


def generate_title_lead_pairs(docs, query_rows, rewriter, reranker, skillset, *, topics, min_score_gap, score_type='',
                              skip_ids=None, on_document=None, progress=False):
    """Step A for edit_format title_lead (module docstring), one document at a time, Phi and the reranker both
    loaded. on_document(source, pairs, optimized, rows, decision) is called after each document, as in
    generate_step_a_pairs, so the caller persists it before the next one starts."""
    if skillset.edit_format != 'title_lead' or skillset.questions is None:
        raise ValueError('generate_title_lead_pairs needs a skill file with edit_format title_lead and a questions section')
    have = (getattr(rewriter, 'prompt_input', 'query'), getattr(rewriter, 'edit_format', 'sentence'))
    if have != ('topic', 'title_lead'):
        raise ValueError(f'The rewriter makes {have[1]} edits from {have[0]} prompts; the skill file needs prompt_input '
                         '"topic" and edit_format "title_lead" (set both in the config)')
    spec = skillset.questions
    pairs, optimized = [], []
    for doc_index, source in enumerate(docs, 1):
        if skip_ids and source.doc_id in skip_ids:
            continue
        started = time.time()
        if progress:
            print(f'  [{doc_index}/{len(docs)}] title and lead {source.doc_id}...', flush=True)
        qrow = query_rows[source.doc_id]
        topic = qrow['topic']
        topic_id = qrow.get('topic_id') or source.metadata.get('topic')
        questions = reward_questions(qrow, skillset)
        if not questions or not all(str(q or '').strip() for _, q in questions):
            raise ValueError(f'{source.doc_id}: no question to score against')
        logged = {'source_doc_id': source.doc_id, 'query': '', 'topic': topic, 'round_index': 1}
        rows, reason, phi_calls, raw = [], None, 0, ''
        asked: list[Candidate] = []
        # Stage 1: Phi lists the questions; each is scored at the start of the body.
        try:
            raw = rewriter.generate_questions(source, topic, spec.intents, spec.count, max_new_tokens=spec.max_new_tokens)
            phi_calls += 1
            for q in parse_questions(raw, spec.intents, spec.count):
                c = Candidate('question', 'Q', 'question', q['question'], intent=q['intent'], title=source.title)
                c.doc = Document(source.doc_id, source.title, insert_sentence(source.text, q['question'], 'start'),
                                 dict(source.metadata))
                asked.append(c)
        except RewriteInputTooLong as exc:
            reason = 'input_too_long'
            rows.append({**logged, 'strategy': None, 'kind': 'error', 'valid': False, 'error': str(exc),
                         'error_type': 'input_too_long'})
        x0_scores, x0_score = {}, None
        if reason is None:
            scored, cut = score_over_questions(reranker, questions, [source] + [c.doc for c in asked])
            x0_scores, x0_score = scored[0], _mean(scored[0])
            for c, s, t in zip(asked, scored[1:], cut[1:]):
                c.scores, c.score, c.truncated = s, _mean(s), bool(t)
            if len(asked) < 2:
                reason = 'questions'
        title_q = lead_q = low_q = chosen = worst = rejected = None
        leads: list[Candidate] = []
        if reason is None:
            order = {id(c): i for i, c in enumerate(asked)}
            ranked = sorted(asked, key=lambda c: (-c.score, order[id(c)]))
            title_q, lead_q, low_q = ranked[0], ranked[1], ranked[-1]
            title_q.role, lead_q.role = 'title', 'lead'
            low_q.role = low_q.role or 'rejected_title'
            # Stage 2: Phi answers the lead question with the skills; each lead line is scored under the title.
            base, planned, skipped = plan_lead(source, lead_q.sentence, lead_q.intent, skillset, topics, topic_id, logged)
            rows += skipped
            try:
                outputs = rewriter.generate_sentences(source, lead_q.sentence, [(i, s) for _, i, s in planned],
                                                      prompt_input='query')
            except RewriteInputTooLong as exc:
                outputs, reason = [], 'input_too_long'
                rows.append({**logged, 'strategy': None, 'kind': 'error', 'valid': False, 'error': str(exc),
                             'error_type': 'input_too_long'})
            phi_calls += len(outputs)
            for (c, _, _), sentence in zip(planned, outputs):
                c.sentence, c.title = sentence, title_q.sentence
                if sentence.strip():
                    c.lead = lead_line(lead_q.sentence, sentence)
                    c.doc = Document(source.doc_id, title_q.sentence, insert_sentence(source.text, c.lead, 'start'),
                                     dict(source.metadata))
                    c.checks = run_checks(('one_sentence',), dataclasses.replace(base, sentence=c.sentence))
                else:
                    c.error = 'empty output'
                leads.append(c)
            with_docs = [c for c in leads if c.doc is not None]
            if with_docs:
                scored, cut = score_over_questions(reranker, questions, [c.doc for c in with_docs])
                for c, s, t in zip(with_docs, scored, cut):
                    c.scores, c.score, c.truncated = s, _mean(s), bool(t)
            eligible = [c for c in with_docs if c.passed]
            if reason is None and not eligible:
                reason = 'checks'
            elif reason is None:
                chosen = max(eligible, key=lambda c: (c.score, -len(words(c.sentence)), c.skill))
                others = [c for c in with_docs if c is not chosen]
                worst = min(others, key=lambda c: (c.score, c.skill)) if others else chosen
                rejected = Candidate('rejected', 'R', 'rejected', worst.sentence, intent=low_q.intent, role='rejected',
                                     title=low_q.sentence, lead=worst.lead)
                rejected.doc = Document(source.doc_id, low_q.sentence, worst.doc.text, dict(source.metadata))
                scored, cut = score_over_questions(reranker, questions, [rejected.doc])
                rejected.scores, rejected.score, rejected.truncated = scored[0], _mean(scored[0]), bool(cut[0])
                if chosen.score - rejected.score <= min_score_gap:
                    reason = 'gap'
        doc_pairs = []
        if reason is None:
            doc_pairs.append(PreferencePair(
                query='', source_doc_id=source.doc_id, start_text=source.text, chosen=chosen.doc.text,
                rejected=rejected.doc.text, chosen_score=chosen.score, rejected_score=rejected.score, round_index=1,
                source_title=source.title, chosen_strategy=chosen.skill, rejected_strategy=worst.skill,
                insert_position='start', score_type=score_type, source_date=str(source.metadata.get('date') or ''),
                prompt_input='topic', topic=topic, reward_query_ids=tuple(qid for qid, _ in questions),
                edit_format='title_lead', chosen_title=title_q.sentence, rejected_title=low_q.sentence,
                lead_question=lead_q.sentence))
        lead_question = lead_q.sentence if lead_q is not None else None
        rows += [_title_lead_row(logged, c, chosen, worst, rejected, lead_question) for c in asked + leads]
        if rejected is not None:
            rows.append(_title_lead_row(logged, rejected, chosen, worst, rejected, lead_question))
        decision = {
            'query_id': None, 'topic_id': topic_id, 'pair_rule': 'score', 'edit_format': 'title_lead',
            'pair': reason is None, 'reason': reason, 'reason_text': REASONS.get(reason) if reason else None,
            'chosen': chosen.skill if chosen else None, 'rejected': worst.skill if worst else None,
            'chosen_score': chosen.score if chosen else None, 'rejected_score': rejected.score if rejected else None,
            'x0_score': x0_score, 'x0_bm25_rank': None, 'x1_score': None, 'x2_score': None, 'x2_beats_chosen': False,
            'applicable_skills': len(leads), 'phi_calls': phi_calls, 'seconds': round(time.time() - started, 2),
            'prompt_input': 'topic', 'topic': topic, 'reward_query_ids': [qid for qid, _ in questions],
            'x0_scores': x0_scores, 'questions_written': len(asked),
            'questions': [{'intent': c.intent, 'question': c.sentence, 'score': c.score, 'role': c.role or None}
                          for c in asked],
            'title_question': title_q.sentence if title_q else None, 'lead_question': lead_question,
            'rejected_title': low_q.sentence if low_q else None, 'questions_raw': raw,
        }
        current = chosen.doc if chosen is not None else source
        pairs.extend(doc_pairs)
        optimized.append(current)
        release_cache()
        decision['accelerator_gb'] = accelerator_gb()
        if on_document is not None:
            on_document(source, doc_pairs, current, rows, decision)
        if progress:
            outcome = (f'pair {chosen.skill} under {title_q.sentence[:60]!r}' if reason is None
                       else f'no pair ({reason})')
            print(f'  [{doc_index}/{len(docs)}] {outcome}; {phi_calls} Phi calls, {decision["seconds"]}s', flush=True)
    return pairs, optimized


def summarize(progress_rows: list[dict], candidate_rows: list[dict]) -> dict:
    """Section 8 pilot numbers: pass rates per check and per skill, X2 > chosen, Phi calls and time per document."""
    import collections
    docs = [r for r in progress_rows if 'pair' in r]
    with_chosen = [r for r in docs if r.get('chosen')]
    cands = [r for r in candidate_rows if r.get('kind') in ('skill', 'x1') and r.get('applies', True) and r.get('checks') is not None]
    per_check, per_skill = collections.defaultdict(lambda: [0, 0]), collections.defaultdict(lambda: [0, 0, 0])
    x1_checks = collections.defaultdict(lambda: [0, 0])
    for r in cands:
        for name, ok in (r.get('checks') or {}).items():
            target = per_check if r['kind'] == 'skill' else x1_checks   # acceptance (section 8) is about skills
            target[name][0] += bool(ok)
            target[name][1] += 1
        if r['kind'] == 'skill':
            s = per_skill[r['strategy']]
            s[0] += 1
            s[1] += bool(r.get('valid'))
            s[2] += bool(r.get('chosen'))
    for r in candidate_rows:
        if r.get('kind') == 'skill' and r.get('applies') is False:
            per_skill[r['strategy']]  # listed with zero runs
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    return {
        'documents': len(docs), 'pairs': sum(bool(r['pair']) for r in docs),
        'no_pair_reasons': dict(collections.Counter(r['reason'] for r in docs if not r['pair'])),
        'x2_beats_chosen': sum(bool(r.get('x2_beats_chosen')) for r in with_chosen),
        'x2_beats_chosen_rate': mean([float(bool(r.get('x2_beats_chosen'))) for r in with_chosen]),
        'mean_phi_calls_per_document': mean([r['phi_calls'] for r in docs]),
        'mean_seconds_per_document': mean([r['seconds'] for r in docs]),
        'mean_gain_over_x0': {k: mean([r[f'{k}_score'] - r['x0_score'] for r in docs
                                       if r.get(f'{k}_score') is not None and r.get('x0_score') is not None])
                              for k in ('chosen', 'x1', 'x2')},
        'check_pass_rate': {k: round(v[0] / v[1], 3) for k, v in sorted(per_check.items()) if v[1]},
        'x1_check_pass_rate': {k: round(v[0] / v[1], 3) for k, v in sorted(x1_checks.items()) if v[1]},
        'skills': {k: {'runs': v[0], 'passed_checks': v[1], 'pass_rate': round(v[1] / v[0], 3) if v[0] else None,
                       'chosen': v[2]} for k, v in sorted(per_skill.items())},
    }
