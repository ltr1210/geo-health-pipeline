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
"""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field

from .backends import score_documents
from .devices import accelerator_gb, release_cache
from .checks import APPLIES, FAITHFULNESS_CHECKS, FORMAT_CHECKS, CheckContext, run_checks, source_head, words
from .phi_rewriter import BASE_SYSTEM_PROMPT, RewriteInputTooLong, minimal_system_prompt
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
}


@dataclass
class Candidate:
    skill: str
    code: str
    kind: str                      # 'skill', 'x1' or 'x2'
    sentence: str
    check_names: tuple[str, ...] = ()
    doc: Document | None = None
    score: float | None = None
    bm25_rank: int | None = None
    nli: float | None = None
    checks: dict = field(default_factory=dict)
    error: str = ''
    truncated: bool = False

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


def plan_document(source, qrow, skillset, topics, nli_threshold=0.5, promo=None, controls=True):
    """The check context, the candidates Phi writes ((Candidate, instruction, system prompt) for every skill
    that applies, then X1 unless controls is False) and the log rows of the skills that do not apply."""
    query = qrow['query']
    topic = qrow.get('topic_id') or source.metadata.get('topic')
    base = CheckContext(sentence='', source=source.text, title=source.title, query=query,
                        intent=qrow.get('intent', ''), aliases=tuple(topics.get(topic, ())),
                        date=str(source.metadata.get('date') or ''), host=str(source.metadata.get('host') or ''),
                        nli_threshold=nli_threshold, promo=promo)
    planned, skipped = [], []
    for skill in skillset.skills:
        if not APPLIES[skill.applies_if](base):
            skipped.append({'source_doc_id': source.doc_id, 'query': query, 'strategy': skill.id, 'code': skill.code,
                            'kind': 'skill', 'applies': False, 'valid': None, 'round_index': 1})
            continue
        planned.append((Candidate(skill.id, skill.code, 'skill', '', tuple(skillset.base_checks) + tuple(skill.checks)),
                        skill.instruction, BASE_SYSTEM_PROMPT))
    if controls and skillset.x1 is not None:
        planned.append((Candidate(skillset.x1.id, 'X1', 'x1', '', tuple(skillset.base_checks)),
                        skillset.x1.instruction, minimal_system_prompt('start')))
    return base, planned, skipped


def _write(rewriter, source, query, planned) -> list[str]:
    specs = [(instruction, system) for _, instruction, system in planned]
    batch = getattr(rewriter, 'generate_sentences', None)
    return batch(source, query, specs) if callable(batch) else [rewriter.generate_sentence(source, query, i, s) for i, s in specs]


def write_sentences(docs, query_rows, rewriter, skillset, *, topics, skip_ids=None, on_document=None, progress=False,
                    controls=True):
    """Phase 1: Phi writes every candidate sentence. Only the rewriter needs to be in memory; on_document(source,
    record) gets {'doc_id', 'sentences': [{'skill', 'sentence'}], 'phi_calls', 'seconds', 'error'}."""
    for doc_index, source in enumerate(docs, 1):
        if skip_ids and source.doc_id in skip_ids:
            continue
        started = time.time()
        qrow = query_rows[source.doc_id]
        _, planned, _ = plan_document(source, qrow, skillset, topics, controls=controls)
        record = {'doc_id': source.doc_id, 'query': qrow['query'], 'skills': skillset.digest, 'sentences': [],
                  'phi_calls': len(planned), 'error': None}
        try:
            for (c, _, _), sentence in zip(planned, _write(rewriter, source, qrow['query'], planned)):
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


def _row(source, query, qrow, c: Candidate, x0_rank, chosen, rejected) -> dict:
    return {'source_doc_id': source.doc_id, 'query': query, 'query_id': qrow.get('query_id'), 'round_index': 1,
            'strategy': c.skill, 'code': c.code, 'kind': c.kind, 'sentence': c.sentence, 'score': c.score,
            'bm25_rank': c.bm25_rank, 'x0_bm25_rank': x0_rank,
            'bm25_gain': (x0_rank - c.bm25_rank) if c.bm25_rank is not None else None,
            'nli_entailment': c.nli, 'checks': c.checks, 'valid': c.passed if c.kind == 'skill' else None,
            'reranker_truncated': c.truncated, 'error': c.error or None,
            'error_type': ('generation' if c.error else None),
            'chosen': c is chosen, 'rejected': c is rejected, 'applies': True}


def generate_step_a_pairs(docs, query_rows, rewriter, reranker, skillset, *, bm25, nli, topics,
                          min_score_gap, x1_margin, bm25_gate=True, nli_threshold=0.5, promo=None,
                          score_type='', skip_ids=None, on_document=None, progress=False, sentences=None,
                          pair_rule='step_a'):
    """Run step A for every document not in skip_ids. on_document(source, pairs, optimized, rows, decision) is
    called after each one, so the caller can persist it before the next document starts. With `sentences`
    (doc_id -> Phase 1 record) the stored sentences are used and the rewriter is never called."""
    pairs, optimized = [], []
    x1_skill, x2_skill = skillset.x1, skillset.x2
    for doc_index, source in enumerate(docs, 1):
        if skip_ids and source.doc_id in skip_ids:
            continue
        started = time.time()
        if progress:
            print(f'  [{doc_index}/{len(docs)}] step A {source.doc_id}...', flush=True)
        qrow = query_rows[source.doc_id]
        query = qrow['query']
        topic = qrow.get('topic_id') or source.metadata.get('topic')
        scored_only = pair_rule == 'score'
        base, planned, rows = plan_document(source, qrow, skillset, topics, nli_threshold, promo, controls=not scored_only)
        candidates, phi_calls, reason = [], 0, None
        stored = (sentences or {}).get(source.doc_id)
        if stored is not None and stored.get('query') not in (None, query):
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
                outputs = _write(rewriter, source, query, planned)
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
            candidates.append(Candidate(x2_skill.id, 'X2', 'x2', query.strip()))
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
        with_docs = [c for c in candidates if c.doc is not None]
        if reason is None:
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
                insert_position='start', score_type=score_type, source_date=str(source.metadata.get('date') or '')))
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
        rows += [_row(source, query, qrow, c, x0_rank, chosen, rejected) for c in candidates]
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
