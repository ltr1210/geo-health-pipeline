"""Base vs DPO-trained Phi on passages the adapter never trained on, with the prompt DPO trains on.

  HF_HUB_OFFLINE=1 python -I scripts/trained_effect.py generate --config configs/tap_title_lead.json \
      --data data/tap/v4 --passages outputs/dpo-v4-pilot/eval_passages.json \
      --adapter outputs/dpo-v4-pilot/adapter --out outputs/dpo-v4-pilot/eval
  HF_HUB_OFFLINE=1 python -I scripts/trained_effect.py score --config configs/tap_title_lead.json \
      --data data/tap/v4 --out outputs/dpo-v4-pilot/eval \
      --compare outputs/dpo-v3-pilot/eval/topic_effect.jsonl --compare-label v3

`generate` (Phi, one process): for every passage listed in --passages (a JSON with "doc_ids"), the base model (the
adapter disabled) and, with --adapter, the trained model each make the edit Track 2 makes (`Phi35Rewriter.rewrite`):
with edit_format title_lead the title question and the lead line, with sentence the one sentence. Rows go to
<out>/generations.jsonl as they finish, so the same command resumes; --retry-invalid first moves the rows with an
invalid edit to generations_invalid.jsonl (with the raw output, for diagnosis) so they are generated again (a long
MPS process has returned empty outputs before); `score --refresh` then measures those passages again.
`score` (Qwen on the CPU and the first stage of the data's selection.json): each version of each passage, the
original, base, trained and template (the fixed question "What should I know about {topic}?" as title and lead, no
model), against the ten questions of the passage's topic with the split of question_split.jsonl (reward, heldout,
heldout_intent). When an edit changed the title, base_keep_title / trained_keep_title (the same inserted line under
the original title) separate what the new title does from what the lead does (--no-decompose skips them). Rows go
to <out>/trained_effect.jsonl (resumable), the report to <out>/trained_effect.md.
--compare adds an earlier topic_effect.py measurement of the same passages (chosen -> <label>_trained, rejected ->
<label>_base) to the report, so two adapters can be read side by side on the same cells.
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

TEMPLATE = 'What should I know about {topic}?'
REPORT_VERSIONS = ('base', 'base_keep_title', 'trained', 'trained_keep_title', 'template')
RESAMPLES = 1000


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').split('\n') if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


# --- generate ---------------------------------------------------------------------------------------------------

def edit(rewriter, doc, topic: str, position: str) -> dict:
    """The Track 2 edit as a record: the new title and the inserted line, or why the output was invalid. A Phi
    rewriter's title_lead edit is made the way `Phi35Rewriter.rewrite` makes it, but through `_generate`, so an
    invalid output is kept (`raw`) for diagnosis."""
    from geo_pipeline.textutils import extract_inserted
    raw = None
    try:
        if getattr(rewriter, 'edit_format', 'sentence') == 'title_lead' and hasattr(rewriter, '_generate'):
            from geo_pipeline.phi_rewriter import parse_title_lead, title_lead_messages
            raw = rewriter._generate(title_lead_messages(doc, topic))
            title, lead = parse_title_lead(raw)
            return {'valid': True, 'title': title, 'inserted': lead}
        out = rewriter.rewrite(doc, topic)
    except Exception as exc:   # InvalidRewrite (malformed or empty output), RewriteInputTooLong, a device fault
        rec = {'valid': False, 'error': f'{type(exc).__name__}: {str(exc)[:200]}'}
        if raw is not None:
            rec['raw'] = raw[:600]
        return rec
    inserted, _ = extract_inserted(doc.text, out.text, position)
    return {'valid': True, 'title': out.title, 'inserted': inserted}


def attempt(rewriter, doc, topic: str, position: str, tries: int = 2) -> dict:
    """edit(), made again once when invalid: a transient MPS fault returns an empty output, a format slip repeats."""
    rec = {}
    for n in range(1, tries + 1):
        rec = edit(rewriter, doc, topic, position)
        rec['attempts'] = n
        if rec['valid']:
            break
    return rec


def generate_rows(ids, docs, topics, rewriter, gen_path, position='start', has_adapter=True, log=print) -> list[dict]:
    """Base and (with an adapter) trained edits for the passages not yet in gen_path; one row per passage, appended
    as it finishes. Three passages in a row failing outside the output format (a dead device, not Phi's wording)
    stop the run."""
    done = {r['doc_id'] for r in read_jsonl(gen_path)}
    todo = [i for i in ids if i not in done]
    log(f'{len(todo)} passages to generate ({len(done)} done)')
    failures, t0 = 0, time.time()
    with open(gen_path, 'a', encoding='utf-8') as f:
        for i, doc_id in enumerate(todo, 1):
            doc, (topic_id, topic) = docs[doc_id], topics[doc_id]
            t = time.time()
            with rewriter.adapter_disabled():
                base = attempt(rewriter, doc, topic, position)
            trained = attempt(rewriter, doc, topic, position) if has_adapter else None
            row = {'doc_id': doc_id, 'topic_id': topic_id, 'topic': topic, 'base': base, 'trained': trained,
                   'seconds': round(time.time() - t, 1)}
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            broken = [r['error'] for r in (base, trained)
                      if r and not r['valid'] and not r['error'].startswith('InvalidRewrite')]
            failures = failures + 1 if broken else 0
            if failures >= 3:
                raise RuntimeError(f'three passages in a row failed outside the output format, last: {broken[-1]}')
            if i % 10 == 0 or i == len(todo):
                log(f'  {i}/{len(todo)} passages, {(time.time() - t0) / i:.1f} s each')
    return read_jsonl(gen_path)


def _ok(rec) -> bool:
    return bool(rec and rec.get('valid'))


def generation_summary(rows: list[dict], has_adapter: bool) -> dict:
    out = {'passages': len(rows), 'base valid': sum(_ok(r['base']) for r in rows)}
    if has_adapter:
        both = [r for r in rows if _ok(r['base']) and _ok(r['trained'])]
        out.update({'trained valid': sum(_ok(r['trained']) for r in rows), 'both valid': len(both),
                    'identical edits': sum(r['base']['title'] == r['trained']['title']
                                           and r['base']['inserted'] == r['trained']['inserted'] for r in both)})
    return out


def build_rewriter(cfg: dict, adapter: str | None):
    if cfg['backends']['rewriter'] != 'phi':
        raise SystemExit('This evaluation needs a config with the phi rewriter')
    from geo_pipeline.phi_rewriter import Phi35Rewriter
    opts = {k: v for k, v in (cfg.get('rewriter_options') or {}).items()
            if k not in ('insert_position', 'prompt_input', 'edit_format', 'adapter_path')}
    return Phi35Rewriter(**opts, insert_position=cfg.get('insert_position', 'start'),
                         prompt_input=cfg.get('prompt_input', 'topic'), edit_format=cfg.get('edit_format', 'sentence'),
                         adapter_path=adapter)


def _passages(cfg: dict, data: Path, ids: list[str]):
    from geo_pipeline.io import load_documents
    from geo_pipeline.textutils import to_passage
    wanted = set(ids)
    rows = {r['doc_id']: r for r in read_jsonl(data / 'queries.jsonl')}
    docs = {d.doc_id: to_passage(d, cfg.get('passage_words'))
            for d in load_documents(data / 'train.jsonl') if d.doc_id in wanted}
    missing = [i for i in ids if i not in docs or i not in rows]
    if missing:
        raise SystemExit(f'{len(missing)} passages are not in {data} (train.jsonl and queries.jsonl): {missing[:3]}')
    return docs, {i: (rows[i]['topic_id'], rows[i]['topic']) for i in ids}


def run_generate(args, make_rewriter=build_rewriter) -> dict:
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    data, out = Path(args.data), Path(args.out)
    ids = json.loads(Path(args.passages).read_text(encoding='utf-8'))['doc_ids']
    docs, topics = _passages(cfg, data, ids)
    out.mkdir(parents=True, exist_ok=True)
    gen_path = out / 'generations.jsonl'
    has_adapter = bool(args.adapter)
    if args.retry_invalid:
        rows = read_jsonl(gen_path)
        fine = lambda r: _ok(r['base']) and (not has_adapter or _ok(r['trained']))
        dropped = [r for r in rows if not fine(r)]
        if dropped:
            with open(out / 'generations_invalid.jsonl', 'a', encoding='utf-8') as f:   # kept for diagnosis
                f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in dropped)
            write_jsonl(gen_path, [r for r in rows if fine(r)])
            print(f'{len(dropped)} passages with an invalid edit are generated again (their rows are kept in '
                  'generations_invalid.jsonl)', flush=True)
    done = {r['doc_id'] for r in read_jsonl(gen_path)}
    rewriter = make_rewriter(cfg, args.adapter) if any(i not in done for i in ids) else None
    if rewriter is not None:
        print('rewriter:', {k: rewriter.metadata.get(k) for k in ('device', 'dtype', 'adapter_path', 'edit_format')},
              flush=True)
    rows = generate_rows(ids, docs, topics, rewriter, gen_path, cfg.get('insert_position', 'start'), has_adapter,
                         log=lambda s: print(s, flush=True))
    summary = generation_summary(rows, has_adapter)
    (out / 'generation_summary.json').write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=1), flush=True)
    return summary


# --- score ------------------------------------------------------------------------------------------------------

def versions_of(src, row: dict, position: str = 'start', decompose: bool = True) -> dict:
    """The texts to measure: the original passage, the base and trained edits where valid, and the template. With
    `decompose`, an edit that changed the title also appears as <name>_keep_title: its inserted line under the
    original title."""
    from geo_pipeline.textutils import insert_sentence
    from geo_pipeline.types import Document
    out = {'original': src}
    for name in ('base', 'trained'):
        rec = row.get(name)
        if _ok(rec):
            text = insert_sentence(src.text, rec['inserted'], position)
            out[name] = Document(src.doc_id, rec.get('title') or src.title, text, src.metadata)
            if decompose and rec.get('title') and rec['title'] != src.title:
                out[f'{name}_keep_title'] = Document(src.doc_id, src.title, text, src.metadata)
    question = TEMPLATE.format(topic=row['topic'])
    out['template'] = Document(src.doc_id, question, insert_sentence(src.text, question, 'start'), src.metadata)
    return out


def measure(src, row: dict, questions: list[dict], split: dict, scorer, rank_fn, position: str = 'start',
            decompose: bool = True) -> dict:
    """One row: per version, per question, the reranker score and the first-stage ranks."""
    docs = versions_of(src, row, position, decompose)
    names = list(docs)
    out = {'doc_id': src.doc_id, 'topic_id': row['topic_id'],
           'split': {q['query_id']: split[q['query_id']] for q in questions},
           'scores': {n: {} for n in names}, 'ranks': {n: {} for n in names}}
    for q in questions:
        values = scorer(q['question'], [docs[n] for n in names])
        for n, v in zip(names, values):
            out['scores'][n][q['query_id']] = float(v)
            out['ranks'][n][q['query_id']] = rank_fn(q['question'], src.doc_id, None if n == 'original' else docs[n])
    return out


def build_measurers(cfg: dict, sel: dict, args):
    """The real scorer (Qwen on args.device) and rank function (the first stage of selection.json)."""
    import torch
    torch.set_num_threads(args.threads)
    from geo_pipeline.backends import score_documents
    from geo_pipeline.qwen_reranker import QwenReranker
    from geo_pipeline.question_first import build_first_stage, ranks
    first = json.loads(Path(sel['config']).read_text(encoding='utf-8'))
    index, _ = build_first_stage(first, sel['corpus_file'], args.device, args.threads)
    opts = {**cfg['reranker_options'], 'device': args.device, 'batch_size': args.batch_size, 'local_files_only': True}
    opts.pop('dtype', None)
    reranker = QwenReranker(**opts)
    return (lambda query, docs: score_documents(reranker, query, docs),
            lambda query, doc_id, replacement: ranks(index, query, doc_id, sel['pool_k'], sel['pass_k'], replacement))


def merge_compare(rows: list[dict], compare_rows: list[dict], label: str):
    """Adds a topic_effect.py measurement of the same passages as <label>_trained (its chosen) and <label>_base (its
    rejected). Returns (mean |difference| of the original scores on shared cells, cells): how comparable the two
    measurements are."""
    by = {r['doc_id']: r for r in compare_rows}
    diffs = []
    for r in rows:
        c = by.get(r['doc_id'])
        if c is None:
            continue
        for src, dst in (('chosen', f'{label}_trained'), ('rejected', f'{label}_base')):
            if src in c['scores']:
                r['scores'][dst] = {q: c['scores'][src][q] for q in r['split'] if q in c['scores'][src]}
                r['ranks'][dst] = {q: c['ranks'][src][q] for q in r['split'] if q in c['ranks'][src]}
        diffs += [abs(r['scores']['original'][q] - c['scores']['original'][q])
                  for q in r['split'] if q in c['scores']['original']]
    return (sum(diffs) / len(diffs), len(diffs)) if diffs else None


def _mean(xs):
    return sum(xs) / len(xs)


def bootstrap_ci(cells_by_passage: list[list[float]], resamples: int = RESAMPLES, seed: int = 0):
    """95% interval of the mean over cells, resampling passages with replacement."""
    groups = [c for c in cells_by_passage if c]
    if not groups:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        picked = [groups[rng.randrange(len(groups))] for _ in groups]
        means.append(_mean([v for c in picked for v in c]))
    means.sort()
    return means[int(0.025 * resamples)], means[max(0, math.ceil(0.975 * resamples) - 1)]


def fmt_gain(cells_by_passage: list[list[float]]) -> str:
    vals = [v for c in cells_by_passage for v in c]
    if not vals:
        return ''
    lo, hi = bootstrap_ci(cells_by_passage)
    return f'{_mean(vals):+.2f} ({lo:+.2f} to {hi:+.2f})'


def _cells(rows, keep, name):
    """[(row, query_id)] of the cells of `name` in the group."""
    return [(r, q) for r in rows if name in r['scores'] for q in r['split'] if keep(r, q) and q in r['scores'][name]]


def version_table(rows: list[dict], keep, names: list[str], pass_k: int) -> list[str]:
    lines = [f'| version | passages | mean gain (95% CI) | median gain | gain > 0 | passes top {pass_k} | entered / left |',
             '|---|---|---|---|---|---|---|']
    cells = _cells(rows, keep, 'original')
    passes = sum(r['ranks']['original'][q]['pass_rank'] is not None for r, q in cells)
    lines.append(f'| original | {len(rows)} | | | | {passes}/{len(cells)} | |')
    for n in names:
        cells = _cells(rows, keep, n)
        if not cells:
            continue
        per = {}
        for r, q in cells:
            per.setdefault(r['doc_id'], []).append(r['scores'][n][q] - r['scores']['original'][q])
        gains = [g for c in per.values() for g in c]
        passes = sum(r['ranks'][n][q]['pass_rank'] is not None for r, q in cells)
        before = [r['ranks']['original'][q]['pass_rank'] is not None for r, q in cells]
        after = [r['ranks'][n][q]['pass_rank'] is not None for r, q in cells]
        entered = sum(a and not b for a, b in zip(after, before))
        left = sum(b and not a for a, b in zip(after, before))
        lines.append(f'| {n} | {len(per)} | {fmt_gain(list(per.values()))} | {statistics.median(gains):+.2f} | '
                     f'{sum(g > 0 for g in gains)}/{len(gains)} | {passes}/{len(cells)} | {entered} / {left} |')
    return lines


def paired(rows: list[dict], keep, a: str, b: str) -> str | None:
    """a minus b over the cells where both exist: the mean with its interval, and how often a is ahead."""
    per = []
    for r in rows:
        if a in r['scores'] and b in r['scores']:
            d = [r['scores'][a][q] - r['scores'][b][q] for q in r['split']
                 if keep(r, q) and q in r['scores'][a] and q in r['scores'][b]]
            if d:
                per.append(d)
    if not per:
        return None
    cells = [v for c in per for v in c]
    return (f'{a} minus {b}: {fmt_gain(per)}; {a} ahead in {sum(_mean(c) > 0 for c in per)} of {len(per)} passages '
            f'and {sum(v > 0 for v in cells)} of {len(cells)} cells')


def _names_topic(rec: dict, names: list[str]) -> bool:
    text = f"{rec.get('title', '')} {rec.get('inserted', '')}".lower()
    return any(n.lower() in text for n in names if n)


def edits_section(gens: list[dict], aliases: dict, has_trained: bool) -> list[str]:
    lines = ['## Edits', '']
    summary = generation_summary(gens, has_trained)
    lines.append('- ' + '; '.join(f'{k}: {v}' for k, v in summary.items()) + f' (of {len(gens)} passages).')
    for name in ('base', 'trained') if has_trained else ('base',):
        valid = [r for r in gens if _ok(r[name])]
        if not valid:
            continue
        named = sum(_names_topic(r[name], aliases.get(r['topic_id'], [r['topic']])) for r in valid)
        words = lambda key: statistics.median(len(r[name].get(key, '').split()) for r in valid)
        lines.append(f'- {name}: names the topic (title or inserted line) in {named} of {len(valid)}; '
                     f'median words: title {words("title"):.0f}, inserted line {words("inserted"):.0f}.')
    return lines + ['']


def summarize(rows: list[dict], gens: list[dict], aliases: dict, pass_k: int, compare_label: str | None = None,
              agreement=None) -> str:
    has_trained = any('trained' in r['scores'] for r in rows)
    held = lambda r, q: r['split'][q] != 'reward'
    groups = {'all ten questions of the topic': lambda r, q: True,
              'reward questions (the split step A scored pairs by)': lambda r, q: r['split'][q] == 'reward',
              'held-out questions (never scored for the topic)': held}
    if any(s == 'heldout_intent' for r in rows for s in r['split'].values()):
        groups['held-out questions of held-out intents (never scored in any topic)'] = \
            lambda r, q: r['split'][q] == 'heldout_intent'
        groups['held-out questions of scored intents'] = lambda r, q: r['split'][q] == 'heldout'
    names = list(REPORT_VERSIONS)
    if compare_label:
        names += [f'{compare_label}_base', f'{compare_label}_trained']
    names = [n for n in names if any(n in r['scores'] for r in rows)]
    lines = [f'# Base vs trained rewrites on {len(rows)} passages', '',
             'Gain = Qwen log-odds of the version minus the original, per (passage, question) cell; the mean is over '
             f'cells, its 95% interval from {RESAMPLES} bootstrap resamples of passages. Passes = among the top {pass_k} '
             'first-stage candidates the reranker receives. template = the fixed question '
             f'"{TEMPLATE}" as title and lead, no model; *_keep_title = the same inserted line under the original '
             'title, so "<name>_keep_title minus <name>" is what replacing the title cost or gained.', '']
    if compare_label:
        lines.append(f'{compare_label}_base / {compare_label}_trained come from an earlier measurement of the same '
                     'passages (topic_effect.py: its rejected and chosen versions)' +
                     (f'; its original scores differ from these by {agreement[0]:.3f} on average over {agreement[1]} '
                      'cells.' if agreement else '.'))
        lines.append('')
    lines += edits_section(gens, aliases, has_trained)
    comparisons = [('trained', 'base'), ('trained', 'template'), ('base', 'template'),
                   ('base_keep_title', 'base'), ('trained_keep_title', 'trained'), ('trained_keep_title', 'base_keep_title')]
    if compare_label:
        comparisons += [('trained', f'{compare_label}_trained'), ('base', f'{compare_label}_base')]
    for title, keep in groups.items():
        cells = _cells(rows, keep, 'original')
        if not cells:
            continue
        lines += [f'## {title}: {len(cells)} cells', '', *version_table(rows, keep, names, pass_k), '']
        for a, b in comparisons:
            line = paired(rows, keep, a, b)
            if line:
                lines.append('- ' + line)
        lines.append('')
    return '\n'.join(lines)


def run_score(args, make_measurers=build_measurers) -> str:
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    data, out = Path(args.data), Path(args.out)
    sel = json.loads((data / 'selection.json').read_text(encoding='utf-8'))
    split = {r['query_id']: ('heldout_intent' if r.get('heldout_intent') else r['split'])
             for r in read_jsonl(data / 'question_split.jsonl')}
    by_topic = {}
    for q in read_jsonl(args.questions):
        by_topic.setdefault(q['topic_id'], []).append(q)
    aliases = {t['topic_id']: [t['name'], *t.get('aliases', [])]
               for t in json.loads(Path(args.topics).read_text(encoding='utf-8'))}
    gens = read_jsonl(out / 'generations.jsonl')
    if not gens:
        raise SystemExit(f'no generations in {out}; run generate first')
    docs, _ = _passages(cfg, data, [r['doc_id'] for r in gens])
    rows_path = out / 'trained_effect.jsonl'
    if getattr(args, 'refresh', False):   # a later generate pass gave some passages their trained edit
        measured = read_jsonl(rows_path)
        by_id = {r['doc_id']: r for r in gens}
        stale = {r['doc_id'] for r in measured
                 if 'trained' not in r['scores'] and _ok(by_id.get(r['doc_id'], {}).get('trained'))}
        if stale:
            write_jsonl(rows_path, [r for r in measured if r['doc_id'] not in stale])
            print(f'{len(stale)} passages measured without a trained edit are measured again', flush=True)
    done = {r['doc_id'] for r in read_jsonl(rows_path)}
    todo = [r for r in gens if r['doc_id'] not in done]
    t0 = time.time()
    if todo:
        scorer, rank_fn = make_measurers(cfg, sel, args)
        print(f'ready in {time.time() - t0:.0f} s; {len(todo)} passages to measure ({len(done)} done)', flush=True)
        with open(rows_path, 'a', encoding='utf-8') as f:
            for i, row in enumerate(todo, 1):
                measured = measure(docs[row['doc_id']], row, by_topic[row['topic_id']], split, scorer, rank_fn,
                                   cfg.get('insert_position', 'start'), not getattr(args, 'no_decompose', False))
                f.write(json.dumps(measured) + '\n')
                f.flush()
                if i % 10 == 0 or i == len(todo):
                    print(f'  {i}/{len(todo)} passages, {time.time() - t0:.0f} s', flush=True)
    rows = read_jsonl(rows_path)
    agreement = None
    if args.compare:
        agreement = merge_compare(rows, read_jsonl(args.compare), args.compare_label)
    report = summarize(rows, gens, aliases, sel['pass_k'], args.compare_label if args.compare else None, agreement)
    (out / 'trained_effect.md').write_text(report + '\n', encoding='utf-8')
    print(report, flush=True)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='phase', required=True)
    gen = sub.add_parser('generate', help='base and trained edits (Phi)')
    gen.add_argument('--passages', required=True, help='JSON with "doc_ids": the evaluation passages')
    gen.add_argument('--adapter', help='the trained adapter directory; without it only the base model writes')
    gen.add_argument('--retry-invalid', action='store_true', help='generate the passages with an invalid edit again')
    score = sub.add_parser('score', help='reranker scores and first-stage ranks of every version')
    score.add_argument('--questions', default='data/queries/questions.jsonl')
    score.add_argument('--topics', default='data/queries/topics.json')
    score.add_argument('--device', default='cpu')
    score.add_argument('--threads', type=int, default=4)
    score.add_argument('--batch-size', type=int, default=4)
    score.add_argument('--compare', help='a topic_effect.jsonl of the same passages (an earlier adapter)')
    score.add_argument('--compare-label', default='compare')
    score.add_argument('--no-decompose', action='store_true',
                       help='skip the *_keep_title versions (the inserted line under the original title)')
    score.add_argument('--refresh', action='store_true',
                       help='measure again the passages that were measured without a trained edit and have one now')
    for p in (gen, score):
        p.add_argument('--config', default='configs/tap_title_lead.json')
        p.add_argument('--data', default='data/tap/v4')
        p.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    if args.phase == 'generate':
        run_generate(args)
    else:
        run_score(args)


if __name__ == '__main__':
    sys.exit(main())
