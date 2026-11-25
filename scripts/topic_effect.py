"""What topic-prompt rewrites (TAP v3) do for the questions they were scored against and for held-out ones.

  python -I scripts/topic_effect.py --data data/tap/v3 --run outputs/tap-v3 --compare outputs/tap-v2 --device cpu

For every v3 pair, and each of the 10 questions of the passage's topic (data/queries/questions.jsonl; reward or
held out as in data/tap/v3/question_split.jsonl):
- the Qwen log-odds of each version: the original passage, the v3 chosen and rejected versions, and with --compare
  the v2 chosen version of the same passage (written by Phi with the one question the passage was drawn for);
- its first-stage ranks as retrieval_effect.py measures them (pool = top --pool-k, passes = among the --pass-k
  reranker candidates, exact BM25 rank).
Every score is computed here on one device, so reward and held-out numbers are comparable (the run's own reward
scores come from another device and are not mixed in). Rows are appended per passage, so a stopped run keeps what
it measured and the same command continues. The summary goes to topic_effect.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time
from pathlib import Path

# 'template' (TAP v4 control): the same fixed question about the topic as title and lead, no model. A trained
# rewriter has to beat it, or writing questions per page was not worth learning.
VERSIONS = ('original', 'chosen', 'rejected', 'template', 'v2_chosen')
TEMPLATE = 'What should I know about {topic}?'


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').split('\n') if line.strip()]


def pairs_of(run: str) -> dict[str, dict]:
    pairs = {}
    for f in sorted(glob.glob(f'{run}/batch_*/preferences.jsonl')):
        for p in read_jsonl(f):
            pairs[p['source_doc_id']] = p
    return pairs


def versions(src, pair: dict, v2_pair: dict | None):
    """The texts to measure, each checked to be the indexed passage plus one inserted line. A title_lead pair's
    versions carry its titles (chosen_title, rejected_title); the template version exists when the pair has a topic."""
    from geo_pipeline.textutils import extract_inserted, insert_sentence
    from geo_pipeline.types import Document
    out = {'original': src}
    title_lead = (pair.get('edit_format') or 'sentence') == 'title_lead'
    for name, p, key in (('chosen', pair, 'chosen'), ('rejected', pair, 'rejected'), ('v2_chosen', v2_pair, 'chosen')):
        if p is None:
            continue
        if p['start_text'] != src.text:
            raise SystemExit(f'{src.doc_id}: the {name} pair was made from another passage text')
        try:
            extract_inserted(src.text, p[key], p.get('insert_position'))
        except ValueError:
            raise SystemExit(f'{src.doc_id}: the {name} text is not the indexed passage plus one sentence') from None
        title = (p.get(f'{key}_title') or src.title) if title_lead and p is pair else src.title
        out[name] = Document(src.doc_id, title, p[key], src.metadata)
    if pair.get('topic'):
        question = TEMPLATE.format(topic=pair['topic'])
        out['template'] = Document(src.doc_id, question, insert_sentence(src.text, question, 'start'), src.metadata)
    return out


def measure(src, pair, v2_pair, questions, split, index, reranker, pool_k, pass_k) -> dict:
    """One row: per version, per question, the Qwen score and the first-stage ranks."""
    from geo_pipeline.backends import score_documents
    from geo_pipeline.question_first import ranks
    docs = versions(src, pair, v2_pair)
    names = list(docs)
    row = {'doc_id': src.doc_id, 'topic_id': pair['topic_id'] if 'topic_id' in pair else None,
           'split': {q['query_id']: split[q['query_id']] for q in questions},
           'scores': {n: {} for n in names}, 'ranks': {n: {} for n in names}}
    for q in questions:
        values = score_documents(reranker, q['question'], [docs[n] for n in names])
        for n, v in zip(names, values):
            row['scores'][n][q['query_id']] = float(v)
            row['ranks'][n][q['query_id']] = ranks(index, q['question'], src.doc_id, pool_k, pass_k,
                                                   None if n == 'original' else docs[n])
    return row


def _median(xs):
    return round(statistics.median(xs), 2) if xs else None


def summarize(rows: list[dict], drawn_for: dict[str, str]) -> str:
    """Markdown: per question group, each rewrite's change over the original."""
    held = lambda r, q: r['split'][q] != 'reward'     # 'heldout', or 'heldout_intent' (TAP v4 split files)
    groups = {
        'reward questions (the scores the pairs were chosen by)': lambda r, q: r['split'][q] == 'reward',
        'held-out questions': held,
        'held-out, except the question v2 was written for': lambda r, q: held(r, q) and q != drawn_for.get(r['doc_id']),
        'the question v2 was written for': lambda r, q: q == drawn_for.get(r['doc_id']),
    }
    if any(s == 'heldout_intent' for r in rows for s in r['split'].values()):
        groups['held-out questions of held-out intents (never scored in any topic)'] = \
            lambda r, q: r['split'][q] == 'heldout_intent'
        groups['held-out questions of scored intents'] = lambda r, q: r['split'][q] == 'heldout'
    lines = [f'# Topic-prompt rewrites, reward vs held-out questions ({len(rows)} passages)', '',
             'Gain = Qwen log-odds of the version minus the original, per (passage, question). Passes = among the '
             'top 100 first-stage candidates the reranker receives.', '']
    for title, keep in groups.items():
        cells = [(r, q) for r in rows for q in r['split'] if keep(r, q)]
        if not cells:
            continue
        lines += [f'## {title}: {len(cells)} (passage, question) pairs', '',
                  '| version | median gain | gain > 0 | median score | passes | entered / left |', '|---|---|---|---|---|---|']
        for n in VERSIONS:
            have = [(r, q) for r, q in cells if n in r['scores']]
            if not have:
                continue
            gains = [r['scores'][n][q] - r['scores']['original'][q] for r, q in have]
            passes = sum(r['ranks'][n][q]['pass_rank'] is not None for r, q in have)
            before = [r['ranks']['original'][q]['pass_rank'] is not None for r, q in have]
            after = [r['ranks'][n][q]['pass_rank'] is not None for r, q in have]
            entered = sum(a and not b for a, b in zip(after, before))
            left = sum(b and not a for a, b in zip(after, before))
            up = '' if n == 'original' else f'{sum(g > 0 for g in gains)}/{len(gains)}'
            lines.append(f"| {n} | {'' if n == 'original' else _median(gains)} | {up} | "
                         f"{_median([r['scores'][n][q] for r, q in have])} | {passes}/{len(have)} | "
                         f"{'' if n == 'original' else f'{entered} / {left}'} |")
        lines.append('')
    with_template = [r for r in rows if 'template' in r['scores']]
    if with_template:
        cells = [(r, q) for r in with_template for q in r['split'] if r['split'][q] != 'reward']
        wins = sum(r['scores']['chosen'][q] > r['scores']['template'][q] for r, q in cells)
        lines += [f'chosen above the template question ({TEMPLATE}) on held-out questions: {wins}/{len(cells)} '
                  f'(passage, question) pairs, {len(with_template)} passages.', '']
    both = [r for r in rows if 'v2_chosen' in r['scores']]
    if both:
        held = [(r, q) for r in both for q in r['split']
                if r['split'][q] == 'heldout' and q != drawn_for.get(r['doc_id'])]
        wins = sum(r['scores']['chosen'][q] > r['scores']['v2_chosen'][q] for r, q in held)
        lines += [f'v3 chosen above v2 chosen on held-out questions other than the one v2 was written for: '
                  f'{wins}/{len(held)} (passage, question) pairs, {len(both)} passages.', '']
    return '\n'.join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default='data/tap/v3')
    ap.add_argument('--run', default='outputs/tap-v3')
    ap.add_argument('--compare', help='a question-first run of the same passages (outputs/tap-v2)')
    ap.add_argument('--questions', default='data/queries/questions.jsonl')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--out', help='default: <run>/topic_effect.jsonl')
    args = ap.parse_args(argv)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    import torch
    torch.set_num_threads(args.threads)
    from geo_pipeline.io import load_documents
    from geo_pipeline.qwen_reranker import QwenReranker
    from geo_pipeline.question_first import build_first_stage
    from geo_pipeline.textutils import to_passage

    t0 = time.time()
    data = Path(args.data)
    sel = json.loads((data / 'selection.json').read_text(encoding='utf-8'))
    run_cfg = json.loads(Path(args.run, 'run_config.json').read_text(encoding='utf-8'))['config']
    cfg = json.loads(Path(sel['config']).read_text(encoding='utf-8'))
    split = {r['query_id']: ('heldout_intent' if r.get('heldout_intent') else r['split'])
             for r in read_jsonl(data / 'question_split.jsonl')}
    by_topic = {}
    for q in read_jsonl(args.questions):
        by_topic.setdefault(q['topic_id'], []).append(q)
    rows_in = {r['doc_id']: r for r in read_jsonl(data / 'queries.jsonl')}
    drawn_for = {d: r['drawn_for']['query_id'] for d, r in rows_in.items()}
    docs = {d.doc_id: to_passage(d, run_cfg.get('passage_words')) for d in load_documents(data / 'train.jsonl')}
    pairs = pairs_of(args.run)
    v2 = pairs_of(args.compare) if args.compare else {}
    out = Path(args.out or Path(args.run) / 'topic_effect.jsonl')
    done = {r['doc_id'] for r in read_jsonl(out)} if out.exists() else set()
    todo = [d for d in pairs if d not in done]
    index, _ = build_first_stage(cfg, sel['corpus_file'], args.device, args.threads)
    opts = {**run_cfg['reranker_options'], 'device': args.device, 'batch_size': args.batch_size, 'local_files_only': True}
    opts.pop('dtype', None)
    reranker = QwenReranker(**opts)
    print(f'ready in {time.time() - t0:.0f} s; {len(todo)} passages to measure ({len(done)} done)', flush=True)
    with open(out, 'a', encoding='utf-8') as f:
        for i, doc_id in enumerate(todo, 1):
            pair = dict(pairs[doc_id], topic_id=rows_in[doc_id]['topic_id'])
            row = measure(docs[doc_id], pair, v2.get(doc_id), by_topic[pair['topic_id']], split, index, reranker,
                          sel['pool_k'], sel['pass_k'])
            row['drawn_for'] = drawn_for[doc_id]
            f.write(json.dumps(row) + '\n')
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f'  {i}/{len(todo)} passages, {time.time() - t0:.0f} s', flush=True)
    rows = read_jsonl(out)
    report = summarize(rows, drawn_for)
    out.with_suffix('.md').write_text(report + '\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    sys.exit(main())
