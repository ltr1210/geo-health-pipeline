"""First-stage retrieval before and after the rewrite, for every pair of a question-first TAP run.

  python -I scripts/retrieval_effect.py --data data/tap/v2 --run outputs/tap-v2

For each preference pair: the passage's rank for its question in the original, with the chosen first sentence and
with the rejected one, from the same first stage that selected it (selection.json: config, corpus, pool_k, pass_k).
- pass_rank: rank among the pass_k candidates the reranker receives (None: does not pass retrieval);
- pool_rank: rank within the top pool_k (None: below it); bm25_rank: exact BM25 rank in the whole corpus.
Writes <run>/retrieval_effect.jsonl (one row per pair; a rerun measures only new pairs) and
<run>/retrieval_effect.md, and prints the summary. Retrieval is measured, not used to choose pairs.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from geo_pipeline.io import append_jsonl, load_documents, read_jsonl
from geo_pipeline.question_first import build_first_stage, ranks
from geo_pipeline.textutils import extract_inserted, to_passage
from geo_pipeline.types import Document

VARIANTS = ('original', 'chosen', 'rejected')


def pairs_of(run: Path) -> list[dict]:
    files = sorted(run.glob('batch_*/preferences.jsonl')) or [run / 'preferences.jsonl']
    return [p for f in files if f.exists() for p in read_jsonl(f)]


def summary(rows: list[dict], pass_k: int, pool_k: int) -> str:
    n = len(rows)
    if not n:
        return 'No measured pairs yet.\n'
    passes = lambda v: sum(1 for r in rows if r[v]['pass_rank'] is not None)
    lines = [f'# Retrieval before and after the rewrite ({n} pairs)', '',
             f'Passes retrieval = among the {pass_k} candidates the reranker receives.', '',
             '| | passes retrieval | median pool rank (top ' + str(pool_k) + ') | median BM25 rank |', '|---|---|---|---|']
    for v in VARIANTS:
        pool = [r[v]['pool_rank'] for r in rows if r[v]['pool_rank'] is not None]
        lines.append(f"| {v} | {passes(v)}/{n} | {statistics.median(pool) if pool else '-'} "
                     f"({len(pool)} in the top {pool_k}) | {statistics.median(r[v]['bm25_rank'] for r in rows):.0f} |")
    lines += ['', '| rewrite | entered | left | pool rank better / same / worse | BM25 rank better / same / worse |',
              '|---|---|---|---|---|']
    for v in ('chosen', 'rejected'):
        entered = sum(1 for r in rows if r['original']['pass_rank'] is None and r[v]['pass_rank'] is not None)
        left = sum(1 for r in rows if r['original']['pass_rank'] is not None and r[v]['pass_rank'] is None)
        key = lambda r, x: r[x]['pool_rank'] if r[x]['pool_rank'] is not None else pool_k + 1
        better = sum(1 for r in rows if key(r, v) < key(r, 'original'))
        worse = sum(1 for r in rows if key(r, v) > key(r, 'original'))
        b_better = sum(1 for r in rows if r[v]['bm25_rank'] < r['original']['bm25_rank'])
        b_worse = sum(1 for r in rows if r[v]['bm25_rank'] > r['original']['bm25_rank'])
        lines.append(f'| {v} | {entered} | {left} | {better} / {n - better - worse} / {worse} | '
                     f'{b_better} / {n - b_better - b_worse} / {b_worse} |')
    lines += ['', 'Pool rank below the top ' + str(pool_k) + f' counts as {pool_k + 1}. "entered" = did not pass '
              'before, passes after; "left" = passed before, does not after.', '']
    for label, group in (('passing before', [r for r in rows if r['original']['pass_rank'] is not None]),
                         ('not passing before', [r for r in rows if r['original']['pass_rank'] is None])):
        if group:
            lines.append(f"- {label}: {len(group)} pairs; with the chosen sentence "
                         f"{sum(1 for r in group if r['chosen']['pass_rank'] is not None)} pass, with the rejected "
                         f"{sum(1 for r in group if r['rejected']['pass_rank'] is not None)}")
    return '\n'.join(lines) + '\n'


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--data', required=True, help='inputs from select_by_retrieval.py (selection.json, train.jsonl)')
    ap.add_argument('--run', required=True, help='Track 1 output directory (batch_NN/preferences.jsonl)')
    ap.add_argument('--device', help='MiniLM device (default: the config, auto)')
    ap.add_argument('--threads', type=int, help='torch CPU threads')
    ap.add_argument('--cache', help='embedding cache (default: as select_by_retrieval.py)')
    args = ap.parse_args(argv)
    t0 = time.time()
    data, run = Path(args.data), Path(args.run)
    sel = json.loads((data / 'selection.json').read_text(encoding='utf-8'))
    if not sel.get('question_first'):
        ap.error(f'{data} was not selected question-first (select_by_retrieval.py)')
    cfg = json.loads(Path(sel['config']).read_text(encoding='utf-8'))
    if (cfg.get('retriever'), cfg.get('retriever_options'), cfg.get('passage_words')) != \
            (sel['retriever'], sel['retriever_options'], sel['passage_words']):
        ap.error(f"{sel['config']} has changed since the selection; restore its first-stage settings")
    pool_k, pass_k = sel['pool_k'], sel['pass_k']
    out = run / 'retrieval_effect.jsonl'
    done = {r['doc_id'] for r in read_jsonl(out)} if out.exists() else set()
    todo = [p for p in pairs_of(run) if p['source_doc_id'] not in done]
    if todo:
        index, _ = build_first_stage(cfg, sel['corpus_file'], args.device, args.threads, args.cache)
        print(f'index: {len(index.docs)} passages, {time.time() - t0:.0f} s; measuring {len(todo)} pairs', flush=True)
        docs = {d.doc_id: to_passage(d, cfg.get('passage_words')) for d in load_documents(data / 'train.jsonl')}
        queries = {r['doc_id']: r for r in read_jsonl(data / 'queries.jsonl')}
        for i, p in enumerate(todo, 1):
            src, q = docs[p['source_doc_id']], p['query']
            if queries[src.doc_id]['query'] != q:
                raise SystemExit(f'{src.doc_id}: the pair has a different question from queries.jsonl')
            row = {'doc_id': src.doc_id, 'query_id': queries[src.doc_id].get('query_id'),
                   'chosen_strategy': p.get('chosen_strategy'), 'rejected_strategy': p.get('rejected_strategy'),
                   'chosen_score': p.get('chosen_score'), 'rejected_score': p.get('rejected_score'),
                   'original': ranks(index, q, src.doc_id, pool_k, pass_k)}
            for v in ('chosen', 'rejected'):
                # p[v] is the whole rewritten passage, measured as it is: the indexed passage plus one sentence.
                try:
                    extract_inserted(src.text, p[v], p.get('insert_position'))
                except ValueError:
                    raise SystemExit(f'{src.doc_id}: the {v} text is not the indexed passage plus one sentence') from None
                doc = Document(src.doc_id, src.title, p[v], src.metadata)
                row[v] = ranks(index, q, src.doc_id, pool_k, pass_k, doc)
            append_jsonl(out, [row], durable=True)
            if i % 100 == 0:
                print(f'  {i}/{len(todo)} pairs, {time.time() - t0:.0f} s', flush=True)
    text = summary(read_jsonl(out) if out.exists() else [], pass_k, pool_k)
    (run / 'retrieval_effect.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
