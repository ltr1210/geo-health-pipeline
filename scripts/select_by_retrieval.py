"""Question-first Track 1 inputs: for every question, the pipeline's first-stage retrieval over the whole corpus,
then training passages drawn from its top results.

  python -I scripts/select_by_retrieval.py --out data/tap/v2      # defaults: hybrid as in configs/mac_mps.json

- Retrieval is the first stage as Track 2 runs it (--config: retriever, retriever_options, candidate_k,
  passage_words): hybrid BM25 + MiniLM with reciprocal-rank fusion, over work/corpus_all.jsonl.
- The pool of a question is the train-split passages in its top --pool-k results (default 200), minus the
  passages of --exclude sets (default data/tap/val). Passages ranked lower are left out: they may not match the
  question at all.
- A passage passes retrieval when it is among the --pass-k (default candidate_k = 100) candidates the reranker
  receives. Pool passages ranked pass_k+1 to pool_k do not pass yet; rewriting may bring them in.
- --per-question passages (default 1) are drawn uniformly from each pool, questions in a seeded random order,
  each passage used once. No reranker is involved in the choice.
- Writes train.jsonl and queries.jsonl for geo-pipeline track1, candidates.jsonl (every pool, to draw more later)
  and selection.json. Corpus embeddings are cached (--cache), so later runs and retrieval_effect.py reuse them.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import time
from pathlib import Path

from geo_pipeline.io import load_documents
from geo_pipeline.question_first import build_first_stage, draw, pool_for


def excluded_ids(paths: list[str]) -> set[str]:
    ids = set()
    for p in paths:
        path = Path(p)
        path = path / 'train.jsonl' if path.is_dir() else path
        ids.update(d.doc_id for d in load_documents(path))
    return ids


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', default='configs/mac_mps.json', help='first-stage settings, as in Track 2')
    ap.add_argument('--corpus', default='work/corpus_all.jsonl', help='every passage, train and test splits')
    ap.add_argument('--questions', default='data/queries/questions.jsonl')
    ap.add_argument('--out', required=True)
    ap.add_argument('--pool-k', type=int, default=200)
    ap.add_argument('--pass-k', type=int, help='default: candidate_k of --config')
    ap.add_argument('--per-question', type=int, default=1)
    ap.add_argument('--exclude', action='append', help='train.jsonl (or its directory) to keep out; repeatable '
                                                       '(default: data/tap/val)')
    ap.add_argument('--seed', default='tap-v2')
    ap.add_argument('--device', help='MiniLM device (default: the config, auto)')
    ap.add_argument('--threads', type=int, help='torch CPU threads')
    ap.add_argument('--cache', help='embedding cache (.npz); default work/embeddings/<model>-<revision>-<length>.npz')
    args = ap.parse_args(argv)
    t0 = time.time()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    pass_k = args.pass_k or cfg['candidate_k']
    if not 0 < pass_k <= args.pool_k:
        ap.error('need 0 < pass-k <= pool-k')
    out = Path(args.out)
    if (out / 'train.jsonl').exists():
        ap.error(f'{out} already has inputs; choose a new --out')
    exclude = excluded_ids(args.exclude if args.exclude is not None else ['data/tap/val'])
    index, encoder = build_first_stage(cfg, args.corpus, args.device, args.threads, args.cache)
    print(f'index: {len(index.docs)} passages, {time.time() - t0:.0f} s', flush=True)

    questions = [json.loads(l) for l in Path(args.questions).read_text(encoding='utf-8').splitlines() if l.strip()]
    eligible = lambda d: d.metadata.get('split') == 'train' and d.doc_id not in exclude
    pools = {}
    for i, q in enumerate(questions, 1):
        pools[q['query_id']] = pool_for(index, q['question'], args.pool_k, pass_k, eligible)
        if i % 100 == 0:
            print(f'  pools for {i}/{len(questions)} questions, {time.time() - t0:.0f} s', flush=True)
    picks, short = draw(pools, args.seed, args.per_question)
    by_id = {q['query_id']: q for q in questions}
    picks.sort(key=lambda p: (p[0], p[1]['pool_rank']))

    out.mkdir(parents=True, exist_ok=True)
    wanted = {row['doc_id'] for _, row in picks}
    raw = {}
    with open(args.corpus, encoding='utf-8') as f:   # the original records, cut to passages by the pipeline as usual
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row['doc_id'] in wanted:
                    raw[row['doc_id']] = row
    with open(out / 'train.jsonl', 'w', encoding='utf-8') as docs_f, \
         open(out / 'queries.jsonl', 'w', encoding='utf-8') as q_f:
        for qid, row in picks:
            q = by_id[qid]
            docs_f.write(json.dumps(raw[row['doc_id']], ensure_ascii=False) + '\n')
            q_f.write(json.dumps({'doc_id': row['doc_id'], 'query': q['question'], 'query_id': qid,
                                  'topic_id': q['topic_id'], 'intent': q.get('intent'),
                                  'passes_retrieval': row['pass_rank'] is not None, **{k: row[k] for k in
                                  ('pass_rank', 'pool_rank', 'bm25_rank', 'dense_rank')}}) + '\n')
    with open(out / 'candidates.jsonl', 'w', encoding='utf-8') as f:
        for qid in sorted(pools):
            for row in pools[qid]:
                f.write(json.dumps({'query_id': qid, **row}) + '\n')

    sizes = [len(p) for p in pools.values()]
    passing = sum(1 for _, row in picks if row['pass_rank'] is not None)
    pool_ranks = [row['pool_rank'] for _, row in picks]
    bands = collections.Counter('1-10' if r <= 10 else '11-50' if r <= 50 else f'51-{pass_k}' if r <= pass_k
                                else f'{pass_k + 1}-{args.pool_k}' for r in pool_ranks)
    info = {'corpus': out.name, 'question_first': True,
            'rule': f'every question: first-stage retrieval over the whole corpus ({cfg.get("retriever")}); pool = '
                    f'train-split passages in its top {args.pool_k}; passes retrieval = among the {pass_k} '
                    f'reranker candidates; {args.per_question} passage(s) per question drawn uniformly, '
                    'each passage once; no reranker in the choice',
            'config': args.config, 'retriever': cfg.get('retriever'), 'retriever_options': cfg.get('retriever_options'),
            'embedding': encoder.metadata if encoder else None, 'passage_words': cfg.get('passage_words'),
            'corpus_file': args.corpus, 'corpus_passages': len(index.docs), 'questions': len(questions),
            'pool_k': args.pool_k, 'pass_k': pass_k, 'per_question': args.per_question, 'seed': args.seed,
            'excluded': len(exclude), 'documents': len(picks), 'questions_short': short,
            'pool_size_median': statistics.median(sizes) if sizes else 0, 'pool_size_min': min(sizes, default=0),
            'pool_pairs': sum(sizes), 'pool_passages': len({r['doc_id'] for p in pools.values() for r in p}),
            'passing_before': passing, 'pool_rank_bands': dict(sorted(bands.items())),
            'topics': len({by_id[qid]['topic_id'] for qid, _ in picks}), 'seconds': round(time.time() - t0)}
    (out / 'selection.json').write_text(json.dumps(info, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({k: info[k] for k in ('documents', 'passing_before', 'pool_rank_bands', 'pool_size_median',
                                           'pool_size_min', 'pool_pairs', 'pool_passages', 'questions_short',
                                           'topics', 'seconds')}, indent=1))


if __name__ == '__main__':
    main()
