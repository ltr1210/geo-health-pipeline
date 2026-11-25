"""Give every Track 1 passage a question it can answer, judged by the reranker step A optimizes.

get_corpus.py tap picks questions by BM25 and spreads the ten intents evenly, which in the step A pilot gave a
work-fatigue article the question "Can the medicines I take for allergies make me feel tired all day?" (the
article never mentions allergies), so Phi could only answer from its own knowledge and NLI rightly rejected it.

Here the reranker scores each passage against its topic's questions. Only questions within --slack (log-odds) of
the passage's best one are eligible; among those, the intent used least so far in the topic wins, then the higher
score. The BM25 assignment is kept as queries_bm25.jsonl.

  python -I scripts/assign_questions.py --config configs/tap_step_a.json --tap data/tap/pilot20
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import statistics
import time
from pathlib import Path

from geo_pipeline.backends import build_backends, score_documents
from geo_pipeline.io import load_documents
from geo_pipeline.textutils import to_passage


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', required=True, help='config whose reranker step A uses (configs/tap_step_a.json)')
    ap.add_argument('--tap', required=True, help='directory with train.jsonl and queries.jsonl from get_corpus.py tap')
    ap.add_argument('--questions', default='data/queries/questions.jsonl')
    ap.add_argument('--slack', type=float, default=2.0, help='eligible: questions within this many log-odds of the best')
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    cfg['backends'] = {**cfg.get('backends', {}), 'rewriter': 'mock', 'generator': 'mock'}
    tap = Path(args.tap)
    docs = [to_passage(d, cfg.get('passage_words')) for d in load_documents(tap / 'train.jsonl')]
    questions = collections.defaultdict(list)
    for line in Path(args.questions).read_text(encoding='utf-8').split('\n'):
        if line.strip():
            q = json.loads(line)
            questions[q['topic_id']].append(q)
    _, reranker, _ = build_backends(cfg)
    by_topic = collections.defaultdict(list)
    for d in docs:
        by_topic[d.metadata['topic']].append(d)
    started, rows, gaps = time.time(), [], []
    # Every topic's passage x question scores are kept, so an interrupted run skips the topics already scored.
    scores_path = tap / 'question_scores.jsonl'
    saved = {}
    if scores_path.exists():
        for line in scores_path.read_text(encoding='utf-8').split('\n'):
            try:
                row = json.loads(line)
            except ValueError:
                continue   # empty or cut-off line
            saved[row['topic']] = row['scores']
    for topic in sorted(by_topic):
        topic_docs, qs = by_topic[topic], questions[topic]
        score = saved.get(topic)
        if score is None or set(score) != {d.doc_id for d in topic_docs} or any(
                set(v) != {q['query_id'] for q in qs} for v in score.values()):
            score = {d.doc_id: {} for d in topic_docs}
            for q in qs:   # one batch per question over the topic's passages
                for d, s in zip(topic_docs, score_documents(reranker, q['question'], topic_docs)):
                    score[d.doc_id][q['query_id']] = float(s)
            with open(scores_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'topic': topic, 'scores': score}) + '\n')
                f.flush()
                os.fsync(f.fileno())
        used = collections.Counter()
        for d in sorted(topic_docs, key=lambda d: d.doc_id):
            best = max(score[d.doc_id].values())
            eligible = [q for q in qs if score[d.doc_id][q['query_id']] >= best - args.slack]
            choice = min(eligible, key=lambda q: (used[q['intent']], -score[d.doc_id][q['query_id']], q['query_id']))
            used[choice['intent']] += 1
            gaps.append(best - score[d.doc_id][choice['query_id']])
            rows.append({'doc_id': d.doc_id, 'query': choice['question'], 'query_id': choice['query_id'],
                         'topic_id': topic, 'intent': choice['intent'],
                         'qwen': round(score[d.doc_id][choice['query_id']], 4), 'qwen_best': round(best, 4),
                         'eligible': len(eligible)})
        print(f'{topic}: {len(topic_docs)} passages, intents {dict(used)}', flush=True)
    order = {d.doc_id: i for i, d in enumerate(docs)}
    rows.sort(key=lambda r: order[r['doc_id']])
    old = tap / 'queries.jsonl'
    if old.exists() and not (tap / 'queries_bm25.jsonl').exists():
        shutil.copy2(old, tap / 'queries_bm25.jsonl')
    tmp = tap / 'queries.jsonl.tmp'   # written whole, then swapped in, so an interruption never loses the file
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    os.replace(tmp, old)
    info_path = tap / 'selection.json'
    info = json.loads(info_path.read_text(encoding='utf-8')) if info_path.exists() else {}
    info.update(query_rule='reranker, within slack of the best, least-used intent first', slack=args.slack,
                reranker=getattr(reranker, 'metadata', {}).get('model_name'),
                intents=dict(collections.Counter(r['intent'] for r in rows)),
                median_best_score=statistics.median(r['qwen_best'] for r in rows),
                median_gap_to_best=statistics.median(gaps), seconds=round(time.time() - started, 1))
    info_path.write_text(json.dumps(info, indent=1) + '\n', encoding='utf-8')
    print(f"wrote {len(rows)} questions -> {old} (BM25 version kept as queries_bm25.jsonl); "
          f"median best score {info['median_best_score']:.2f}, median gap {info['median_gap_to_best']:.2f}")


if __name__ == '__main__':
    main()
