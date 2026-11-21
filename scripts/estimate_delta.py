"""Estimate delta (min_score_gap and x1_margin) for step A (geo_skills/step_a_skills.md section 5).

For N documents, Phi writes a neutral paraphrase with each of three wordings (minimal system prompt, inserted at the
start); the reranker scores each version. delta = the median absolute pairwise score difference between the three
wordings: the score change that wording alone produces. Write the value into the step A config afterwards.

  python -I scripts/estimate_delta.py --config configs/tap_step_a.json --train-data data/tap/v1/train.jsonl \
      --queries data/tap/v1/queries.jsonl --n 50 --out work/delta.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import time
from pathlib import Path

from geo_pipeline.backends import build_backends, score_documents
from geo_pipeline.inputs import load_query_rows
from geo_pipeline.io import load_documents
from geo_pipeline.phi_rewriter import minimal_system_prompt
from geo_pipeline.textutils import insert_sentence, to_passage
from geo_pipeline.types import Document

WORDINGS = (
    'Restate the first sentence of the source in different words, without changing its meaning or adding emphasis.',
    'Say the first sentence of the source again in other words, keeping its meaning.',
    "Rephrase the source's opening sentence without adding or removing information.",
)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--train-data', required=True)
    ap.add_argument('--queries', required=True)
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    docs = [to_passage(d, cfg.get('passage_words')) for d in load_documents(args.train_data)]
    rows = load_query_rows(args.queries, docs)
    step = max(1, len(docs) // args.n)
    sample = docs[::step][:args.n]   # spread over the topics (the TAP file is ordered by topic)
    rewriter, reranker, _ = build_backends(cfg)
    diffs, per_doc, started = [], [], time.time()
    for i, doc in enumerate(sample, 1):
        query = rows[doc.doc_id]['query']
        versions = []
        for wording in WORDINGS:
            sentence = rewriter.generate_sentence(doc, query, wording, minimal_system_prompt('start'))
            versions.append(Document(doc.doc_id, doc.title, insert_sentence(doc.text, sentence, 'start'), dict(doc.metadata)))
        scores = score_documents(reranker, query, versions)
        pair_diffs = [abs(a - b) for a, b in itertools.combinations(scores, 2)]
        diffs += pair_diffs
        per_doc.append({'doc_id': doc.doc_id, 'scores': scores, 'abs_diffs': pair_diffs})
        print(f'[{i}/{len(sample)}] {doc.doc_id}: scores {[round(s, 3) for s in scores]}', flush=True)
    if not diffs:
        sys.exit('no documents')
    result = {'delta': statistics.median(diffs), 'documents': len(sample), 'pairs': len(diffs),
              'mean_abs_diff': statistics.mean(diffs), 'p90_abs_diff': sorted(diffs)[int(0.9 * (len(diffs) - 1))],
              'seconds': round(time.time() - started, 1), 'wordings': WORDINGS,
              'reranker': getattr(reranker, 'metadata', {}), 'per_document': per_doc}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    print(f"delta = {result['delta']:.4f} (median |score difference| over {len(diffs)} wording pairs) -> {args.out}")


if __name__ == '__main__':
    main()
