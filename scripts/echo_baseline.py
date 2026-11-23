"""Echo baseline for the TAP v2 pairs: the question itself as the first sentence (step A's X2, no Phi).

For every pair in outputs/tap-v2/batch_*/preferences.jsonl: first-stage ranks of the echo version (the same
hybrid first stage as retrieval_effect.py) and its Qwen log-odds on the CPU. The original and the chosen version
of the first `ncal` documents are re-scored on the CPU too, to compare with the MPS scores of the run.
Rows are appended as they finish, so a stopped run keeps what it measured.

  python -I scripts/echo_baseline.py . outputs/tap-v2/echo_baseline.jsonl [ncal]

Used for the X2 comparison in CHANGELOG.md ("TAP v3: topic prompts"): on v2 batches 1-4 the prepended question
passed retrieval for 399 of 399 passages and scored above the chosen sentence in 254 of 399.
"""
import glob
import json
import os
import sys
import time

repo, out = sys.argv[1], sys.argv[2]
ncal = int(sys.argv[3]) if len(sys.argv) > 3 else 30
os.chdir(repo)
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import torch  # noqa: E402

torch.set_num_threads(4)
from geo_pipeline.io import load_documents, read_jsonl          # noqa: E402
from geo_pipeline.qwen_reranker import QwenReranker              # noqa: E402
from geo_pipeline.question_first import build_first_stage, ranks  # noqa: E402
from geo_pipeline.textutils import insert_sentence, to_passage   # noqa: E402
from geo_pipeline.types import Document                          # noqa: E402

t0 = time.time()
sel = json.load(open('data/tap/v2/selection.json'))
cfg = json.load(open(sel['config']))
tap = json.load(open('configs/tap_score.json'))
pairs = [p for f in sorted(glob.glob('outputs/tap-v2/batch_*/preferences.jsonl')) for p in read_jsonl(f)]
prog = {r['doc_id']: r for f in sorted(glob.glob('outputs/tap-v2/batch_*/track1_progress.jsonl')) for r in read_jsonl(f)}
docs = {d.doc_id: to_passage(d, tap.get('passage_words')) for d in load_documents('data/tap/v2/train.jsonl')}
done = {r['doc_id'] for r in read_jsonl(out)} if os.path.exists(out) else set()
todo = [p for p in pairs if p['source_doc_id'] not in done]
for p in todo:
    if docs[p['source_doc_id']].text != p['start_text']:
        raise SystemExit(f"{p['source_doc_id']}: the pair's passage differs from data/tap/v2/train.jsonl")

index, _ = build_first_stage(cfg, sel['corpus_file'], 'cpu', 4)
opts = {**tap['reranker_options'], 'device': 'cpu', 'batch_size': 4, 'local_files_only': True}
opts.pop('dtype', None)
reranker = QwenReranker(**opts)
print(f'ready in {time.time() - t0:.0f} s; {len(todo)} pairs to measure', flush=True)

with open(out, 'a', encoding='utf-8') as f:
    for i, p in enumerate(todo):
        src = docs[p['source_doc_id']]
        q = p['query']
        echo = Document(src.doc_id, src.title, insert_sentence(src.text, q.strip(), 'start'), dict(src.metadata))
        row = {'doc_id': src.doc_id, 'query': q, 'echo': ranks(index, q, src.doc_id, sel['pool_k'], sel['pass_k'], echo)}
        batch = [echo]
        calibrate = len(done) + i < ncal
        if calibrate:
            batch += [src, Document(src.doc_id, src.title, p['chosen'], dict(src.metadata))]
        scores = reranker.score_many(q, batch)
        row['echo_score'] = float(scores[0])
        if calibrate:
            row['cpu_x0_score'], row['cpu_chosen_score'] = float(scores[1]), float(scores[2])
        row['x0_score'] = prog.get(src.doc_id, {}).get('x0_score')
        row['chosen_score'], row['rejected_score'] = p['chosen_score'], p['rejected_score']
        f.write(json.dumps(row) + '\n')
        f.flush()
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            print(f'  {i + 1}/{len(todo)} pairs, {time.time() - t0:.0f} s', flush=True)
