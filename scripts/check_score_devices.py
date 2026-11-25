"""Compare the Qwen reranker's scores on two devices on a few passages, before trusting a machine's scores.

  HF_HUB_OFFLINE=0 python -I scripts/check_score_devices.py --data work/tap_full_2of4 --a cpu --b cuda --n 5

On Apple MPS about 7% of the scores were wrong by up to several log-odds (CHANGELOG, TAP v3), and nothing in the
run shows it, so a new machine (CUDA on Colab, for example) is checked against the CPU first. For N passages of --data
(its train.jsonl and queries.jsonl), the original passage and a version that begins with the first reward question
are scored against the passage's reward questions on both devices. Exit code 1 when a score differs by more than
--tolerance (default 0.2 log-odds; MPS differed by more than 0.5 in many of them).
"""
import argparse
import json
import os
import sys
from pathlib import Path


def read_jsonl(path, limit=None):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def cells(data: Path, n: int, passage_words):
    """[(query, document)]: the original passage and an echo version, for the first n passages and their reward
    questions."""
    from geo_pipeline.io import load_documents
    from geo_pipeline.textutils import insert_sentence, to_passage
    from geo_pipeline.types import Document
    rows = {r['doc_id']: r for r in read_jsonl(data / 'queries.jsonl')}
    docs = [to_passage(d, passage_words) for d in load_documents(data / 'train.jsonl')][:n]
    out = []
    for d in docs:
        reward = [q['query'] for q in rows[d.doc_id]['reward_queries']]
        echo = Document(d.doc_id, d.title, insert_sentence(d.text, reward[0], 'start'), d.metadata)
        out += [(q, doc) for doc in (d, echo) for q in reward]
    return out


def compare(a: list[float], b: list[float], tolerance: float) -> dict:
    diffs = [abs(x - y) for x, y in zip(a, b)]
    worst = max(range(len(diffs)), key=diffs.__getitem__) if diffs else None
    return {'cells': len(diffs), 'max_diff': max(diffs) if diffs else 0.0,
            'mean_diff': sum(diffs) / len(diffs) if diffs else 0.0, 'worst_cell': worst,
            'over_tolerance': sum(d > tolerance for d in diffs), 'ok': all(d <= tolerance for d in diffs)}


def score_all(reranker, pairs) -> list[float]:
    from geo_pipeline.backends import score_documents
    values = []
    for query, doc in pairs:   # one query per call, as the run does per question
        values += score_documents(reranker, query, [doc])
    return [float(v) for v in values]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--config', default='configs/tap_topic.json')
    ap.add_argument('--a', default='cpu')
    ap.add_argument('--b', default='cuda')
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--tolerance', type=float, default=0.2)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--out')
    args = ap.parse_args(argv)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from geo_pipeline.qwen_reranker import QwenReranker
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    pairs = cells(Path(args.data), args.n, cfg.get('passage_words'))
    scores = {}
    for name in dict.fromkeys((args.a, args.b)):
        opts = {**cfg['reranker_options'], 'device': name, 'batch_size': args.batch_size}
        reranker = QwenReranker(**opts)
        print(f'{name}: scoring {len(pairs)} cells on {reranker.metadata.get("device", reranker.device)} '
              f'dtype {reranker.metadata.get("dtype")}', flush=True)
        scores[name] = score_all(reranker, pairs)
        del reranker
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    result = compare(scores[args.a], scores[args.b], args.tolerance)
    result['a'], result['b'], result['tolerance'] = args.a, args.b, args.tolerance
    if args.out:
        Path(args.out).write_text(json.dumps({**result, 'scores': scores}, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=1))
    if not result['ok']:
        print(f"scores on {args.b} differ from {args.a} by more than {args.tolerance} in {result['over_tolerance']} of "
              f"{result['cells']} cells: do not use {args.b} for this run")
        return 1
    print(f'{args.b} agrees with {args.a}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
