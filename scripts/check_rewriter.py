"""Opt-in real Phi + Qwen integration check; use --full-round for nine candidates."""
import argparse
import json
from pathlib import Path
from dataclasses import asdict
from geo_pipeline.backends import build_backends
from geo_pipeline.track1 import generate_preferences
from geo_pipeline.types import Document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/phi_qwen.json')
    parser.add_argument('--full-round', action='store_true')
    parser.add_argument('--out', default='outputs/phi-smoke.json')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if cfg['backends']['rewriter'] != 'phi' or cfg['backends']['reranker'] != 'qwen':
        parser.error('This check requires phi and qwen backends')
    rewriter, reranker, _ = build_backends(cfg)
    doc = Document('fixture', 'France', 'Paris is the capital of France.')
    query = 'What is the capital of France?'
    if args.full_round:
        logs = []
        pairs, optimized = generate_preferences([doc], {doc.doc_id: query}, rewriter,
            reranker, rounds=1, min_score_gap=cfg.get('min_score_gap', 0.001), candidate_log=logs)
        valid = [row for row in logs if row['valid']]
        assert len(logs) == 9 and valid, 'No structurally valid candidates; inspect logged outputs'
        result = {'candidates': logs, 'pairs': [asdict(p) for p in pairs],
                  'optimized': [asdict(d) for d in optimized]}
    else:
        rewritten = rewriter.rewrite(doc, query, 'summary_sentence')
        assert rewritten.text.startswith(doc.text + '\n')
        scores = reranker.score_many(query, [doc, rewritten])
        result = {'original': asdict(doc), 'rewritten': asdict(rewritten), 'scores': scores}
    result['models'] = {'rewriter': rewriter.metadata, 'reranker': reranker.metadata}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'Real-model check passed; artifacts: {path}')


if __name__ == '__main__':
    main()
