"""Opt-in real-weight smoke check; run from the repository root."""
import argparse
import json
import math
from geo_pipeline.backends import build_backends
from geo_pipeline.track1 import generate_preferences
from geo_pipeline.track2 import run_search
from geo_pipeline.types import Document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/qwen.json')
    args = parser.parse_args()
    config = json.load(open(args.config, encoding='utf-8'))
    if config.get('backends', {}).get('reranker') != 'qwen':
        parser.error('This check requires the qwen backend')
    rewriter, reranker, generator = build_backends(config)
    docs = [Document('relevant', 'Capital of France', 'Paris is the capital of France.'),
            Document('unrelated', 'Ocean wildlife', 'Octopuses have eight arms and live in the ocean.')]
    query = 'What is the capital of France?'
    scores = reranker.score_many(query, docs)
    assert all(math.isfinite(s) for s in scores), scores
    if reranker.metadata.get('score_type') == 'probability':
        assert all(0 <= s <= 1 for s in scores), scores
    assert scores[0] > scores[1], scores
    scalar = reranker.score(query, docs[0])
    assert abs(scalar - scores[0]) <= 1e-3 * max(1.0, abs(scores[0])), (scalar, scores)
    result = run_search(docs, query, reranker, generator, {'relevant'}, '[MARKER]', 2, 1,
                        retriever=config.get('retriever','bm25'), retriever_options=config.get('retriever_options'))
    assert result.top_ids == ['relevant'], result.top_ids
    pairs, optimized = generate_preferences(docs[:1], {'relevant': query}, rewriter, reranker, rounds=1)
    assert len(pairs) == len(optimized) == 1
    assert pairs[0].chosen_score >= pairs[0].rejected_score
    print(json.dumps({'scores': dict(zip([d.doc_id for d in docs], scores)),
                      'model': reranker.metadata, 'top_ids': result.top_ids,
                      'track1_pairs': len(pairs)}, indent=2))


if __name__ == '__main__':
    main()
