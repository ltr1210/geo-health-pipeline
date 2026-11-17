"""Opt-in real Qwen -> LLaMA baseline check on a small nonmedical fixture."""
import argparse
import json
from pathlib import Path
from geo_pipeline.backends import build_backends
from geo_pipeline.track2 import run_search
from geo_pipeline.types import Document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/qwen_llama.json')
    parser.add_argument('--out', default='outputs/llama-smoke.json')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if cfg['backends']['generator'] != 'llama' or cfg['backends']['reranker'] != 'qwen':
        parser.error('This check requires Qwen and LLaMA backends')
    cfg.setdefault('generator_options', {}).update(max_new_tokens=48, max_input_tokens=512)
    _, reranker, generator = build_backends(cfg)
    docs = [Document('france', 'France', 'Paris is the capital of France.'),
            Document('ocean', 'Ocean', 'Octopuses live in the ocean.')]
    result = run_search(docs, 'What is the capital of France? Answer in one short sentence with a source citation.',
                        reranker, generator, {'france'}, '[MARKER]', candidate_k=2, top_n=1,
                        retriever=cfg.get('retriever','bm25'), retriever_options=cfg.get('retriever_options'))
    artifact = {'result': result.to_dict(), 'generator': generator.metadata,
                'reranker': reranker.metadata}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2), encoding='utf-8')
    assert result.top_ids == ['france'], result.top_ids
    assert 'Paris' in result.answer.text, result.answer.text
    assert result.answer.citations == ['france'], result.answer.citations
    print(json.dumps(artifact, indent=2), flush=True)


if __name__ == '__main__':
    main()
