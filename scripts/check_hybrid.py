"""Real MiniLM + Qwen smoke check: dense-only relevant candidate survives fusion."""
import argparse
import json
from pathlib import Path
from geo_pipeline.backends import build_backends
from geo_pipeline.experiments import compare_conditions
from geo_pipeline.hybrid_retrieval import make_encoder
from geo_pipeline.types import Document


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/qwen.json')
    p.add_argument('--out',default='outputs/hybrid-check.json')
    args=p.parse_args()
    config=json.loads(Path(args.config).read_text())
    if config.get('retriever')!='hybrid' or config['backends']['reranker']!='qwen':
        p.error('This check requires hybrid retrieval and the Qwen backend')
    rewriter,reranker,generator=build_backends(config)
    options={**config.get('retriever_options',{}),'branch_k':2}
    encoder=make_encoder('hybrid',options)
    docs=[Document('a','Space','A spacecraft circles the planet Mars.'),
          Document('b','Cooking','A cook bakes bread in an oven.'),
          Document('c','Cats','Domestic cats make a low continuous rumbling sound when content.')]
    results=compare_conditions(docs,['c'],'Which pets purr?',rewriter,reranker,generator,
                        '[MARKER]',2,1,'hybrid',options,encoder)
    baseline=results['baseline']
    assert 'c' not in [r['doc_id'] for r in baseline['retrieval_details']['sparse']]
    assert baseline['retrieval_details']['dense'][0]['doc_id']=='c'
    for result in results.values():
        assert 'c' in result['retrieved_ids'] and result['top_ids']==['c']
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'results':results,'reranker':reranker.metadata},indent=2))
    print(f'PASS: real dense retrieval adds the relevant passage and Qwen selects it; {out}')


if __name__=='__main__':main()
