"""Opt-in real hybrid retrieval + Qwen/BGE ensemble check; mock rewriting/answers."""
import argparse
import json
from pathlib import Path
from geo_pipeline.backends import build_backends
from geo_pipeline.experiments import compare_conditions
from geo_pipeline.hybrid_retrieval import make_encoder
from geo_pipeline.types import Document


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/ensemble.json')
    p.add_argument('--out',default='outputs/ensemble-check.json')
    args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if cfg['backends']['reranker']!='ensemble':
        p.error('This check requires the ensemble reranker')
    rewriter,reranker,generator=build_backends(cfg)
    method=cfg.get('retriever','bm25')
    options={**cfg.get('retriever_options',{}),'branch_k':2}
    encoder=make_encoder(method,options)
    docs=[Document('france','France','Paris is the capital of France.'),
          Document('ocean','Ocean','Octopuses live in the ocean.'),
          Document('bread','Bread','A baker prepares bread in an oven.')]
    results=compare_conditions(docs,['france'],'What is the capital of France?',rewriter,reranker,
               generator,'[MARKER]',2,1,method,options,encoder)
    for result in results.values():
        assert result['top_ids']==['france'],result['top_ids']
        details=result['reranker_details']
        assert set(details['scores'])=={'qwen','bge'}
        for name,rows in details['scores'].items():
            assert [row['doc_id'] for row in rows]==result['retrieved_ids']
            assert min(rows,key=lambda row:row['rank'])['doc_id']=='france',name
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'results':results,'reranker':reranker.metadata},indent=2))
    print(f'PASS: real Qwen+BGE score identical candidates and fuse correct rankings; {out}')


if __name__=='__main__':main()
