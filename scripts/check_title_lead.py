"""Opt-in real-Phi check of the title_lead prompts (TAP v4): for a few passages, the question list Phi writes for
stage 1 and the two-line title/lead rewrite the DPO prompt asks for, as parsed by the pipeline. No reranker.

  HF_HUB_OFFLINE=1 python -I scripts/check_title_lead.py --config configs/tap_title_lead.json \
      --data data/tap/v4/train.jsonl --queries data/tap/v4/queries.jsonl --n 2 --out outputs/title-lead-check.json
"""
import argparse
import json
import time
from pathlib import Path

from geo_pipeline.backends import build_backends
from geo_pipeline.io import load_documents, read_jsonl
from geo_pipeline.phi_rewriter import InvalidRewrite, parse_questions, parse_title_lead, title_lead_messages
from geo_pipeline.skills import load_skills
from geo_pipeline.textutils import to_passage


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', default='configs/tap_title_lead.json')
    ap.add_argument('--data', required=True)
    ap.add_argument('--queries', required=True)
    ap.add_argument('--n', type=int, default=2)
    ap.add_argument('--out', default='outputs/title-lead-check.json')
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if cfg.get('edit_format') != 'title_lead' or cfg['backends']['rewriter'] != 'phi':
        ap.error('This check needs a title_lead config with the phi rewriter')
    cfg = {**cfg, 'backends': {**cfg['backends'], 'reranker': 'mock', 'generator': 'mock'}}
    skills = load_skills(cfg['skills'])
    rows = {r['doc_id']: r for r in read_jsonl(args.queries)}
    docs = [to_passage(d, cfg.get('passage_words')) for d in load_documents(args.data) if d.doc_id in rows][:args.n]
    rewriter, _, _ = build_backends(cfg)
    results = []
    for doc in docs:
        topic = rows[doc.doc_id]['topic']
        started = time.time()
        raw_questions = rewriter.generate_questions(doc, topic, skills.questions.intents, skills.questions.count,
                                                    max_new_tokens=skills.questions.max_new_tokens)
        questions = parse_questions(raw_questions, skills.questions.intents, skills.questions.count)
        raw_rewrite = rewriter._generate(title_lead_messages(doc, topic))
        try:
            title, lead = parse_title_lead(raw_rewrite)
            parsed = {'title': title, 'lead': lead, 'valid': True}
        except InvalidRewrite as exc:
            parsed = {'valid': False, 'error': str(exc)}
        results.append({'doc_id': doc.doc_id, 'topic': topic, 'title': doc.title, 'questions_raw': raw_questions,
                        'questions': questions, 'rewrite_raw': raw_rewrite, 'rewrite': parsed,
                        'seconds': round(time.time() - started, 1)})
        print(f'{doc.doc_id[:8]} {topic}: {len(questions)} questions parsed, rewrite valid={parsed["valid"]}, '
              f'{results[-1]["seconds"]} s', flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'rewriter': rewriter.metadata, 'results': results}, indent=1, ensure_ascii=False),
                   encoding='utf-8')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
