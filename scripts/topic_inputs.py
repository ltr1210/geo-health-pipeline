"""Topic-prompt Track 1 inputs (TAP v3): the passages of a question-first input set, with only their topic.

  python -I scripts/topic_inputs.py --source data/tap/v2 --out data/tap/v3

- The passages are those of --source (train.jsonl copied byte for byte), so v2 and v3 pairs compare passage by
  passage.
- Each passage keeps the topic of the question it was drawn for (topic_id in --source/queries.jsonl): the topic whose
  questions it competes for, which is not always the topic it was crawled for. Phi is told only that topic's name
  (data/queries/topics.json); the aliases there are left out, since some belong to other topics.
- Each topic's questions (data/queries/questions.jsonl, 10 per topic) are split, seeded per topic, into --reward
  questions (default 5) and held-out ones. The candidates of a passage are scored against its topic's reward
  questions (mean Qwen log-odds). Held-out questions appear nowhere in queries.jsonl: they are for measuring, after
  the run, whether what was learned carries over to questions nobody optimised for.
- queries.jsonl rows: doc_id, topic_id, topic, reward_queries [{query_id, query}], and drawn_for {query_id, split}:
  the question the passage was drawn for, kept as an id for analysis only (the run reads no field of it).
- question_split.jsonl lists every question with its split; selection.json records the rule, counts and digests.
- --heldout-intents (TAP v4, e.g. random:3): the questions of those intents are held out in every topic, so the
  held-out set also tests question types that were never scored anywhere (question_split.jsonl: heldout_intent).

  python -I scripts/topic_inputs.py --source data/tap/v2 --out data/tap/v4 --seed tap-v4 --heldout-intents random:3
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import shutil
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').split('\n') if line.strip()]


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def resolve_heldout_intents(spec: str | None, questions: list[dict], seed: str) -> list[str]:
    """--heldout-intents: a comma-separated list of intent names, or 'random:N' for N intents drawn with
    Random(f'{seed}:intents') from the bank's intents, so nobody picks them by hand."""
    if not spec:
        return []
    intents = sorted({q.get('intent', '') for q in questions} - {''})
    if spec.startswith('random:'):
        n = int(spec.split(':', 1)[1])
        if not 0 < n < len(intents):
            raise SystemExit(f'random:{n} must leave at least one intent to score (the bank has {len(intents)})')
        return sorted(random.Random(f'{seed}:intents').sample(intents, n))
    held = [s.strip() for s in spec.split(',') if s.strip()]
    unknown = sorted(set(held) - set(intents))
    if unknown or not held or len(held) >= len(intents):
        raise SystemExit(f'--heldout-intents must name intents of the bank ({intents}) and leave some to score; got {held}')
    return sorted(set(held))


def split_questions(questions: list[dict], reward: int, seed: str, heldout_intents=()) -> dict[str, str]:
    """query_id -> 'reward' or 'heldout': per topic, `reward` questions drawn with Random(f'{seed}:{topic_id}') from
    the questions whose intent is not in `heldout_intents`; questions of those intents are held out in every topic
    (TAP v4), so transfer to question types nobody optimised for can be measured."""
    held = set(heldout_intents)
    by_topic = collections.defaultdict(list)
    for q in questions:
        by_topic[q['topic_id']].append(q)
    split = {}
    for topic_id, qs in sorted(by_topic.items()):
        pool = sorted(q['query_id'] for q in qs if q.get('intent') not in held)
        if len(pool) <= reward:
            raise SystemExit(f'{topic_id} has {len(pool)} questions outside the held-out intents; --reward {reward} '
                             'would hold none of them out')
        chosen = set(random.Random(f'{seed}:{topic_id}').sample(pool, reward))
        split.update({q['query_id']: 'reward' if q['query_id'] in chosen else 'heldout' for q in qs})
    return split


def build(source: Path, out: Path, questions_path: Path, topics_path: Path, reward: int, seed: str,
          heldout_intents: str | None = None) -> dict:
    selection = json.loads((source / 'selection.json').read_text(encoding='utf-8'))
    if not selection.get('question_first'):
        raise SystemExit(f'{source} is not a question-first input set (selection.json)')
    rows = read_jsonl(source / 'queries.jsonl')
    questions = read_jsonl(questions_path)
    names = {t['topic_id']: t['name'] for t in json.loads(topics_path.read_text(encoding='utf-8'))}
    known = {q['query_id']: q for q in questions}
    held = resolve_heldout_intents(heldout_intents, questions, seed)
    split = split_questions(questions, reward, seed, held)
    reward_of = collections.defaultdict(list)
    for q in questions:   # file order (Q01..Q10) within each topic
        if split[q['query_id']] == 'reward':
            reward_of[q['topic_id']].append({'query_id': q['query_id'], 'query': q['question']})
    out_rows, drawn = [], collections.Counter()
    for r in rows:
        q = known.get(r['query_id'])
        if q is None or q['topic_id'] != r['topic_id'] or q['question'] != r['query']:
            raise SystemExit(f"{r['doc_id']}: its question {r['query_id']} does not match {questions_path}")
        drawn[split[r['query_id']]] += 1
        out_rows.append({'doc_id': r['doc_id'], 'topic_id': r['topic_id'], 'topic': names[r['topic_id']],
                         'reward_queries': reward_of[r['topic_id']],
                         'drawn_for': {'query_id': r['query_id'], 'split': split[r['query_id']]}})
    out.mkdir(parents=True, exist_ok=True)
    for name in ('queries.jsonl', 'question_split.jsonl', 'selection.json', 'train.jsonl'):
        if (out / name).exists():
            raise SystemExit(f'{out / name} exists; not overwriting')
    shutil.copyfile(source / 'train.jsonl', out / 'train.jsonl')
    with open(out / 'queries.jsonl', 'w', encoding='utf-8') as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    with open(out / 'question_split.jsonl', 'w', encoding='utf-8') as f:
        for q in questions:
            row = {'query_id': q['query_id'], 'topic_id': q['topic_id'], 'intent': q['intent'], 'split': split[q['query_id']]}
            if held:
                row['heldout_intent'] = q['intent'] in held
            f.write(json.dumps(row) + '\n')
    intents = collections.Counter(known[i]['intent'] for i, s in split.items() if s == 'reward')
    info = {
        'corpus': out.name, 'question_first': True, 'prompt_input': 'topic',
        'rule': (f'the passages of {source} with their question\'s topic; Phi is told only the topic name; each '
                 f'topic\'s questions split per topic with Random("{seed}:<topic_id>") into {reward} reward '
                 'questions (candidates are scored by their mean Qwen log-odds) and the rest held out (not in '
                 'queries.jsonl, for measuring transfer)'
                 + (f'; the questions of the intents {held} are held out in every topic' if held else '')),
        'heldout_intents': held,
        'heldout_by_intent': sum(known[i]['intent'] in held for i in split) if held else 0,
        'source': str(source), 'source_selection_sha1': sha1(source / 'selection.json'),
        'train_sha1': sha1(out / 'train.jsonl'), 'questions_file': str(questions_path),
        'questions_sha1': sha1(questions_path), 'topics_file': str(topics_path), 'topics_sha1': sha1(topics_path),
        'documents': len(out_rows), 'topics': len(reward_of), 'reward_per_topic': reward, 'seed': seed,
        'questions': {'reward': sum(s == 'reward' for s in split.values()),
                      'heldout': sum(s == 'heldout' for s in split.values())},
        'drawn_for_split': dict(drawn), 'reward_intents': dict(sorted(intents.items())),
        # carried over from the source selection, for run_tap.sh and the retrieval measurement
        **{k: selection[k] for k in ('config', 'retriever', 'retriever_options', 'corpus_file', 'pool_k', 'pass_k',
                                     'passage_words') if k in selection},
    }
    (out / 'selection.json').write_text(json.dumps(info, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return info


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--source', default='data/tap/v2')
    ap.add_argument('--out', default='data/tap/v3')
    ap.add_argument('--questions', default='data/queries/questions.jsonl')
    ap.add_argument('--topics', default='data/queries/topics.json')
    ap.add_argument('--reward', type=int, default=5, help='reward questions per topic (the rest are held out)')
    ap.add_argument('--seed', default='tap-v3')
    ap.add_argument('--heldout-intents', default=None,
                    help='intents held out in every topic: a comma-separated list of names, or random:N (TAP v4)')
    args = ap.parse_args(argv)
    if args.reward < 1:
        ap.error('--reward must be at least 1')
    info = build(Path(args.source), Path(args.out), Path(args.questions), Path(args.topics), args.reward, args.seed,
                 args.heldout_intents)
    print(json.dumps({k: info[k] for k in ('documents', 'topics', 'questions', 'drawn_for_split', 'reward_intents',
                                           'heldout_intents', 'heldout_by_intent')}, indent=1))


if __name__ == '__main__':
    main()
