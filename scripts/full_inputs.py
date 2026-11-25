"""Inputs for the full Track 1 run: every training passage of the corpus (12,022), for the topic-only sentence format.

  python -I scripts/full_inputs.py --out work/tap_full                      # all passages
  python -I scripts/full_inputs.py --out work/tap_full_1of2 --shard 1/2     # half of the batches, for a second machine
  python -I scripts/full_inputs.py --out work/tap_full --expect data/tap/full/reference.json   # compare with the reference

- The passages are the corpus rows with split "train" (data/corpus/v1; the test split stays untouched).
- Topics, one per passage:
    v4         the 1,000 passages of data/tap/v4 keep the topic they had there;
    retrieval  the other passages in some question's first-stage top 200 (data/tap/v2/candidates.jsonl) get the topic
               of one of those questions, drawn with Random(f'{seed}:{doc_id}') (so a passage can be told a topic it
               is not about, as in v2-v4);
    page       the rest keep the topic of their title or URL (metadata.topic), since no question reaches them.
- Reward questions: the question split of data/tap/v4 (question_split.jsonl is copied, reward_queries come from its
  rows), so the pairs are scored against the same questions as the pilots' measurements.
- Order: rounds over the topics (the r-th passage of every topic), v4 passages first inside a topic, so a run
  stopped early still has pairs of every topic. The passages of --heldout-topics (default 20) come last and are the
  ones to leave out of DPO training (selection.json: heldout_topics): evaluate on topics the model never trained on.
- eval_passages.json lists --eval-per-topic (default 5) passages of every held-out topic, the pilots' evaluation
  passages first. They need no pairs: trained_effect.py reads their text and topic only.
- --shard K/N keeps every N-th block of --batch passages (default 100, the BATCH of run_tap.sh), so N machines can run
  in parallel with their own OUT; their batch pairs are concatenated afterwards.
- selection.json holds the counts and digests; order_sha1 identifies the passages, their topics and their order.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Values the first-stage tools (topic_effect.py, trained_effect.py) read from selection.json
CARRIED = ('config', 'retriever', 'retriever_options', 'corpus_file', 'pool_k', 'pass_k', 'passage_words')


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').split('\n') if line.strip()]


def sha1(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def get_corpus_module():
    spec = importlib.util.spec_from_file_location('get_corpus', HERE / 'get_corpus.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assign_topics(page_topic: dict[str, str], v4_topic: dict[str, str], candidates: dict[str, list[str]],
                  question_topic: dict[str, str], seed: str) -> dict[str, dict]:
    """doc_id -> {'topic_id', 'source', 'query_id'} (query_id: the question drawn, None for 'page')."""
    out = {}
    for doc_id, topic in page_topic.items():
        if doc_id in v4_topic:
            out[doc_id] = {'topic_id': v4_topic[doc_id], 'source': 'v4', 'query_id': None}
        elif doc_id in candidates:
            qid = random.Random(f'{seed}:{doc_id}').choice(sorted(candidates[doc_id]))
            out[doc_id] = {'topic_id': question_topic[qid], 'source': 'retrieval', 'query_id': qid}
        else:
            out[doc_id] = {'topic_id': topic, 'source': 'page', 'query_id': None}
    return out


def choose_heldout(counts: dict[str, int], n: int, seed: str, first: str = 'T031', lo: int = 30, hi: int = 200) -> list[str]:
    """n topics from T031 on (no pilot trained on any of them) with lo..hi passages, drawn with Random(f'{seed}:heldout')."""
    eligible = sorted(t for t, c in counts.items() if t >= first and lo <= c <= hi)
    if len(eligible) < n:
        raise SystemExit(f'{n} held-out topics asked for, only {len(eligible)} topics from {first} on have {lo}-{hi} passages')
    return sorted(random.Random(f'{seed}:heldout').sample(eligible, n))


def run_order(topic_of: dict[str, str], v4_ids: set, heldout: set, seed: str) -> tuple[list[str], dict[str, list[str]]]:
    """(order of doc_ids, passages per topic): rounds over the training topics, then over the held-out topics."""
    by_topic = collections.defaultdict(list)
    for doc_id, topic in topic_of.items():
        by_topic[topic].append(doc_id)
    for docs in by_topic.values():
        docs.sort(key=lambda d: (d not in v4_ids, hashlib.sha1(f'{seed}:{d}'.encode()).hexdigest()))

    def rounds(topics):
        order, i = [], 0
        while True:
            row = [by_topic[t][i] for t in topics if i < len(by_topic[t])]
            if not row:
                return order
            order += row
            i += 1
    training = sorted(t for t in by_topic if t not in heldout)
    return rounds(training) + rounds(sorted(t for t in by_topic if t in heldout)), dict(by_topic)


def evaluation_passages(by_topic: dict[str, list[str]], heldout, pilot: set, per_topic: int) -> list[str]:
    """per_topic passages of every held-out topic, the pilots' evaluation passages first."""
    out = []
    for topic in sorted(heldout):
        docs = by_topic[topic]
        out += ([d for d in docs if d in pilot] + [d for d in docs if d not in pilot])[:per_topic]
    return out


def order_sha1(order: list[str], topic_of: dict[str, str]) -> str:
    return hashlib.sha1('\n'.join(f'{d}\t{topic_of[d]}' for d in order).encode()).hexdigest()


def build(out: Path, corpus_dir: Path, v2: Path, v4: Path, questions_path: Path, topics_path: Path, seed: str,
          heldout_n: int, eval_per_topic: int, pilot_eval: Path | None, shard: tuple[int, int] | None, batch: int,
          heldout_lo: int = 30, heldout_hi: int = 200, heldout_first: str = 'T031') -> dict:
    get_corpus = get_corpus_module()
    if not get_corpus.verify(corpus_dir, quiet=True):
        raise SystemExit(f'{corpus_dir}: the corpus shards do not match their manifest (get_corpus.py verify)')
    rows = [r for r in get_corpus.rows(corpus_dir) if r['metadata'].get('split') == 'train']
    by_id = {r['doc_id']: r for r in rows}
    if len(by_id) != len(rows):
        raise SystemExit('duplicate doc_id in the training split')
    names = {t['topic_id']: t['name'] for t in json.loads(topics_path.read_text(encoding='utf-8'))}
    question_topic = {q['query_id']: q['topic_id'] for q in read_jsonl(questions_path)}

    v4_rows = read_jsonl(v4 / 'queries.jsonl')
    reward: dict[str, list[dict]] = {}
    for r in v4_rows:   # reward_queries are the topic's, whatever passage they are on
        if reward.setdefault(r['topic_id'], r['reward_queries']) != r['reward_queries']:
            raise SystemExit(f"{v4}: different reward_queries for {r['topic_id']}")
    missing = sorted(set(names) - set(reward))
    if missing:
        raise SystemExit(f'{v4} has no reward questions for {missing}')
    v4_topic = {r['doc_id']: r['topic_id'] for r in v4_rows}
    v4_drawn = {r['doc_id']: r['drawn_for'] for r in v4_rows}
    unknown = [d for d in v4_topic if d not in by_id]
    if unknown:
        raise SystemExit(f'{len(unknown)} passages of {v4} are not in the training split of {corpus_dir}, e.g. {unknown[0]}')
    candidates: dict[str, list[str]] = collections.defaultdict(list)
    for c in read_jsonl(v2 / 'candidates.jsonl'):
        if c['doc_id'] in by_id:
            candidates[c['doc_id']].append(c['query_id'])

    assigned = assign_topics({d: by_id[d]['metadata']['topic'] for d in by_id}, v4_topic, candidates, question_topic, seed)
    topic_of = {d: a['topic_id'] for d, a in assigned.items()}
    stray = sorted({t for t in topic_of.values() if t not in names})
    if stray:
        raise SystemExit(f'topics not in {topics_path}: {stray}')
    counts = collections.Counter(topic_of.values())
    heldout = choose_heldout(counts, heldout_n, seed, heldout_first, heldout_lo, heldout_hi) if heldout_n else []
    order, by_topic = run_order(topic_of, set(v4_topic), set(heldout), seed)
    pilot = set(json.loads(pilot_eval.read_text(encoding='utf-8'))['doc_ids']) if pilot_eval else set()
    eval_ids = evaluation_passages(by_topic, heldout, pilot, eval_per_topic)

    picked = order if shard is None else [d for i, d in enumerate(order) if (i // batch) % shard[1] == shard[0] - 1]
    out.mkdir(parents=True, exist_ok=True)
    for name in ('train.jsonl', 'queries.jsonl', 'question_split.jsonl', 'selection.json', 'eval_passages.json'):
        if (out / name).exists():
            raise SystemExit(f'{out / name} exists; not overwriting')
    split = {r['query_id']: r['split'] for r in read_jsonl(v4 / 'question_split.jsonl')}
    with open(out / 'train.jsonl', 'w', encoding='utf-8') as f:
        for d in picked:
            f.write(json.dumps(by_id[d], ensure_ascii=False) + '\n')
    with open(out / 'queries.jsonl', 'w', encoding='utf-8') as f:
        for d in picked:
            a = assigned[d]
            drawn = v4_drawn.get(d) or {'query_id': a['query_id'],
                                        'split': split.get(a['query_id']) if a['query_id'] else None}
            f.write(json.dumps({'doc_id': d, 'topic_id': a['topic_id'], 'topic': names[a['topic_id']],
                                'reward_queries': reward[a['topic_id']], 'drawn_for': drawn,
                                'topic_source': a['source']}, ensure_ascii=False) + '\n')
    shutil.copyfile(v4 / 'question_split.jsonl', out / 'question_split.jsonl')
    (out / 'eval_passages.json').write_text(json.dumps({
        'rule': f'{eval_per_topic} passages of each held-out topic (no DPO training on these topics): the pilots\' '
                'evaluation passages first, then by sha1(seed:doc_id)',
        'heldout_topics': heldout, 'doc_ids': eval_ids}, indent=1) + '\n', encoding='utf-8')

    base = json.loads((v4 / 'selection.json').read_text(encoding='utf-8'))
    sources = collections.Counter(assigned[d]['source'] for d in picked)
    info = {
        'corpus': out.name, 'question_first': False, 'prompt_input': 'topic',
        'rule': 'every training passage of the corpus, each with one topic; Phi is told only the topic name; the '
                'question split of data/tap/v4 (reward questions scored, the rest held out)',
        'seed': seed, 'documents': len(picked), 'all_documents': len(order), 'topics': len(counts),
        'topic_source': dict(sorted(sources.items())), 'shard': list(shard) if shard else None, 'batch': batch,
        'heldout_topics': heldout, 'heldout_passages': sum(counts[t] for t in heldout),
        'eval_passages': len(eval_ids), 'order_sha1': order_sha1(order, topic_of),
        'train_sha1': sha1(out / 'train.jsonl'), 'queries_sha1': sha1(out / 'queries.jsonl'),
        'source_v4_selection_sha1': sha1(v4 / 'selection.json'), 'questions_sha1': sha1(questions_path),
        'topics_sha1': sha1(topics_path), **{k: base[k] for k in CARRIED if k in base},
    }
    (out / 'selection.json').write_text(json.dumps(info, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return info


def check_reference(info: dict, path: Path) -> list[str]:
    """What the reference (built on another machine) says differs from this build."""
    ref = json.loads(path.read_text(encoding='utf-8'))
    keys = ['order_sha1', 'all_documents', 'heldout_topics', 'seed']
    if info['shard'] is None:   # a shard's files differ from the full build's
        keys += ['train_sha1', 'queries_sha1']
    return [f'{k}: {info[k]} here, {ref[k]} in {path}' for k in keys if info[k] != ref[k]]


def parse_shard(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    k, n = (int(x) for x in text.split('/', 1))
    if not 1 <= k <= n:
        raise SystemExit('--shard must be K/N with 1 <= K <= N')
    return k, n


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--corpus', default='data/corpus/v1')
    ap.add_argument('--v2', default='data/tap/v2')
    ap.add_argument('--v4', default='data/tap/v4')
    ap.add_argument('--questions', default='data/queries/questions.jsonl')
    ap.add_argument('--topics', default='data/queries/topics.json')
    ap.add_argument('--pilot-eval', default='data/tap/v4/eval_passages.json')
    ap.add_argument('--seed', default='tap-full')
    ap.add_argument('--heldout-topics', type=int, default=20, help='0: no held-out topics')
    ap.add_argument('--eval-per-topic', type=int, default=5)
    ap.add_argument('--shard', help='K/N: every N-th block of --batch passages')
    ap.add_argument('--batch', type=int, default=100, help='the BATCH of run_tap.sh')
    ap.add_argument('--expect', help='reference.json: compare the build with it')
    args = ap.parse_args(argv)
    pilot = Path(args.pilot_eval)
    info = build(Path(args.out), Path(args.corpus), Path(args.v2), Path(args.v4), Path(args.questions), Path(args.topics),
                 args.seed, args.heldout_topics, args.eval_per_topic, pilot if pilot.exists() else None,
                 parse_shard(args.shard), args.batch)
    print(json.dumps({k: info[k] for k in ('documents', 'all_documents', 'topics', 'topic_source', 'shard',
                                           'heldout_passages', 'eval_passages', 'order_sha1')}, indent=1))
    if args.expect:
        problems = check_reference(info, Path(args.expect))
        if problems:
            raise SystemExit('this build differs from the reference:\n  ' + '\n  '.join(problems))
        print(f'matches {args.expect}')
    print(f'-> {args.out}')


if __name__ == '__main__':
    sys.exit(main())
