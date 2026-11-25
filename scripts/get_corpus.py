"""Get the shared passage corpus and turn it into pipeline inputs.

  verify   check every shard in --dir against manifest.json (size and sha256)
  fetch    download the corpus files from a GitHub release (gh CLI) or copy them from a folder, then verify
  export   write one JSONL of documents for a split (--test-data for Track 2, or --train-data)
  tap      Track 1 (TAP) inputs: N training passages per topic plus one question each

Examples:
  python -I scripts/get_corpus.py verify
  python -I scripts/get_corpus.py fetch --release corpus-v1          # private repo: needs `gh auth login`
  python -I scripts/get_corpus.py fetch --from ~/Downloads/corpus-v1  # files shared another way
  python -I scripts/get_corpus.py export --split test --out work/test.jsonl
  python -I scripts/get_corpus.py tap --per-topic 10 --out work/tap-v1
  geo-pipeline track1 --config configs/tap_qwen.json --train-data work/tap-v1/train.jsonl \
      --queries work/tap-v1/queries.jsonl --out outputs/tap-v1 --batch-size 100
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_DIR = Path('data/corpus/v1')
DEFAULT_QUESTIONS = Path('data/queries/questions.jsonl')
DEFAULT_REPO = 'ltr1210/geo-health-pipeline'
CORPUS_FILES = ('manifest.json', 'cleaning_report.md')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def manifest(directory: Path) -> dict:
    path = directory / 'manifest.json'
    if not path.exists():
        sys.exit(f'{path} not found: run `get_corpus.py fetch` first (see data/corpus/README.md)')
    return json.loads(path.read_text(encoding='utf-8'))


def verify(directory: Path, quiet: bool = False) -> bool:
    m, ok = manifest(directory), True
    for shard in m['shards']:
        path = directory / shard['file']
        if not path.exists():
            problem = 'missing'
        elif path.stat().st_size != shard['bytes']:
            problem = f"size {path.stat().st_size} != {shard['bytes']}"
        elif sha256(path) != shard['sha256']:
            problem = 'sha256 differs'
        else:
            problem = None
        ok &= problem is None
        if problem or not quiet:
            print(f"{'ok ' if problem is None else 'BAD'} {shard['file']} ({shard['rows']:,} rows){': ' + problem if problem else ''}")
    rows = sum(s['rows'] for s in m['shards'])
    print(f"{m['name']} {m['version']}: {rows:,} passages in {len(m['shards'])} shards — {'verified' if ok else 'NOT verified'}")
    return ok


def rows(directory: Path):
    for shard in manifest(directory)['shards']:
        with gzip.open(directory / shard['file'], 'rt', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def fetch(args) -> None:
    directory = Path(args.dir)
    directory.mkdir(parents=True, exist_ok=True)
    if args.source_dir:
        source = Path(args.source_dir).expanduser()
        names = list(CORPUS_FILES) + [s['file'] for s in json.loads((source / 'manifest.json').read_text())['shards']]
        for name in names:
            if (source / name).exists():
                shutil.copy2(source / name, directory / name)
    else:
        if shutil.which('gh') is None:
            sys.exit('fetch --release needs the GitHub CLI (https://cli.github.com) signed in with access to the repo; '
                     'or get the files another way and use fetch --from <folder>')
        cmd = ['gh', 'release', 'download', args.release, '-R', args.repo, '-D', str(directory), '--clobber',
               '-p', 'passages-*.jsonl.gz', '-p', 'manifest.json', '-p', 'cleaning_report.md']
        print('$', ' '.join(cmd), flush=True)
        if subprocess.run(cmd).returncode != 0:
            sys.exit('download failed')
    if not verify(directory, quiet=True):
        sys.exit(1)


def export(args) -> None:
    topics = set(args.topics.split(',')) if args.topics else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, 'w', encoding='utf-8') as f:
        for row in rows(Path(args.dir)):
            meta = row['metadata']
            if args.split != 'all' and meta['split'] != args.split:
                continue
            if topics and meta.get('topic') not in topics:
                continue
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            n += 1
    print(f'wrote {n:,} documents ({args.split}) -> {out}')


def _order(seed: str, key: str) -> bytes:
    return hashlib.sha1(f'{seed}\x00{key}'.encode('utf-8')).digest()


def pick_documents(candidates: list[dict], n: int, seed: str) -> list[dict]:
    """Up to n passages, one host at a time so no host dominates a topic; title matches first."""
    by_host = collections.defaultdict(list)
    for row in sorted(candidates, key=lambda r: (r['metadata']['topic_match'] != 'title', _order(seed, r['doc_id']))):
        by_host[row['metadata'].get('registered_domain') or row['metadata'].get('host')].append(row)
    hosts = sorted(by_host, key=lambda h: (by_host[h][0]['metadata']['topic_match'] != 'title', _order(seed, h)))
    picked = []
    while len(picked) < n and hosts:
        for host in list(hosts):
            if len(picked) == n:
                break
            picked.append(by_host[host].pop(0))
            if not by_host[host]:
                hosts.remove(host)
    return picked


def assign_questions(docs: list[dict], questions: list[dict], rule: str) -> list[tuple[dict, dict, float]]:
    """One question per passage. BM25 (over this topic's passages) ranks a topic's questions for each passage;
    'balanced' then caps each intent at ceil(passages / questions) so the intents are used evenly, 'best'
    takes the top question."""
    from geo_pipeline.retrieval import BM25Index
    from geo_pipeline.types import Document
    index = BM25Index([Document(r['doc_id'], r['title'], r['text']) for r in docs])
    score = collections.defaultdict(dict)
    for q in questions:
        for hit in index.search(q['question'], len(docs)):
            score[hit.doc.doc_id][q['query_id']] = hit.score
    cap = math.ceil(len(docs) / len(questions)) if rule == 'balanced' else len(docs)
    used, result = collections.Counter(), []
    for row in docs:
        ranked = sorted(questions, key=lambda q: (-score[row['doc_id']].get(q['query_id'], 0.0), q['query_id']))
        choice = next((q for q in ranked if used[q['intent']] < cap), ranked[0])
        used[choice['intent']] += 1
        result.append((row, choice, score[row['doc_id']].get(choice['query_id'], 0.0)))
    return result


def tap(args) -> None:
    directory, out = Path(args.dir), Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f'{out} is not empty; choose a new directory')
    questions = collections.defaultdict(list)
    for line in Path(args.questions).read_text(encoding='utf-8').split('\n'):
        if line.strip():
            q = json.loads(line)
            questions[q['topic_id']].append(q)
    wanted = set(args.topics.split(',')) if args.topics else set(questions)
    excluded = set()
    for path in map(Path, args.exclude):
        path = path / 'train.jsonl' if path.is_dir() else path
        excluded |= {json.loads(l)['doc_id'] for l in path.read_text(encoding='utf-8').split('\n') if l.strip()}
    candidates = collections.defaultdict(list)
    for row in rows(directory):
        meta = row['metadata']
        if row['doc_id'] in excluded:
            continue
        if meta['split'] == 'train' and meta['topic_match'] in ('title', 'url') and meta['topic'] in wanted:
            candidates[meta['topic']].append(row)
    out.mkdir(parents=True)
    selection, short = {}, {}
    with open(out / 'train.jsonl', 'w', encoding='utf-8') as docs_f, open(out / 'queries.jsonl', 'w', encoding='utf-8') as q_f:
        for topic in sorted(wanted):
            if not questions.get(topic):
                continue
            picked = pick_documents(candidates.get(topic, []), args.per_topic, args.seed)
            if len(picked) < args.per_topic:
                short[topic] = len(picked)
            for row, q, s in assign_questions(picked, questions[topic], args.query_rule) if picked else []:
                docs_f.write(json.dumps(row, ensure_ascii=False) + '\n')
                q_f.write(json.dumps({'doc_id': row['doc_id'], 'query': q['question'], 'query_id': q['query_id'],
                                      'topic_id': topic, 'intent': q['intent'], 'bm25': round(s, 4)},
                                     ensure_ascii=False) + '\n')
            selection[topic] = len(picked)
    info = {'corpus': manifest(directory)['version'], 'per_topic': args.per_topic, 'query_rule': args.query_rule,
            'seed': args.seed, 'excluded_from': args.exclude, 'documents': sum(selection.values()), 'topics': selection,
            'topics_below_per_topic': short,
            'rule': 'train split, topic from title or URL; hosts in rotation, title matches first; '
                    'one question per passage ranked by BM25 within the topic'}
    (out / 'selection.json').write_text(json.dumps(info, indent=1) + '\n', encoding='utf-8')
    print(f"wrote {info['documents']:,} passages and queries for {len(selection)} topics -> {out}"
          + (f'; {len(short)} topics had fewer than {args.per_topic} candidates' if short else ''))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('verify'); p.add_argument('--dir', default=str(DEFAULT_DIR))
    p = sub.add_parser('fetch'); p.add_argument('--dir', default=str(DEFAULT_DIR))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--release', help='GitHub release tag that holds the corpus files, e.g. corpus-v1')
    g.add_argument('--from', dest='source_dir', help='folder that already holds manifest.json and the shards')
    p.add_argument('--repo', default=DEFAULT_REPO)
    p = sub.add_parser('export'); p.add_argument('--dir', default=str(DEFAULT_DIR))
    p.add_argument('--split', choices=('train', 'test', 'all'), required=True)
    p.add_argument('--topics', help='comma-separated topic IDs, e.g. T001,T023')
    p.add_argument('--out', required=True)
    p = sub.add_parser('tap'); p.add_argument('--dir', default=str(DEFAULT_DIR))
    p.add_argument('--out', required=True)
    p.add_argument('--per-topic', type=int, default=10)
    p.add_argument('--topics', help='comma-separated topic IDs (default: all 100)')
    p.add_argument('--questions', default=str(DEFAULT_QUESTIONS))
    p.add_argument('--query-rule', choices=('balanced', 'best'), default='balanced')
    p.add_argument('--seed', default='tap-v1')
    p.add_argument('--exclude', action='append', default=[],
                   help='train.jsonl (or its directory) whose passages must not be picked again; repeatable')
    args = ap.parse_args(argv)
    if args.command == 'verify':
        sys.exit(0 if verify(Path(args.dir)) else 1)
    {'fetch': fetch, 'export': export, 'tap': tap}[args.command](args)


if __name__ == '__main__':
    main()
