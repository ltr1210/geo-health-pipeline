"""Clean the crawl export (docs.jsonl) into the shared passage corpus, data/corpus/<version>/.

Run by the data owner on the machine that holds the crawl. Teammates do not need it; they use
scripts/get_corpus.py to fetch, verify and export the result.

Steps (each step's counts go into manifest.json and cleaning_report.md):
  1. Read every input file; keep one row per doc_id (the later row wins: a live copy over an archive copy).
  2. Drop pages that are not articles: sign-in, search-result and error titles, bot or JavaScript walls,
     staff profile pages.
  3. Assign topics from topics.json using only aliases that belong to one topic, plus each topic's own name
     (a title match beats a URL match beats a mention in the first 500 words). Shared aliases such as
     "Blood Pressure" (both T031 and T039) are ignored. Drop pages that mention none of the topics in the
     title, URL or first 500 words, unless --keep-off-topic.
  4. Remove boilerplate lines: a short line found on at least 20% of one host's pages (hosts with 30 or more
     pages). List items ("- fatigue") are never removed: on symptom pages they are content. A page that this
     leaves under --min-words words is dropped (pages that were short to begin with stay).
  5. Drop exact duplicates (same normalised text). The copy kept comes from the most authoritative group,
     then has the shortest URL.
  6. Cut each document to the pipeline's passage: title + first ~500 words (textutils.to_passage).
  7. Drop near-duplicate passages (MinHash over word 5-grams, estimated Jaccard >= 0.9), same keep rule.
  8. Mask e-mail addresses, phone numbers and @handles in forum (ugc) pages (--ugc exclude drops them).
  9. Split: of each topic's pages whose topic comes from the title or URL, a deterministic --train-fraction
     (at least --min-train-per-topic, at most half) goes to 'train' (Track 1 pool); everything else is 'test'
     (Track 2). Near duplicates are already gone, so no passage has a twin in the other split.
 10. Write gzip JSONL shards in the pipeline's document schema, manifest.json (sha256 per shard) and
     cleaning_report.md.

Usage:
  python -I scripts/build_corpus.py --docs ../pipeline/data/docs/docs.jsonl \
      --docs ../pipeline/data/docs/medlineplus_xml_docs.jsonl --topics ../pipeline/data/topics/topics.json \
      --out data/corpus/v1
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

from geo_pipeline.textutils import to_passage
from geo_pipeline.types import Document

GROUP_RANK = {'gov': 0, 'seed': 1, 'academic_nonprofit': 2, 'medlineplus_linked': 3,
              'commercial_publisher': 4, 'supplement_wellness': 5, 'ugc': 6}
NOT_ARTICLE_TITLE = re.compile(
    r'(page not found|^404\b|\b404 (error|not found)|access denied|^(403 )?forbidden$|just a moment|'
    r'attention required|^(sign|log) ?in\b|\b(sign|log) ?in to\b|create account|\bsearch results\b|'
    r'\[majr|\[mh\]|^archives?$|^tag:|^category:|page \d+ of \d+)', re.I)
WALL_TEXT = re.compile(r'(enable javascript|javascript is disabled|please enable cookies|are you a robot|'
                       r'verify you are human|access to this page has been denied)', re.I)
PROFILE_TITLE = re.compile(r'^[A-Z][\w.\'\- ]{2,60},\s*(MD|DO|PhD|DNP|NP|PA-C|MBBS|RN)\b')
EMAIL = re.compile(r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b')
PHONE = re.compile(r'(?<!\d)(?:\+?\d{1,2}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)')
HANDLE = re.compile(r'(?<![\w@])@[A-Za-z0-9_]{3,20}\b')
WORDS = re.compile(r'\w+')
LIST_ITEM = re.compile(r'^([-*\u2022\u00b7\u25aa]|\d+[.)])\s*')
KEEP_FIELDS = ('url', 'host', 'registered_domain', 'group', 'source', 'date', 'author', 'fetched_at')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def keep_rank(row: dict) -> tuple:
    """Lower is kept: authoritative group, then the shortest URL, then doc_id."""
    return GROUP_RANK.get(row.get('group'), 9), len(row.get('url') or ''), row['doc_id']


# ---------------------------------------------------------------- topics
class TopicMatcher:
    """Topic aliases that belong to exactly one topic, plus every topic's own name."""

    def __init__(self, topics: list[dict]):
        self.names = {t['topic_id']: t['name'] for t in topics}
        owners = collections.defaultdict(set)
        for t in topics:
            for alias in t.get('aliases', []) + [t['name']]:
                owners[alias.lower()].add(t['topic_id'])
        own_name = {t['name'].lower(): t['topic_id'] for t in topics}
        self.dropped = sorted(a for a, ids in owners.items() if len(ids) > 1 and a not in own_name)
        patterns = []
        for alias, ids in owners.items():
            if alias in own_name:
                tid = own_name[alias]
            elif len(ids) == 1:
                tid = next(iter(ids))
            else:
                continue
            patterns.append((alias, tid))
        patterns.sort(key=lambda p: -len(p[0]))  # longest alias first, so "type 2 diabetes" beats "diabetes"
        self.alias_topic = dict(patterns)
        self.regex = re.compile(r'(?<!\w)(' + '|'.join(re.escape(a) for a, _ in patterns) + r')(?!\w)', re.I)
        slug_owner = collections.defaultdict(set)
        for alias, tid in patterns:
            slug_owner[re.sub(r'[^a-z0-9]+', '-', alias).strip('-')].add(tid)
        self.slugs = {s: next(iter(ids)) for s, ids in slug_owner.items() if len(ids) == 1 and len(s) >= 4}
        self.slug_regex = re.compile(r'(?<![a-z0-9])(' + '|'.join(re.escape(s) for s in sorted(self.slugs, key=len, reverse=True))
                                     + r')(?![a-z0-9])')

    def hits(self, text: str) -> collections.Counter:
        found = collections.Counter()
        for m in self.regex.finditer(text):
            found[self.alias_topic[m.group(1).lower()]] += 1
        return found

    def assign(self, title: str, url: str, head: str) -> dict:
        in_title, in_head = self.hits(title), self.hits(head)
        path = url.split('://', 1)[-1].lower()
        in_url = collections.Counter(self.slugs[m.group(1)] for m in self.slug_regex.finditer(path.split('/', 1)[-1]))
        for source, counts in (('title', in_title), ('url', in_url)):
            if counts:
                topic = max(counts, key=lambda t: (counts[t], in_head[t], -int(t[1:])))
                break
        else:
            source, topic = ('text', max(in_head, key=lambda t: (in_head[t], -int(t[1:])))) if in_head else (None, None)
        topics = sorted(set(in_title) | set(in_url) | set(in_head))
        return {'topic': topic, 'topic_match': source, 'topics': topics}


# ---------------------------------------------------------------- near duplicates
class MinHasher:
    def __init__(self, perms: int = 64, seed: int = 13):
        import numpy as np
        self.np = np
        self.p = np.uint64((1 << 31) - 1)
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, int(self.p), perms, dtype=np.uint64)
        self.b = rng.integers(0, int(self.p), perms, dtype=np.uint64)

    def signature(self, text: str):
        np = self.np
        words = WORDS.findall(text.lower())
        grams = {' '.join(words[i:i + 5]) for i in range(max(1, len(words) - 4))} or {''}
        x = np.fromiter((zlib.crc32(g.encode('utf-8')) for g in grams), dtype=np.uint64, count=len(grams))
        return ((np.outer(self.a, x) + self.b[:, None]) % self.p).min(axis=1)


def near_duplicate_clusters(signatures, threshold: float, bands: int = 16) -> list[int]:
    """Union-find parent index per item; items whose MinHash signatures agree on >= threshold are merged."""
    n, rows = len(signatures), len(signatures[0]) // bands if signatures else 0
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for band in range(bands):
        buckets = collections.defaultdict(list)
        for i, sig in enumerate(signatures):
            buckets[sig[band * rows:(band + 1) * rows].tobytes()].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            for j, a in enumerate(members[:500]):
                for b in members[j + 1:500]:
                    if find(a) != find(b) and (signatures[a] == signatures[b]).mean() >= threshold:
                        parent[find(b)] = find(a)
    return [find(i) for i in range(n)]


# ---------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--docs', action='append', required=True, help='crawl export JSONL (repeatable)')
    ap.add_argument('--topics', required=True, help='topics.json from the data layer')
    ap.add_argument('--out', required=True)
    ap.add_argument('--version', default=None, help='defaults to the output directory name')
    ap.add_argument('--passage-words', type=int, default=500)
    ap.add_argument('--train-fraction', type=float, default=0.2)
    ap.add_argument('--min-train-per-topic', type=int, default=10,
                    help='thin topics still get this many train passages, but never more than half of their pages')
    ap.add_argument('--near-dup', type=float, default=0.9, help='MinHash Jaccard threshold for near duplicates')
    ap.add_argument('--ugc', choices=('mask', 'exclude'), default='mask')
    ap.add_argument('--keep-off-topic', action='store_true')
    ap.add_argument('--min-words', type=int, default=150,
                    help='drop a page that boilerplate removal shortened below this many words')
    ap.add_argument('--shard-mb', type=float, default=45.0, help='compressed size per shard (GitHub warns at 50 MB)')
    ap.add_argument('--seed', default='geo-health-v1')
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f'{out} is not empty; choose a new version directory')
    started = time.time()
    steps = collections.OrderedDict()
    say = lambda msg: print(f'[{time.time() - started:7.1f}s] {msg}', flush=True)

    # 1. read
    rows, inputs = {}, []
    for path in map(Path, args.docs):
        n = 0
        with open(path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows.pop(r['doc_id'], None)
                    rows[r['doc_id']] = r
                    n += 1
        inputs.append({'file': path.name, 'rows': n, 'sha256': sha256_file(path)})
    total_in = sum(i['rows'] for i in inputs)
    steps['read'] = {'rows': total_in, 'unique_doc_ids': len(rows), 'duplicate_doc_id_rows': total_in - len(rows)}
    say(f'read {total_in} rows, {len(rows)} unique doc_ids')
    docs = list(rows.values())
    del rows

    # 2. not articles
    reasons = collections.Counter()
    kept = []
    for r in docs:
        title, text = r.get('title') or '', r.get('text') or ''
        if NOT_ARTICLE_TITLE.search(title):
            reasons['title: sign-in, search, error or listing page'] += 1
        elif WALL_TEXT.search(text[:2000]):
            reasons['bot or JavaScript wall'] += 1
        elif (r.get('host') or '').startswith('profiles.') or PROFILE_TITLE.search(title):
            reasons['staff profile page'] += 1
        elif args.ugc == 'exclude' and r.get('group') == 'ugc':
            reasons['forum page (--ugc exclude)'] += 1
        else:
            kept.append(r)
    steps['not_articles'] = {'removed': sum(reasons.values()), 'by_reason': dict(reasons), 'kept': len(kept)}
    docs = kept
    say(f'dropped {sum(reasons.values())} non-article pages')

    # 3. topics
    topics = json.loads(Path(args.topics).read_text(encoding='utf-8'))
    matcher = TopicMatcher(topics)
    off_topic = 0
    kept = []
    for r in docs:
        head = ' '.join((r.get('text') or '').split()[:500])
        r['_topic'] = matcher.assign(r.get('title') or '', r.get('url') or '', head)
        if r['_topic']['topic'] is None and not args.keep_off_topic and r.get('source') != 'medlineplus_xml':
            off_topic += 1
            continue
        kept.append(r)
    match = collections.Counter(r['_topic']['topic_match'] for r in kept)
    steps['topics'] = {'shared_aliases_ignored': matcher.dropped, 'off_topic_removed': off_topic,
                       'kept': len(kept), 'topic_from': dict(match)}
    docs = kept
    say(f'dropped {off_topic} pages without any topic; topic from {dict(match)}')

    # 4. boilerplate lines
    host_docs = collections.Counter(r.get('host') for r in docs)
    host_lines = collections.defaultdict(collections.Counter)
    for r in docs:
        seen = {ln.strip() for ln in (r.get('text') or '').split('\n') if 0 < len(ln.strip()) < 150}
        for ln in seen:
            if not LIST_ITEM.match(ln):
                host_lines[r.get('host')][ln] += 1
    boiler = {h: {ln for ln, c in cnt.items() if c >= max(6, 0.2 * host_docs[h])}
              for h, cnt in host_lines.items() if host_docs[h] >= 30}
    examples = {h: sorted(lines, key=lambda ln: -host_lines[h][ln])[:6]
                for h, lines in sorted(boiler.items(), key=lambda x: -len(x[1]))[:25] if lines}
    del host_lines
    removed_lines, too_short, title_lines, kept = 0, 0, 0, []
    for r in docs:
        drop = boiler.get(r.get('host'), set())
        lines = (r.get('text') or '').split('\n')
        clean = [ln for ln in lines if ln.strip() not in drop]
        removed_lines += len(lines) - len(clean)
        first = next((i for i, ln in enumerate(clean) if ln.strip()), None)
        if first is not None and clean[first].strip().lower() == (r.get('title') or '').strip().lower():
            del clean[first]  # the extracted text often repeats the title, which the pipeline prepends anyway
            title_lines += 1
        text = re.sub(r'\n{3,}', '\n\n', '\n'.join(clean)).strip()
        # Only pages that boilerplate removal shortened; short originals (e.g. MedlinePlus summaries) stay.
        if len(clean) < len(lines) and len(text.split()) < args.min_words:
            too_short += 1
            continue
        r['text'] = text
        kept.append(r)
    steps['boilerplate'] = {'hosts_with_boilerplate': sum(1 for v in boiler.values() if v),
                            'lines_removed': removed_lines,
                            'repeated_title_lines_removed': title_lines,
                            'too_short_after_removal': too_short, 'kept': len(kept),
                            'examples_by_host': examples}
    docs = kept
    say(f'removed {removed_lines} boilerplate lines; {too_short} pages became too short')

    # 5. exact duplicates
    by_text = collections.defaultdict(list)
    for r in docs:
        by_text[hashlib.sha1(' '.join(WORDS.findall(r['text'].lower())).encode('utf-8')).hexdigest()].append(r)
    docs = [min(group, key=keep_rank) for group in by_text.values()]
    steps['exact_duplicates'] = {'removed': sum(len(g) - 1 for g in by_text.values()), 'kept': len(docs)}
    del by_text
    say(f"dropped {steps['exact_duplicates']['removed']} exact duplicates")

    # 6. passages
    for r in docs:
        passage = to_passage(Document(r['doc_id'], r.get('title') or '', r['text'], {}), args.passage_words)
        r['_passage'], r['text'] = passage.metadata['passage'], passage.text
    say('cut passages')

    # 7. near duplicates
    hasher = MinHasher()
    signatures = [hasher.signature((r.get('title') or '') + ' ' + r['text']) for r in docs]
    roots = near_duplicate_clusters(signatures, args.near_dup)
    clusters = collections.defaultdict(list)
    for r, root in zip(docs, roots):
        clusters[root].append(r)
    kept = []
    for members in clusters.values():
        best = min(members, key=keep_rank)
        best['_cluster'] = (min(m['doc_id'] for m in members), len(members) - 1)
        kept.append(best)
    steps['near_duplicates'] = {'threshold': args.near_dup, 'removed': len(docs) - len(kept), 'kept': len(kept),
                                'clusters_with_copies': sum(1 for m in clusters.values() if len(m) > 1)}
    docs = kept
    del signatures, clusters
    say(f"dropped {steps['near_duplicates']['removed']} near duplicates")

    # 8. forum privacy
    masked_docs = masked = 0
    for r in docs:
        if r.get('group') != 'ugc':
            continue
        n = 0
        for rx, token in ((EMAIL, '[EMAIL]'), (PHONE, '[PHONE]'), (HANDLE, '[USER]')):
            r['text'], k1 = rx.subn(token, r['text'])
            r['title'], k2 = rx.subn(token, r.get('title') or '')
            n += k1 + k2
        r['_masked'] = n
        masked += n
        masked_docs += bool(n)
    steps['ugc_privacy'] = {'mode': args.ugc, 'pages_masked': masked_docs, 'strings_masked': masked}

    # 9. split
    by_topic = collections.defaultdict(list)
    for r in docs:
        r['_split'] = 'test'
        if r['_topic']['topic_match'] in ('title', 'url'):
            by_topic[r['_topic']['topic']].append(r)
    for members in by_topic.values():
        members.sort(key=lambda r: hashlib.sha1(f"{args.seed}\x00{r['doc_id']}".encode('utf-8')).digest())
        n = len(members)
        for r in members[:max(math.ceil(args.train_fraction * n), min(args.min_train_per_topic, n // 2))]:
            r['_split'] = 'train'
    split_counts = collections.Counter(r['_split'] for r in docs)
    steps['split'] = {'train_fraction_of_title_or_url_topics': args.train_fraction,
                      'min_train_per_topic': args.min_train_per_topic, **split_counts}

    # 10. write
    out.mkdir(parents=True)
    order = sorted(docs, key=lambda r: (r['_split'], r['_topic']['topic'] or 'T999', r['doc_id']))
    shards, limit = [], int(args.shard_mb * 1e6)
    raw = gz = None
    per_topic = collections.defaultdict(collections.Counter)
    groups = collections.Counter()

    def close():
        gz.close(), raw.close()
        path = out / shards[-1]['file']
        shards[-1].update(bytes=path.stat().st_size, sha256=sha256_file(path))

    for r in order:
        if gz is None or raw.tell() >= limit:
            if gz is not None:
                close()
            name = f'passages-{len(shards):03d}.jsonl.gz'
            raw = open(out / name, 'wb')
            gz = gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=9)
            shards.append({'file': name, 'rows': 0})
        meta = {k: r.get(k) for k in KEEP_FIELDS}
        meta.update(r['_topic'], split=r['_split'], passage=r['_passage'], near_duplicates=r['_cluster'][1])
        if '_masked' in r:
            meta['pii_masked'] = r['_masked']
        row = {'doc_id': r['doc_id'], 'title': r.get('title') or '', 'text': r['text'], 'metadata': meta}
        gz.write((json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8'))
        shards[-1]['rows'] += 1
        per_topic[r['_topic']['topic'] or 'none'][r['_split']] += 1
        groups[r.get('group')] += 1
    if gz is not None:
        close()
    manifest = {
        'name': 'geo-health-passages', 'version': args.version or out.name,
        'created_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'documents': len(docs), 'inputs': inputs,
        'parameters': {k: v for k, v in vars(args).items() if k not in ('docs', 'out', 'topics')},
        'steps': steps, 'groups': dict(groups),
        'topics': {tid: {'name': matcher.names.get(tid, 'no topic'), **dict(c)} for tid, c in sorted(per_topic.items())},
        'shards': shards,
        'schema': {'doc_id': 'sha1 of the URL', 'title': 'page title', 'text': 'passage: first ~500 words, cleaned',
                   'metadata': 'url, host, registered_domain, group, source, date, author, fetched_at, topic, '
                               'topic_match (title|url|text), topics, split (train|test), passage, '
                               'near_duplicates, pii_masked (forum pages)'},
        'use': 'Course research only (CMU 14-713). Third-party text: keep the repository private; do not redistribute.',
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    write_report(out, manifest)
    say(f"wrote {len(docs)} passages in {len(shards)} shards ({sum(s['bytes'] for s in shards) / 1e6:.1f} MB)")


def write_report(out: Path, m: dict) -> None:
    s = m['steps']
    lines = [f"# Corpus {m['version']} — cleaning report", '',
             f"{m['documents']:,} passages from {s['read']['rows']:,} crawled pages "
             f"({', '.join(i['file'] for i in m['inputs'])}). Created {m['created_at']}.", '',
             '| step | removed | kept |', '|---|---|---|',
             f"| one row per doc_id | {s['read']['duplicate_doc_id_rows']:,} | {s['read']['unique_doc_ids']:,} |",
             f"| not articles | {s['not_articles']['removed']:,} | {s['not_articles']['kept']:,} |",
             f"| no topic in title, URL or first 500 words | {s['topics']['off_topic_removed']:,} | {s['topics']['kept']:,} |",
             f"| too short after boilerplate removal | {s['boilerplate']['too_short_after_removal']:,} | {s['boilerplate']['kept']:,} |",
             f"| exact duplicates | {s['exact_duplicates']['removed']:,} | {s['exact_duplicates']['kept']:,} |",
             f"| near duplicates (Jaccard >= {s['near_duplicates']['threshold']}) | {s['near_duplicates']['removed']:,} | {s['near_duplicates']['kept']:,} |",
             '', f"Not articles: {s['not_articles']['by_reason']}.", '',
             f"Topic source of kept passages: {s['topics']['topic_from']}. Shared aliases ignored: "
             f"{', '.join(s['topics']['shared_aliases_ignored'])}.", '',
             f"Boilerplate: {s['boilerplate']['lines_removed']:,} template lines removed on "
             f"{s['boilerplate']['hosts_with_boilerplate']} hosts (examples per host in manifest.json).", '',
             f"Forum pages: {s['ugc_privacy']['pages_masked']:,} pages had {s['ugc_privacy']['strings_masked']:,} "
             "e-mail addresses, phone numbers or @handles masked. Forum posts are personal health accounts; "
             "the masking does not remove names written in prose.", '',
             f"Split: train {s['split'].get('train', 0):,} (Track 1 pool, topic from title or URL), "
             f"test {s['split'].get('test', 0):,} (Track 2 corpus).", '',
             '| group | passages |', '|---|---|'] + [f'| {g} | {n:,} |' for g, n in sorted(m['groups'].items(), key=lambda x: -x[1])]
    lines += ['', '| topic | name | train | test |', '|---|---|---|---|']
    lines += [f"| {t} | {v['name']} | {v.get('train', 0):,} | {v.get('test', 0):,} |" for t, v in m['topics'].items()]
    lines += ['', m['use'], '']
    (out / 'cleaning_report.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
