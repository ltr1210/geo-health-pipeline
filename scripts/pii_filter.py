"""PII filter: replace private person names in forum (ugc) pages with [NAME] and count PII before and after.

  python -I scripts/pii_filter.py run --src data/corpus/v1 --out data/corpus/v1_pii
  python -I scripts/pii_filter.py score-audit data/corpus/v1_pii/audit_sample.csv

run
  - Reads every shard of --src and writes the same shards to --out. Only forum pages change; every other row is
    copied byte for byte. The source folder is never modified.
  - Names come from Microsoft Presidio (spaCy en_core_web_lg, entity PERSON). Inside a detected span each word is
    replaced unless it is in the allow list (topic names and aliases from data/queries/topics.json plus
    scripts/pii_allow_list.txt: drug, disease, role and site words that spaCy mistakes for people) or, in a span of
    several words, written in lower case. Adjacent name words become one [NAME]. Spans that are web addresses are
    left alone. Detection runs again on the replaced text, up to 3 rounds, because a replaced name can let the
    detector find another one.
  - E-mail addresses, phone numbers and @handles in forum pages were already masked when the corpus was built
    ([EMAIL], [PHONE], [USER]); they are counted here with the same patterns, not changed.
  - Writes manifest.json (so get_corpus.py verify and full_inputs.py --corpus accept the folder), pii_report.json,
    pii_report.md and audit_sample.csv (forum passages of the train split for a manual check).

score-audit
  - Reads audit_sample.csv after the columns wrong_replacements and missed_names are filled in, and prints the
    precision of the replacements and the share of private names left in the text.

Needs: pip install presidio-analyzer presidio-anonymizer && python -m spacy download en_core_web_lg
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import random
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKEN = '[NAME]'
ROUNDS = 3
WORD = re.compile(r'[a-z]+')
NAME_WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
GAP = re.compile(r'[ \t\-~]*')
INITIAL_GAP = re.compile(r'\.[ \t]*')
URL = re.compile(r'://|www\.|\.(?:com|org|net|gov|edu|co\.uk|html?|aspx?)\b', re.I)
# Same patterns as build_corpus.py
EMAIL = re.compile(r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b')
PHONE = re.compile(r'(?<!\d)(?:\+?\d{1,2}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)')
HANDLE = re.compile(r'(?<![\w@])@[A-Za-z0-9_]{3,20}\b')
CONTACT = {'email': EMAIL, 'phone': PHONE, 'handle': HANDLE}


def norm(word: str) -> str:
    # "crohns" and "crohn" match the same entry
    return word[:-1] if word.endswith('s') and len(word) > 4 else word


def load_allow_list(topics_path: Path, extra_path: Path) -> set[str]:
    allow = set()
    for t in json.loads(topics_path.read_text(encoding='utf-8')):
        for name in [t['name'], *t['aliases']]:
            allow |= {norm(w) for w in WORD.findall(name.lower()) if len(w) >= 4}
    for line in extra_path.read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip().lower()
        if line:
            allow.add(norm(line))
    return allow


def trim(text: str, start: int, end: int) -> tuple[int, int]:
    # spaCy spans can run past a line break or carry punctuation
    nl = text.find('\n', start, end)
    if nl != -1:
        end = nl
    while end > start and text[end - 1] in ' \t.,;:!?•~-–—"\'()[]*':
        end -= 1
    while start < end and text[start] in ' \t~"\'(•-*[':
        start += 1
    return start, end


def name_words(span: str, allow: set[str]) -> list[tuple[int, int]]:
    """Positions of the words of one detected span that get replaced."""
    words = list(NAME_WORD.finditer(span))
    out = []
    for m in words:
        w = m.group()
        parts = [norm(p) for p in WORD.findall(w.lower()) if len(p) >= 2]
        if parts and all(p in allow for p in parts):
            continue  # drug, disease, role or filler word
        if len(words) > 1 and w.islower():
            continue  # lowercase word inside a longer span is rarely part of a name
        end = m.end() - 2 if w.lower().endswith(("'s", "’s")) else m.end()  # keep the possessive
        out.append((m.start(), end))
    return out


def find_names(analyzer, text: str, allow: set[str]) -> list[tuple[int, int]]:
    """Character ranges of text to replace with [NAME]."""
    ranges = []
    for r in analyzer.analyze(text=text, language='en', entities=['PERSON']):
        s, e = trim(text, r.start, r.end)
        span = text[s:e]
        if e <= s or 'NAME' in span or URL.search(span):
            continue
        ranges += [(s + a, s + b) for a, b in name_words(span, allow)]
    # join overlapping ranges, names split only by spaces or hyphens, and initials ("E. V. Lucas")
    merged = []
    for s, e in sorted(set(ranges)):
        prev = merged[-1][1] if merged else None
        initial = prev is not None and prev >= 2 and not text[prev - 2].isalpha() and INITIAL_GAP.fullmatch(text[prev:s])
        if merged and (s <= prev or GAP.fullmatch(text[prev:s]) or initial):
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged


def replace(text: str, spans: list[tuple[int, int]]) -> str:
    for s, e in reversed(spans):
        text = text[:s] + TOKEN + text[e:]
    return text


def contacts(text: str) -> collections.Counter:
    return collections.Counter({k: len(p.findall(text)) for k, p in CONTACT.items()})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(args) -> None:
    src, out = Path(args.src), Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f'{out} is not empty; choose a new --out')
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((src / 'manifest.json').read_text(encoding='utf-8'))
    allow = load_allow_list(Path(args.topics), Path(args.allow_list))

    from presidio_analyzer import AnalyzerEngine
    analyzer = AnalyzerEngine()

    # stats[split][group] -> counters
    stats = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    audit_pool, shards, t0, done = [], [], time.time(), 0
    for shard in manifest['shards']:
        path = out / shard['file']
        with gzip.open(src / shard['file'], 'rb') as fin, open(path, 'wb') as raw, \
                gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=9) as fout:
            for line in fin:
                row = json.loads(line)
                meta = row['metadata']
                group = 'forum' if meta.get('group') == 'ugc' else 'other'
                st = stats[meta.get('split')][group]
                st['passages'] += 1
                for k, v in contacts(row['text']).items():
                    st[f'{k}_before'] += v
                    st[f'{k}_after'] += v
                if group == 'other':
                    fout.write(line)
                    continue
                before = find_names(analyzer, row['text'], allow)
                new_text, spans, replaced = row['text'], before, []
                for _ in range(ROUNDS):
                    if not spans:
                        break
                    replaced += [new_text[s:e] for s, e in spans]
                    new_text = replace(new_text, spans)
                    # a replaced name can change the context enough for another name to be found
                    spans = find_names(analyzer, new_text, allow)
                after = spans
                st['passages_with_name_before'] += bool(before)
                st['name_spans_before'] += len(before)
                st['names_replaced'] += len(replaced)
                st['passages_with_name_after'] += bool(after)
                st['name_spans_after'] += len(after)
                if replaced:
                    if meta.get('split') == 'train':
                        audit_pool.append((row['doc_id'], row['text'], new_text, replaced))
                    meta['pii_names_masked'] = len(replaced)
                    row['text'] = new_text
                    fout.write((json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8'))
                else:
                    if meta.get('split') == 'train':
                        audit_pool.append((row['doc_id'], row['text'], row['text'], []))
                    fout.write(line)
                done += 1
                if done % 1000 == 0:
                    print(f'{done:,} forum pages, {time.time() - t0:.0f} s', flush=True)
        shards.append({'file': shard['file'], 'rows': shard['rows'], 'bytes': path.stat().st_size,
                       'sha256': sha256(path)})
        print(f"wrote {shard['file']}", flush=True)

    rule = ('Forum (ugc) pages: words of person names found by Presidio (spaCy en_core_web_lg, PERSON) replaced '
            f'with {TOKEN}, except allow-list words (drugs, diseases, roles) and web addresses. Other pages unchanged.')
    summary = {k: {g: dict(c) for g, c in v.items()} for k, v in sorted(stats.items())}
    manifest.update(version=out.name, created_at=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                    derived_from={'version': manifest['version'],
                                  'shards': {s['file']: s['sha256'] for s in manifest['shards']}},
                    pii_filter={'rule': rule, 'allow_list_terms': len(allow), 'counts': summary},
                    shards=shards)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    if (src / 'cleaning_report.md').exists():
        shutil.copy2(src / 'cleaning_report.md', out / 'cleaning_report.md')
    report = {'source': str(src), 'output': str(out), 'rule': rule, 'allow_list_terms': len(allow),
              'seconds': round(time.time() - t0), 'counts': summary}
    (out / 'pii_report.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    (out / 'pii_report.md').write_text(report_md(report), encoding='utf-8')
    write_audit(out / 'audit_sample.csv', audit_pool, args.audit_n, args.seed)
    print(report_md(report))
    print(f'-> {out}')


def report_md(report: dict) -> str:
    lines = [f"# PII filter report", '', report['rule'], '',
             '| split | pages | passages | with a name: before → after | name spans: before → after | '
             'replaced | e-mail | phone | @handle |', '|---|---|---|---|---|---|---|---|---|']
    for split, groups in report['counts'].items():
        for group, c in sorted(groups.items()):
            n = c['passages']
            names = (f"{c.get('passages_with_name_before', 0):,} ({c.get('passages_with_name_before', 0) / n:.1%}) → "
                     f"{c.get('passages_with_name_after', 0):,} ({c.get('passages_with_name_after', 0) / n:.1%})"
                     if group == 'forum' else 'not filtered')
            spans = (f"{c.get('name_spans_before', 0):,} → {c.get('name_spans_after', 0):,}"
                     if group == 'forum' else '—')
            done = f"{c.get('names_replaced', 0):,}" if group == 'forum' else '—'
            lines.append(f"| {split} | {group} | {n:,} | {names} | {spans} | {done} | {c['email_before']:,} | "
                         f"{c['phone_before']:,} | {c['handle_before']:,} |")
    lines += ['', 'E-mail, phone and @handle counts use the patterns of build_corpus.py, which masked them in forum '
              'pages when the corpus was built; the counts are the same before and after this filter. '
              'The name counts come from the same detector that does the replacing, so the "after" column only '
              'shows what that detector still finds; audit_sample.csv is for an independent manual check.', '']
    return '\n'.join(lines)


def write_audit(path: Path, pool: list, n: int, seed: str) -> None:
    sample = random.Random(seed).sample(sorted(pool), min(n, len(pool)))
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['doc_id', 'n_replaced', 'replaced', 'wrong_replacements', 'missed_names', 'notes',
                    'filtered_text', 'original_text'])
        for doc_id, original, filtered, replaced in sample:
            w.writerow([doc_id, len(replaced), ' | '.join(replaced), '', '', '', filtered, original])


def score_audit(args) -> None:
    rows = list(csv.DictReader(open(args.csv, encoding='utf-8-sig')))
    blank = [r['doc_id'] for r in rows if not r['wrong_replacements'].strip() or not r['missed_names'].strip()]
    if blank:
        sys.exit(f'{len(blank)} rows still have empty wrong_replacements or missed_names, e.g. {blank[0]}')
    replaced = sum(int(r['n_replaced']) for r in rows)
    wrong = sum(int(r['wrong_replacements']) for r in rows)
    missed = sum(int(r['missed_names']) for r in rows)
    correct = replaced - wrong
    result = {'passages': len(rows), 'replaced': replaced, 'wrong_replacements': wrong, 'missed_names': missed,
              'precision': round(correct / replaced, 3) if replaced else None,
              'names_before': correct + missed,
              'residual_rate': round(missed / (correct + missed), 3) if correct + missed else None}
    out = Path(args.csv).with_name('audit_result.json')
    out.write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=1))
    print(f'-> {out}')


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--src', default='data/corpus/v1')
    r.add_argument('--out', default='data/corpus/v1_pii')
    r.add_argument('--topics', default='data/queries/topics.json')
    r.add_argument('--allow-list', default=str(HERE / 'pii_allow_list.txt'))
    r.add_argument('--audit-n', type=int, default=50)
    r.add_argument('--seed', default='pii-audit')
    s = sub.add_parser('score-audit')
    s.add_argument('csv')
    args = ap.parse_args(argv)
    run(args) if args.command == 'run' else score_audit(args)


if __name__ == '__main__':
    main()
