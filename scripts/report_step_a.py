"""Report on a step A Track 1 output (geo_skills/step_a_skills.md section 8 acceptance numbers).

  python -I scripts/report_step_a.py outputs/step-a-pilot20     # also writes step_a_report.md there

Works on a plain output directory or one with batch_NN/ subdirectories.
"""
from __future__ import annotations

import collections
import statistics
import sys
from pathlib import Path

from geo_pipeline.io import read_jsonl

PASS_BAR, X2_BAR, PHI_BAR = 0.70, 0.30, 12


def load(out: Path):
    dirs = sorted(p for p in out.glob('batch_*') if p.is_dir()) or [out]
    progress, candidates = [], []
    for d in dirs:
        if (d / 'track1_progress.jsonl').exists():
            progress += read_jsonl(d / 'track1_progress.jsonl')
            candidates += read_jsonl(d / 'track1_candidates.jsonl')
    return progress, candidates


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def fmt(x, digits=3):
    return '—' if x is None else (f'{x:.{digits}f}' if isinstance(x, float) else str(x))


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.exit(__doc__)
    out = Path(argv[0])
    progress, candidates = load(out)
    docs = [r for r in progress if 'pair' in r]
    if not docs:
        sys.exit(f'{out} has no step A decisions')
    lines = [f'# Step A report: {out}', '']
    pairs = sum(bool(r['pair']) for r in docs)
    seconds, calls = mean([r['seconds'] for r in docs]), mean([r['phi_calls'] for r in docs])
    with_chosen = [r for r in docs if r.get('chosen')]
    x2_rate = mean([float(bool(r['x2_beats_chosen'])) for r in with_chosen])
    lines += ['| measure | value | section 8 bar |', '|---|---|---|',
              f'| documents | {len(docs)} | |',
              f'| pairs | {pairs} ({pairs / len(docs):.0%}) | |',
              f'| no-pair reasons | {dict(collections.Counter(r["reason"] for r in docs if not r["pair"]))} | |',
              f'| Phi calls per document | {fmt(calls, 1)} | <= {PHI_BAR} {"ok" if calls is not None and calls <= PHI_BAR else "OVER"} |',
              f'| seconds per document | {fmt(seconds, 1)} (1,000 documents ~ {fmt(seconds * 1000 / 3600 if seconds else None, 1)} h) | recorded |',
              f'| X2 beats chosen | {fmt(x2_rate)} of {len(with_chosen)} documents with a chosen | <= {X2_BAR} {"ok" if x2_rate is None or x2_rate <= X2_BAR else "TIGHTEN"} |',
              '']
    gain = lambda k: mean([r[f'{k}_score'] - r['x0_score'] for r in docs if r.get(f'{k}_score') is not None and r.get('x0_score') is not None])
    lines += ['| score (Qwen log-odds) | mean | mean gain over X0 |', '|---|---|---|']
    for k in ('x0', 'x1', 'x2', 'chosen', 'rejected'):
        lines.append(f"| {k} | {fmt(mean([r.get(f'{k}_score') for r in docs]))} | {fmt(gain(k)) if k != 'x0' else ''} |")
    lines.append('')
    cands = [r for r in candidates if r.get('kind') in ('skill', 'x1') and r.get('checks')]
    per_skill = collections.defaultdict(list)
    for r in cands:
        per_skill[r['strategy']].append(r)
    applies = collections.Counter(r['strategy'] for r in candidates if r.get('kind') == 'skill')
    lines += ['| skill | applied | passed all checks | pass rate | chosen | most failed checks |', '|---|---|---|---|---|---|']
    for skill, rows in sorted(per_skill.items(), key=lambda x: x[0]):
        passed = sum(all(r['checks'].values()) for r in rows)
        fails = collections.Counter(k for r in rows for k, ok in r['checks'].items() if not ok)
        rate = passed / len(rows)
        tag = '' if skill == 'neutral_paraphrase' else ('ok' if rate >= PASS_BAR else 'BELOW')
        lines.append(f"| {skill} | {len(rows)}/{applies.get(skill, len(rows))} | {passed} | {rate:.0%} {tag} | "
                     f"{sum(bool(r.get('chosen')) for r in rows)} | {', '.join(f'{k} {v}' for k, v in fails.most_common(3))} |")
    lines.append('')
    per_check = collections.defaultdict(lambda: [0, 0])
    for r in (r for r in cands if r['kind'] == 'skill'):   # X1 is a control: its checks are not acceptance numbers
        for k, ok in r['checks'].items():
            per_check[k][0] += bool(ok)
            per_check[k][1] += 1
    lines += ['| check (skill candidates) | pass rate | runs |', '|---|---|---|']
    lines += [f'| {k} | {v[0] / v[1]:.0%} {"" if v[0] / v[1] >= PASS_BAR else "BELOW"} | {v[1]} |'
              for k, v in sorted(per_check.items())]
    lines.append('')
    by_doc = collections.defaultdict(list)
    for r in candidates:
        if r.get('kind') in ('skill', 'x1', 'x2') and 'sentence' in r:
            by_doc[r['source_doc_id']].append(r)
    lines += ['## Documents', '']
    for r in docs:
        rows = by_doc.get(r['doc_id'], [])
        query = (f"[topic] {rows[0]['topic']}" if rows[0].get('topic') else rows[0]['query']) if rows else ''
        lines.append(f"**{r['doc_id'][:12]}** ({r.get('topic_id')}, {r.get('query_id')}) {query}")
        lines.append(f"- X0 {fmt(r.get('x0_score'), 2)} (BM25 #{r.get('x0_bm25_rank')}), X1 {fmt(r.get('x1_score'), 2)}, "
                     f"X2 {fmt(r.get('x2_score'), 2)}; {'pair' if r['pair'] else 'no pair: ' + str(r['reason'])}; "
                     f"{r['phi_calls']} Phi calls, {r['seconds']}s")
        for c in sorted(rows, key=lambda c: -(c.get('score') or -1e9)):
            mark = 'CHOSEN ' if c.get('chosen') else ('REJECTED ' if c.get('rejected') else '')
            failed = [k for k, ok in (c.get('checks') or {}).items() if not ok]
            lines.append(f"  - {mark}{c['strategy']} {fmt(c.get('score'), 2)} BM25 #{c.get('bm25_rank')}"
                         f"{' fails ' + ', '.join(failed) if failed else ''}: {c['sentence'][:220]}")
        lines.append('')
    report = '\n'.join(lines) + '\n'
    (out / 'step_a_report.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
