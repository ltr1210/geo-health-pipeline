"""Progress of a Track 1 TAP job started by scripts/run_tap.sh.

  python -I scripts/tap_status.py outputs/tap-v1 [--total 1000]
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding='utf-8').split('\n'):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass   # empty line, or a last line still being written
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('out')
    ap.add_argument('--total', type=int, help='documents in the job (default: from run_config.json)')
    args = ap.parse_args(argv)
    out = Path(args.out)
    total = args.total
    if total is None and (out / 'run_config.json').exists():
        cfg = json.loads((out / 'run_config.json').read_text(encoding='utf-8'))
        total = cfg.get('passages', {}).get('train', {}).get('documents')
    dirs = sorted(p for p in out.glob('batch_*') if p.is_dir()) or [out]
    written = scored = pairs = 0
    seconds = []
    for d in dirs:
        sentences = rows(d / 'track1_sentences.jsonl')
        progress = rows(d / 'track1_progress.jsonl')
        written += len(sentences)
        scored += len(progress)
        pairs += len(rows(d / 'preferences.jsonl'))
        seconds += [r['seconds'] for r in sentences if 'seconds' in r]
        state = 'done' if progress and len(progress) >= len(sentences) else ('scoring' if progress else ('writing' if sentences else 'waiting'))
        print(f'{d.name}: {len(sentences)} written, {len(progress)} scored, state {state}')
    per_doc = statistics.mean(seconds) if seconds else None
    print(f'\nsentences written for {written} documents, scored {scored}, preference pairs {pairs}')
    if total:
        print(f'progress: {written}/{total} documents written ({written / total:.0%})')
        if per_doc:
            left_h = (total - written) * per_doc / 3600
            print(f'about {per_doc:.0f} s per document; about {left_h:.1f} h of writing left')
    attempts = out / 'logs' / 'attempts.log'
    if attempts.exists():
        print('\nlast attempts:\n' + '\n'.join(attempts.read_text(encoding='utf-8').strip().split('\n')[-4:]))
    logs = sorted((out / 'logs').glob('run-*.log')) if (out / 'logs').exists() else []
    if logs:
        age = datetime.now(timezone.utc).timestamp() - logs[-1].stat().st_mtime
        print(f'latest log {logs[-1].name}, last written {age / 60:.1f} min ago')


if __name__ == '__main__':
    main()
