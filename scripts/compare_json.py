"""Deep comparison of two JSON files (regenerated vs archived).

Numbers are compared exactly (or within --tol); strings that only carry file locations or
timestamps (keys listed in IGNORE_KEYS, or values containing '<archive>/') are reported as
'metadata' and do not count as differences.

Usage: python scripts/compare_json.py NEW.json ARCHIVED.json [--tol 0]
Exit status 0 when no value differs.
"""
import argparse
import json
import math
import sys

IGNORE_KEYS = {'source', 'source_stage', 'result_file', 'generated', 'generated_utc', 'started_utc',
               'completed_utc', 'at', 'timestamp', 'created', 'version', 'run_id', 'source_file',
               'original_scene_preserved', 'c5_separate_version', 'stage', 'out', 'path', 'file'}


def walk(a, b, path, tol, diffs, meta):
    key = path.rsplit('.', 1)[-1].split('[')[0]
    if key in IGNORE_KEYS:
        if a != b:
            meta.append(path)
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                if k in IGNORE_KEYS:
                    meta.append(f'{path}.{k}')
                else:
                    diffs.append((f'{path}.{k}', 'missing in ' + ('new' if k not in a else 'archived'), ''))
                continue
            walk(a[k], b[k], f'{path}.{k}', tol, diffs, meta)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append((path, f'len {len(a)}', f'len {len(b)}'))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f'{path}[{i}]', tol, diffs, meta)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            diffs.append((path, a, b))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if (isinstance(a, float) and math.isnan(a)) and (isinstance(b, float) and math.isnan(b)):
            return
        if abs(a - b) > tol:
            diffs.append((path, a, b))
    elif isinstance(a, str) and isinstance(b, str) and ('<archive>/' in b or '<isaac-sim>' in b):
        if a != b:
            meta.append(path)
    elif a != b:
        diffs.append((path, a, b))


def compare(new, old, tol=0.0):
    diffs, meta = [], []
    walk(json.loads(open(new).read()), json.loads(open(old).read()), '$', tol, diffs, meta)
    return diffs, meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('new'); ap.add_argument('archived'); ap.add_argument('--tol', type=float, default=0.0)
    a = ap.parse_args()
    d, m = compare(a.new, a.archived, a.tol)
    print(f'value differences: {len(d)}   metadata-only differences: {len(m)}')
    for x in d[:25]:
        print('  DIFF', x)
    for x in m[:10]:
        print('  meta', x)
    sys.exit(1 if d else 0)
