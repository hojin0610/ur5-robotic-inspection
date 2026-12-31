# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t9_store.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""Storage and resume rules for the T9/T15 pixel renders (pure numpy + json; no Isaac).

One placement-light = one unit of work = two files in the run folder:
  <case>_<light>.npz    pixels (see t9_render_exp4_pixels.py)
  <case>_<light>.json   records of its 8 branches, timings, session id, and the npz SHA-256
Write order: npz -> <name>.npz.tmp, fsync, os.replace; then json the same way. A unit is DONE only if
both files exist, the json is complete (n_records == n_branches) and the npz hash equals the hash in the
json. Anything else (npz without json, hash mismatch, half-written tmp) is redone and overwritten, so a
restart can neither lose a unit nor store it twice. Records are never appended to a shared list.

Crash handling (Isaac can die natively without a Python exception): before a unit starts, attempt.json
names it; after it is DONE, attempt.json is removed. On start, a leftover attempt for a unit that is not
DONE is logged to crashes.jsonl. A unit with >= max_crashes logged crashes is skipped and listed in the
summary as skipped (never silently dropped).

run_config.json fixes the render settings of a run folder at its first start; a later start with
different settings is refused, so one folder never mixes settings.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SETTING_KEYS = ('budget', 'repeats', 'light_angle', 'direct_only', 'stage', 'stage_sha256')


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _replace_atomic(tmp: Path, dst: Path):
    os.replace(tmp, dst)


def _atomic_text(dst: Path, text: str):
    tmp = dst.with_name(dst.name + '.tmp')
    with open(tmp, 'w', encoding='utf8') as f:
        f.write(text); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, dst)


def unit_paths(run: Path, case: str, light: str):
    return run / f'{case}_{light}.npz', run / f'{case}_{light}.json'


def save_unit(run: Path, case: str, light: str, arrays: dict, payload: dict) -> dict:
    """Atomic npz then json. Returns {'save_npz_ms', 'write_json_ms', 'npz_bytes'}."""
    import time
    npz, js = unit_paths(run, case, light)
    t0 = time.perf_counter_ns()
    tmp = npz.with_name(npz.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, **arrays); f.flush(); os.fsync(f.fileno())
    _replace_atomic(tmp, npz)
    t1 = time.perf_counter_ns()
    payload = dict(payload, npz_sha256=_sha(npz), npz_bytes=npz.stat().st_size)
    _atomic_text(js, json.dumps(payload, indent=1, default=float) + '\n')
    t2 = time.perf_counter_ns()
    return {'save_npz_ms': (t1 - t0) / 1e6, 'write_json_ms': (t2 - t1) / 1e6, 'npz_bytes': payload['npz_bytes']}


def add_io_timing(run: Path, case: str, light: str, io: dict):
    """Record save_npz_ms / write_json_ms of save_unit() in the unit's json (atomic json rewrite)."""
    js = unit_paths(run, case, light)[1]
    d = json.loads(js.read_text(encoding='utf8'))
    d['timing'] = dict(d.get('timing', {}), save_npz_ms=io['save_npz_ms'], write_json_ms=io['write_json_ms'])
    _atomic_text(js, json.dumps(d, indent=1, default=float) + '\n')


def is_done(run: Path, case: str, light: str, n_branches: int) -> bool:
    npz, js = unit_paths(run, case, light)
    if not (npz.is_file() and js.is_file()):
        return False
    try:
        d = json.loads(js.read_text(encoding='utf8'))
    except Exception:
        return False
    return len(d.get('records', [])) == n_branches and d.get('npz_sha256') == _sha(npz)


def completed_units(run: Path):
    """[(case, light, json_dict)] for every DONE unit in a run folder (used by the analyses)."""
    out = []
    for js in sorted(Path(run).glob('*_*.json')):
        if js.name in ('run_config.json', 'attempt.json', 'summary.json'):
            continue
        case, light = js.stem.split('_', 1)
        try:
            d = json.loads(js.read_text(encoding='utf8'))
        except Exception:
            continue
        if is_done(run, case, light, d.get('n_branches', -1)):
            out.append((case, light, d))
    return out


def check_config(run: Path, cfg: dict):
    p = run / 'run_config.json'
    cur = {k: cfg.get(k) for k in SETTING_KEYS}
    if p.is_file():
        old = json.loads(p.read_text(encoding='utf8'))
        diff = {k: (old.get(k), cur[k]) for k in SETTING_KEYS if old.get(k) != cur[k]}
        if diff:
            raise SystemExit(f'run folder {run} was started with other settings {diff}; use a new --tag')
    else:
        run.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + '.tmp'); tmp.write_text(json.dumps(cur, indent=1) + '\n', encoding='utf8'); os.replace(tmp, p)


def begin_attempt(run: Path, case: str, light: str, session: str):
    p = run / 'attempt.json'; tmp = p.with_name('attempt.json.tmp')
    tmp.write_text(json.dumps({'case': case, 'light': light, 'session': session}), encoding='utf8'); os.replace(tmp, p)


def end_attempt(run: Path):
    p = run / 'attempt.json'
    if p.exists():
        p.unlink()


def crash_bookkeeping(run: Path, n_branches_of, session: str, max_crashes: int = 2):
    """Log a leftover attempt as a crash; return the set of (case, light) units to skip."""
    p = run / 'attempt.json'; log = run / 'crashes.jsonl'
    if p.is_file():
        a = json.loads(p.read_text(encoding='utf8'))
        if not is_done(run, a['case'], a['light'], n_branches_of(a['case'])):
            with open(log, 'a', encoding='utf8') as f:
                f.write(json.dumps({**a, 'found_by_session': session}) + '\n'); f.flush(); os.fsync(f.fileno())
        p.unlink()
    counts = {}
    if log.is_file():
        for line in log.read_text(encoding='utf8').splitlines():
            try:
                a = json.loads(line); counts[(a['case'], a['light'])] = counts.get((a['case'], a['light']), 0) + 1
            except Exception:
                pass
    return {k for k, n in counts.items() if n >= max_crashes}, counts
