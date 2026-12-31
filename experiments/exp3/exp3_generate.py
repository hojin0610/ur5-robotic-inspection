# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `exp3_generate.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Exp3 — offline generation of the lighting conditions (no Isaac).

Reuses the Exp2 123 cases VERBATIM (target placement + enumerated branches + the 4 method
selections) so the candidate set and selection rules are IDENTICAL to Exp2 (directive 4). Adds,
per case, the deterministic lighting parameters for each pre-fixed condition. S2 (adversarial
hot-spot) is left as a placeholder to be filled by a separate proxy step (needs frame
reconciliation) — not fabricated here.
Writes results/exp3_cases.json.
Run: python3 exp3_generate.py   (plain python; numpy only)
"""
import json
from pathlib import Path
import numpy as np

# --- repository bootstrap (added for the public package) ---
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
# --- end bootstrap ---
E3 = P.workdir('exp3')  # write target
cases = json.loads(P.data('exp2', 'exp2_cases.json').read_text())['cases']

# per-condition seeds (fixed) — a per-case draw is seed-derived and shared across the 4 methods
SEEDS = {'G2': 11, 'G3': 12, 'G4': 13, 'S1': 21, 'S2': 22}
# point-light sampling volume (world frame, around the workspace), fixed
PT_X = (-0.30, 0.30); PT_Y = (0.30, 0.80); PT_Z = (0.60, 1.10)


def rng_for(cond, idx):
    # deterministic per (condition, case index)
    return np.random.default_rng(SEEDS[cond] * 100000 + idx)


def rand_dir(r, lo_az, hi_az, lo_el, hi_el):
    return {'type': 'distant', 'az': float(r.uniform(lo_az, hi_az)), 'el': float(r.uniform(lo_el, hi_el)), 'intensity': 5000.0}


def rand_point(r, intensity):
    return {'type': 'sphere', 'pos': [float(r.uniform(*PT_X)), float(r.uniform(*PT_Y)), float(r.uniform(*PT_Z))],
            'intensity': float(intensity), 'radius': 0.05}


out_cases = []
for idx, c in enumerate(cases):
    conds = {}
    # GROUP A — GENERAL
    conds['G1'] = {'group': 'general', 'lights': [{'type': 'distant', 'az': 285.0, 'el': 30.0, 'intensity': 5000.0}]}
    r = rng_for('G2', idx)
    conds['G2'] = {'group': 'general', 'lights': [rand_dir(r, 0.0, 360.0, 20.0, 60.0)]}
    r = rng_for('G3', idx)
    conds['G3'] = {'group': 'general', 'lights': [rand_point(r, 3e4)]}
    r = rng_for('G4', idx)
    g4 = [{'type': 'distant', 'az': 285.0, 'el': 30.0, 'intensity': 3000.0}, rand_point(r, 1.5e4), rand_point(r, 1.5e4)]
    for lt in g4[1:]:
        lt['radius'] = 0.05
    conds['G4'] = {'group': 'general', 'lights': g4}
    # GROUP B — STRESS
    r = rng_for('S1', idx)
    conds['S1'] = {'group': 'stress', 'lights': [rand_dir(r, 265.0, 305.0, 20.0, 40.0)]}
    conds['S2'] = {'group': 'stress', 'lights': None, 'note': 'adversarial hot-spot — filled by exp3_hotspot step (proxy, frame-reconciled)'}
    out_cases.append({
        'case_id': c['case_id'], 'category': c.get('category'),
        'target_xy': c['target_xy'], 'target_z': c['target_z'], 'target_yaw_deg': c['target_yaw_deg'],
        'working_distance_m': c.get('working_distance_m'),
        'branches': c['branches'], 'method_selection': c['method_selection'], 'conditions': conds})

meta = {'experiment': 'Exp3 robot-shadow benchmark cases', 'n_cases': len(out_cases),
        'reused_from': 'exp2_cases.json (same placement, branches, method selections)',
        'groups': {'general': ['G1', 'G2', 'G3', 'G4'], 'stress': ['S1', 'S2']},
        'seeds': SEEDS, 'point_light_volume': {'x': PT_X, 'y': PT_Y, 'z': PT_Z},
        'methods': ['pose_only', 'pose_collision', 'pose_occlusion', 'pose_occ_collision'],
        'note': 'S2 lights=None until the proxy hot-spot step fills them; render must skip S2 until then.'}
(E3 / 'results/exp3_cases.json').write_text(json.dumps({'meta': meta, 'cases': out_cases}, indent=2) + '\n')
print(f'wrote exp3_cases.json: {len(out_cases)} cases, conditions G1-G4,S1 filled; S2 pending hot-spot')
# quick sanity: show case0 conditions
print(json.dumps(out_cases[0]['conditions'], indent=2)[:900])
