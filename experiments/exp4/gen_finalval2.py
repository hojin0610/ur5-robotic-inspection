# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `gen_finalval2.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
#   * the three earlier case pools in data/exp4/dedup/ are used ONLY to exclude duplicate placements
# --------------------------------------------------------------------------------------------------
"""FINAL independent validation set #2 for the LIGHT-FRAME-FIXED geometric selector. Pre-specified rule, BEFORE results.
FROZEN gen params: SEED=5050, HARD_TARGET=25 (N fixed by ~80min render budget, NOT grown to significance), DISJOINT
from ALL prior sets: 123(seed0) + 41(seed2027) + 23(seed3031) + 30(seed4040). Lighting G1/S1 identical definition.
Writes results/finalval2_cases.json.
"""
import json
import sys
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
E4G = P.workdir('exp4')  # write target
OUT = E4G / 'results/finalval2_cases.json'
sys.path.insert(0, str(P.EXPERIMENTS / 'exp2'))
import generate_exp2_cases as G
from scipy.spatial.transform import Rotation
SEED = 5050; HARD_TARGET = 25; FEASIBLE_CAP = 40; CAND_CAP = 600; S1_SEED_BASE = 505000


def plc(c):
    return (round(c['target_xy'][0], 6), round(c['target_xy'][1], 6), round(c['working_distance_m'], 6), round(c['target_yaw_deg'], 6))


existing = set()
for p, key in [(P.data('exp3', 'exp3_cases.json'), 'cases'), (P.data('exp4', 'dedup', 'exp4_newcases.json'), 'cases'),
               (P.data('exp4', 'dedup', 'newcases20.json'), 'cases'), (P.data('exp4', 'dedup', 'finalval_cases.json'), 'cases')]:
    for c in json.loads(p.read_text())[key]:
        existing.add(plc(c))
rng = np.random.default_rng(SEED)
kept, cand, hard, rej = [], 0, 0, 0
while hard < HARD_TARGET and len(kept) < FEASIBLE_CAP and cand < CAND_CAP:
    cand += 1
    tx = float(rng.uniform(*G.TX_RANGE)); ty = float(rng.uniform(*G.TY_RANGE)); h = float(rng.uniform(*G.H_RANGE)); yaw = float(rng.uniform(*G.YAW_RANGE))
    q_start = rng.uniform(-np.pi, np.pi, 6)
    if plc({'target_xy': [tx, ty], 'working_distance_m': h, 'target_yaw_deg': yaw}) in existing:
        rej += 1; continue
    T = G.T_case(tx, ty, h); br = G.enumerate_case(T, q_start, rng)
    if not br or len(br) < 2:
        continue
    corners = G.top_corners(tx, ty, yaw)
    for b in br:
        b['occ_proxy'], b['coll_proxy'] = G.proxies(b['q'], corners); b['dist_start'] = float(np.linalg.norm(b['q'] - q_start))
    occ = [b for b in br if b['occ_proxy'] > 1e-9]; clr = [b for b in br if b['occ_proxy'] <= 1e-9]
    if not (occ and clr):
        continue
    hard += 1
    sel = {'pose_only': int(np.argmin([b['dist_start'] for b in br])), 'pose_collision': int(np.argmin([b['coll_proxy'] for b in br])), 'pose_occlusion': int(np.argmin([b['occ_proxy'] for b in br]))}
    mo = min(b['occ_proxy'] for b in br); cpoc = [i for i, b in enumerate(br) if b['occ_proxy'] <= mo + 1e-9]
    sel['pose_occ_collision'] = int(min(cpoc, key=lambda i: br[i]['coll_proxy']))
    cid = f'h{len(kept):03d}'; r1 = np.random.default_rng(S1_SEED_BASE + len(kept))
    conds = {'G1': {'group': 'general', 'lights': [{'type': 'distant', 'az': 285.0, 'el': 30.0, 'intensity': 5000.0}]},
             'S1': {'group': 'stress', 'lights': [{'type': 'distant', 'az': float(r1.uniform(265, 305)), 'el': float(r1.uniform(20, 40)), 'intensity': 5000.0}]}}
    kept.append({'case_id': cid, 'category': 'hard', 'target_xy': [tx, ty], 'target_z': G.TARGET_Z, 'target_yaw_deg': yaw,
                 'working_distance_m': h, 'camera_pose_world': {'position_m': T[:3, 3].tolist(), 'rotation_xyzw': Rotation.from_matrix(T[:3, :3]).as_quat().tolist()},
                 'q_start_rad': q_start.tolist(), 'n_branches': len(br),
                 'branches': [{'branch': f'b{i}', 'q_rad': b['q'].tolist(), 'q_deg': np.degrees(b['q']).tolist(), 'cam_pos_err_m': b['dp'], 'cam_rot_err_deg': b['dr'], 'occ_proxy': b['occ_proxy'], 'coll_proxy': b['coll_proxy'], 'dist_start_rad': b['dist_start']} for i, b in enumerate(br)],
                 'method_selection': sel, 'conditions': conds})
dups = sum(1 for c in kept if plc(c) in existing)
out = {'experiment': 'Exp4-geom FINAL independent validation #2 (light-frame-fixed mesh selector)', 'seed': SEED, 'hard_target_prespecified': HARD_TARGET,
       'budget_rationale': 'N fixed in advance by ~80min render budget; NOT sized to significance; batch reported exhaustively.',
       'n_cases': len(kept), 'n_hard': hard, 'candidates_tried': cand, 'rejected_as_duplicate': rej,
       'disjoint_check_vs_123_41_23_30': dups, 'cases': kept}
OUT.write_text(json.dumps(out, indent=2) + '\n')
print(f'wrote {len(kept)} cases (hard {hard}); cand {cand}; dup-rej {rej}; overlap vs all existing={dups}')
