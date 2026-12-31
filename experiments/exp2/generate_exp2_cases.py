# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `generate_exp2_cases.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Experiment 2 (Self-Occlusion Benchmark) — offline case generation + method selection.

For each case: sample a target (x,y), working distance h, small target yaw, and a
starting configuration. The required 6D wrist-camera pose is the Exp1 top-down
orientation translated directly above the target at distance h. Enumerate the
analytic IK branches at that pose (multi-start + geometry clustering), keep the
pose-feasible, within-limit ones, and compute per-branch GEOMETRIC proxies only:
  - occlusion proxy  : camera->target-top-corner rays vs arm capsules (skip w2)
  - collision proxy  : capsule self-collision loss
Keep cases where self-occlusion is possible AND avoidable (>=1 branch proxy-occluded
AND >=1 branch proxy-clear). Preregister each method's selected branch:
  pose_only        = nearest to q_start
  pose_collision   = min capsule collision proxy
  pose_occlusion   = min occlusion proxy
  full             = min occlusion proxy, ties -> min collision proxy  (shadow excluded in Exp2)
The render-based V is measured later in Isaac and is the independent ground truth.

Run: $ISAAC_SIM/python.sh generate_exp2_cases.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# --- repository bootstrap (added for the public package) ---
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
# --- end bootstrap ---
E2 = P.workdir('exp2')  # write target (outputs/exp2)
E1CODE = P.EXPERIMENTS / 'exp1'
sys.path.insert(0, str(E1CODE))
import enumerate_branches as EB  # noqa: E402  (main() guarded; reuses case1_solver_np FK)
K = EB.K

# ---- preregistered constants ----
SEED = 0
POS_TOL = 0.001          # m  (IK feasibility + camera pose)
ROT_TOL = 0.1            # deg
TARGET_Z = 0.77          # table-top box centre height (world), fixed
BOX_HALF = np.array([0.0449, 0.0568, 0.0192])   # pudding-box half extents (m)
TX_RANGE = (-0.05, 0.30)
TY_RANGE = (0.42, 0.68)
H_RANGE = (0.25, 0.35)   # working distance (camera above box centre)
YAW_RANGE = (-20.0, 20.0)  # deg, small target orientation variation
N_SEEDS = 180            # IK multi-start seeds per case
CLUSTER_M = 0.002        # m, geometry clustering threshold
OCC_MARGIN = 0.01
HARD_TARGET = 120        # stop once this many occlusion-relevant (hard) cases collected
FEASIBLE_CAP = 200       # cap on total feasible cases kept
CAND_CAP = 700           # candidate cap
V_SUCCESS = 0.99         # (recorded for the analysis stage)

# Revision note (2026-10-31, after review): keep ALL feasible cases (>=2 branches) and
# tag each hard/all_clear/all_occluded to avoid selection bias; report stratified
# (full random set + hard subset). The shadow-excluded combined method is named
# 'pose_occ_collision' (NOT 'Full'; the guide's Full incl. shadow is Exp4). Preregistered
# conditions and the V>=0.99 success criterion are unchanged.

REF = json.loads(P.data('exp1', 'offline_candidates.json').read_text())
R_REF = Rotation.from_quat(np.asarray(REF['reference_rotation_world_xyzw'], float)).as_matrix()


def T_case(tx, ty, h):
    T = np.eye(4)
    T[:3, :3] = R_REF
    T[:3, 3] = [tx, ty, TARGET_Z + h]
    return T


def pose_err(q, T):
    A = EB.camera_pose(q)
    dp = float(np.linalg.norm(A[:3, 3] - T[:3, 3]))
    dr = float(np.degrees(np.linalg.norm(
        Rotation.from_matrix(T[:3, :3].T @ A[:3, :3]).as_rotvec())))
    return dp, dr


def top_corners(tx, ty, yaw_deg):
    c = np.radians(yaw_deg)
    Rz = np.array([[np.cos(c), -np.sin(c)], [np.sin(c), np.cos(c)]])
    hx, hy, hz = BOX_HALF
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            xy = np.array([tx, ty]) + Rz @ np.array([sx * hx, sy * hy])
            pts.append(np.array([xy[0], xy[1], TARGET_Z + hz]))
    return pts


def enumerate_case(T, q_start, rng):
    def residual(q):
        dp, dr = pose_err(q, T)
        A = EB.camera_pose(q)
        d = np.r_[A[:3, 3] - T[:3, 3],
                  Rotation.from_matrix(T[:3, :3].T @ A[:3, :3]).as_rotvec()]
        return np.r_[d[:3] / POS_TOL, d[3:] / np.deg2rad(ROT_TOL)]
    seeds = [np.asarray(q_start, float)] + [rng.uniform(-np.pi, np.pi, 6) for _ in range(N_SEEDS)]
    sols = []
    for s in seeds:
        fit = least_squares(residual, s, bounds=(K._QMIN, K._QMAX),
                            max_nfev=120, ftol=1e-11, xtol=1e-11, gtol=1e-11)
        sols.append(fit.x)
    # cluster by world link geometry
    clusters = []
    for q in sols:
        L = np.asarray(EB.world_links(q))
        for c in clusters:
            if np.max(np.abs(L - c['L'])) < CLUSTER_M:
                c['members'].append(q)
                break
        else:
            clusters.append({'L': L, 'members': [q]})
    branches = []
    for c in clusters:
        rep = min(c['members'], key=lambda q: np.max(np.abs(q)))
        fit = least_squares(residual, rep, bounds=(K._QMIN, K._QMAX),
                            max_nfev=400, ftol=1e-13, xtol=1e-13, gtol=1e-13)
        q = fit.x
        dp, dr = pose_err(q, T)
        lim = bool(np.all(q >= K._QMIN - 1e-6) and np.all(q <= K._QMAX + 1e-6))
        if dp < POS_TOL and dr < ROT_TOL and lim:
            branches.append({'q': q, 'dp': dp, 'dr': dr})
    return branches


def proxies(q, corners):
    caps = EB.world_capsules(q)
    cam = EB.camera_pose(q)[:3, 3]
    occ = max(EB.ray_capsule_hinge(cam, c, caps, OCC_MARGIN, skip=('w2',)) for c in corners)
    coll = float(K.collision_loss(K.fk(q)[0]))
    return occ, coll


def main():
    rng = np.random.default_rng(SEED)
    kept, cand, hard = [], 0, 0
    funnel = {'candidates': 0, 'unreachable_no_branches': 0, 'lt2_branches': 0,
              'feasible': 0, 'hard': 0, 'easy_all_clear': 0, 'easy_all_occluded': 0}
    while hard < HARD_TARGET and len(kept) < FEASIBLE_CAP and cand < CAND_CAP:
        cand += 1
        funnel['candidates'] += 1
        tx = float(rng.uniform(*TX_RANGE)); ty = float(rng.uniform(*TY_RANGE))
        h = float(rng.uniform(*H_RANGE)); yaw = float(rng.uniform(*YAW_RANGE))
        q_start = rng.uniform(-np.pi, np.pi, 6)
        T = T_case(tx, ty, h)
        br = enumerate_case(T, q_start, rng)
        if not br:
            funnel['unreachable_no_branches'] += 1
            continue
        if len(br) < 2:
            funnel['lt2_branches'] += 1
            continue
        funnel['feasible'] += 1
        corners = top_corners(tx, ty, yaw)
        for b in br:
            b['occ_proxy'], b['coll_proxy'] = proxies(b['q'], corners)
            b['dist_start'] = float(np.linalg.norm(b['q'] - q_start))
        occluded = [b for b in br if b['occ_proxy'] > 1e-9]
        clear = [b for b in br if b['occ_proxy'] <= 1e-9]
        if occluded and clear:
            category = 'hard'; hard += 1; funnel['hard'] += 1
        elif not occluded:
            category = 'all_clear'; funnel['easy_all_clear'] += 1
        else:
            category = 'all_occluded'; funnel['easy_all_occluded'] += 1
        # preregistered method selections (indices into br)
        sel = {}
        sel['pose_only'] = int(np.argmin([b['dist_start'] for b in br]))
        sel['pose_collision'] = int(np.argmin([b['coll_proxy'] for b in br]))
        sel['pose_occlusion'] = int(np.argmin([b['occ_proxy'] for b in br]))
        min_occ = min(b['occ_proxy'] for b in br)
        cand_poc = [i for i, b in enumerate(br) if b['occ_proxy'] <= min_occ + 1e-9]
        sel['pose_occ_collision'] = int(min(cand_poc, key=lambda i: br[i]['coll_proxy']))
        kept.append({
            'case_id': f'c{len(kept):03d}',
            'category': category,
            'target_xy': [tx, ty], 'target_z': TARGET_Z, 'target_yaw_deg': yaw,
            'working_distance_m': h,
            'camera_pose_world': {'position_m': T[:3, 3].tolist(),
                                  'rotation_xyzw': Rotation.from_matrix(T[:3, :3]).as_quat().tolist()},
            'q_start_rad': q_start.tolist(),
            'n_branches': len(br),
            'n_proxy_occluded': len(occluded), 'n_proxy_clear': len(clear),
            'branches': [{'branch': f'b{i}', 'q_rad': b['q'].tolist(),
                          'q_deg': np.degrees(b['q']).tolist(),
                          'cam_pos_err_m': b['dp'], 'cam_rot_err_deg': b['dr'],
                          'occ_proxy': b['occ_proxy'], 'coll_proxy': b['coll_proxy'],
                          'dist_start_rad': b['dist_start']} for i, b in enumerate(br)],
            'method_selection': sel})
        if len(kept) % 10 == 0:
            print(f'  feasible {len(kept)} (hard {hard}) / candidates {cand}', flush=True)

    out = {'experiment': 'Exp2 self-occlusion benchmark (case generation)',
           'seed': SEED,
           'revisions': ['keep all feasible cases (>=2 branches), tag hard/all_clear/all_occluded, '
                         'report stratified to avoid selection bias',
                         'shadow-excluded combined method named pose_occ_collision (not Full)',
                         'preregistered conditions and V>=0.99 success criterion unchanged'],
           'preregistered': {
               'pos_tol_m': POS_TOL, 'rot_tol_deg': ROT_TOL, 'v_success': V_SUCCESS,
               'tx_range': TX_RANGE, 'ty_range': TY_RANGE, 'h_range': H_RANGE,
               'yaw_range_deg': YAW_RANGE, 'n_seeds': N_SEEDS,
               'cluster_m': CLUSTER_M, 'occ_margin': OCC_MARGIN,
               'methods': ['pose_only', 'pose_collision', 'pose_occlusion', 'pose_occ_collision'],
               'selection_rules': {
                   'pose_only': 'nearest to q_start',
                   'pose_collision': 'min capsule collision proxy',
                   'pose_occlusion': 'min geometric occlusion proxy',
                   'pose_occ_collision': 'min occlusion proxy, ties->min collision (shadow excluded; Full+shadow is Exp4)'},
               'hard_definition': '>=1 proxy-occluded branch AND >=1 proxy-clear branch (choice matters)',
               'kept_policy': 'all feasible (>=2 branches); stop at hard>=%d or feasible>=%d' % (HARD_TARGET, FEASIBLE_CAP)},
           'funnel': funnel, 'n_cases': len(kept),
           'n_hard': funnel['hard'], 'n_easy': funnel['easy_all_clear'] + funnel['easy_all_occluded'],
           'cases': kept}
    (E2 / 'results/exp2_cases.json').write_text(json.dumps(out, indent=2) + '\n')
    print('funnel:', funnel)
    nbr = [c['n_branches'] for c in kept]
    print(f'cases kept={len(kept)} (hard={funnel["hard"]})  branches/case min/mean/max = '
          f'{min(nbr)}/{np.mean(nbr):.1f}/{max(nbr)}')
    print('written', E2 / 'results/exp2_cases.json')


if __name__ == '__main__':
    main()
