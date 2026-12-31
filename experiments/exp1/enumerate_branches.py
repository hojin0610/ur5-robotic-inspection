# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `enumerate_branches.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Experiment 1 — enumerate distinct UR5 IK branches at ONE fixed 6D camera pose.

Offline only (numpy/scipy, no Isaac). Reuses the validated FK of case1_solver_np
and the exact world-frame camera_pose() convention of candidate_prep.py, and the
same validated reference camera pose used by the whole pipeline
(inspection_exp1_prelim_20261031/results/offline_candidates.json).

Method: multi-start least_squares to the fixed 6D camera pose -> keep converged
solutions within joint limits -> cluster by world link geometry into distinct
physical configurations (branches). For each branch, compute geometric *proxies*
(predicted self-occlusion and robot-induced shadow) so representatives can be
labelled. These are predictions only; the rendered semantic-mask metrics in
Isaac Sim are the ground truth.

Run:  $ISAAC_SIM/python.sh enumerate_branches.py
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
E = P.workdir('exp1')  # write target (outputs/exp1)
import case1_solver_np as K  # noqa: E402  pure-numpy FK, __main__-guarded

# --- world placement + camera extrinsic (identical to candidate_prep.py) ---
BASE_POS = np.array([0.0, 0.05, 0.79])
BASE_QUAT_WXYZ = [-0.70710677, 0.0, 0.0, 0.70710677]
CAMERA_POS_IN_WRIST = [0.0, 0.0, 0.05]
CAMERA_QUAT_WXYZ = [0.0, 1.0, 0.0, 0.0]
POSITION_TOL_M = 0.001
ROTATION_TOL_DEG = 0.1
# distant light used in the render config (az=270, el=30 deg); case1 az_el_to_dir
LIGHT_AZ_EL = (270.0, 30.0)


def R_wxyz(q):
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def T_from(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


T_BASE_WORLD = T_from(R_wxyz(BASE_QUAT_WXYZ), BASE_POS)


def camera_pose(q):
    """World 4x4 pose of /ur5/wrist_3_link/Camera for joint vector q (rad)."""
    T = T_BASE_WORLD.copy()
    for i in range(6):
        T = T @ K._CONST[i] @ K._Rz(q[i])
    cam = T_from(R_wxyz(CAMERA_QUAT_WXYZ), CAMERA_POS_IN_WRIST)
    return T @ cam


def world_links(q):
    """7 link-origin points in WORLD frame (base_link..wrist_3)."""
    pts, _, _ = K.fk(q)
    return [(T_BASE_WORLD @ np.r_[p, 1.0])[:3] for p in pts]


def world_capsules(q):
    """Capsules (name, p0_world, p1_world, radius) using case1_solver_np layout."""
    pts, _, _ = K.fk(q)
    out = []
    for name, p0, p1, r in K._caps(pts):
        w0 = (T_BASE_WORLD @ np.r_[p0, 1.0])[:3]
        w1 = (T_BASE_WORLD @ np.r_[p1, 1.0])[:3]
        out.append((name, w0, w1, r))
    return out


def az_el_to_dir(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)])


def ray_capsule_hinge(r0, r1, caps, margin, skip=()):
    """max over capsules of squared-hinge(radius+margin - seg_seg_dist)."""
    worst = 0.0
    for name, p0, p1, r in caps:
        if name in skip:
            continue
        d = K._seg(np.asarray(r0, float), np.asarray(r1, float), p0, p1)
        worst = max(worst, max(0.0, r + margin - d) ** 2)
    return worst


def main():
    rng = np.random.default_rng(0)
    scene = json.loads(P.SCENE_FACTS.read_text())
    off = json.loads(P.data('exp1', 'offline_candidates.json').read_text())

    # Validated fixed reference camera pose (world), as used by the whole pipeline.
    ref_pos = np.asarray(off['reference_position_world_m'], float)
    ref_quat_xyzw = np.asarray(off['reference_rotation_world_xyzw'], float)
    ref_T = T_from(Rotation.from_quat(ref_quat_xyzw).as_matrix(), ref_pos)

    # Self-consistency: recompute from the B1 joint seed and check it matches.
    q_b1 = np.asarray(off['candidates']['B']['q_rad'], float)
    chk = camera_pose(q_b1)
    chk_dp = float(np.linalg.norm(chk[:3, 3] - ref_pos))
    chk_dr = float(np.degrees(np.linalg.norm(
        Rotation.from_matrix(ref_T[:3, :3].T @ chk[:3, :3]).as_rotvec())))
    assert chk_dp < 1e-6 and chk_dr < 1e-6, (chk_dp, chk_dr)

    def residual(q):
        T = camera_pose(q)
        dp = T[:3, 3] - ref_T[:3, 3]
        dr = Rotation.from_matrix(ref_T[:3, :3].T @ T[:3, :3]).as_rotvec()
        return np.r_[dp / POSITION_TOL_M, dr / np.deg2rad(ROTATION_TOL_DEG)]

    # Target top-face corners (world) from the measured pudding-box bbox.
    tb = scene['target']
    lo = np.asarray(tb['world_bbox_min_m'], float)
    hi = np.asarray(tb['world_bbox_max_m'], float)
    top_z = hi[2]
    corners = [np.array([x, y, top_z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
    light_dir = az_el_to_dir(*LIGHT_AZ_EL)

    # --- multi-start enumeration ---
    seeds = [np.asarray(off['candidates']['A']['q_rad'], float),
             np.asarray(off['candidates']['B']['q_rad'], float)]
    seeds += [rng.uniform(-np.pi, np.pi, 6) for _ in range(2000)]
    converged = []
    for q0 in seeds:
        fit = least_squares(residual, q0, bounds=(K._QMIN, K._QMAX),
                            max_nfev=400, ftol=1e-13, xtol=1e-13, gtol=1e-13)
        q = fit.x
        T = camera_pose(q)
        dp = float(np.linalg.norm(T[:3, 3] - ref_T[:3, 3]))
        dr = float(np.degrees(np.linalg.norm(
            Rotation.from_matrix(ref_T[:3, :3].T @ T[:3, :3]).as_rotvec())))
        in_lim = bool(np.all(q >= K._QMIN - 1e-6) and np.all(q <= K._QMAX + 1e-6))
        if dp < POSITION_TOL_M and dr < ROTATION_TOL_DEG and in_lim:
            converged.append((q, dp, dr))

    # --- cluster by world link geometry (same physical config) ---
    branches = []
    for q, dp, dr in converged:
        links = np.asarray(world_links(q))
        placed = False
        for b in branches:
            if np.max(np.abs(links - b['_links'])) < 0.002:  # 2 mm
                b['_members'] += 1
                if np.max(np.abs(q)) < np.max(np.abs(b['q_rad'])):
                    b['q_rad'], b['pos_err_m'], b['rot_err_deg'] = q, dp, dr
                placed = True
                break
        if not placed:
            branches.append({'_links': links, '_members': 1,
                             'q_rad': q, 'pos_err_m': dp, 'rot_err_deg': dr})

    # --- per-branch proxies + bookkeeping ---
    out_branches = []
    for b in branches:
        q = b['q_rad']
        caps = world_capsules(q)
        # self-occlusion proxy: camera -> each top corner, exclude capsule by the
        # camera mount (w2 is the last capsule in the np layout; there is no w3 cap)
        cam = camera_pose(q)[:3, 3]
        occ = max(ray_capsule_hinge(cam, c, caps, margin=0.01, skip=('w2',))
                  for c in corners)
        # shadow proxy: light -> each top corner vs all capsules
        sh = max(ray_capsule_hinge(c - 5.0 * light_dir, c, caps, margin=0.01)
                 for c in corners)
        pts, _, _ = K.fk(q)
        out_branches.append({
            'q_rad': q.tolist(),
            'q_deg': np.degrees(q).tolist(),
            'pos_err_m': b['pos_err_m'],
            'rot_err_deg': b['rot_err_deg'],
            'joint_limits_ok': True,
            'cluster_members': b['_members'],
            'joint_distance_to_B1_rad': float(np.linalg.norm(q - q_b1)),
            'capsule_self_collision_loss': float(K.collision_loss(pts)),
            'proxy_self_occlusion_hinge': float(occ),
            'proxy_robot_shadow_hinge': float(sh),
            'proxy_predicts_occlusion': bool(occ > 1e-9),
            'proxy_predicts_shadow': bool(sh > 1e-9)})

    out_branches.sort(key=lambda r: r['joint_distance_to_B1_rad'])
    for i, r in enumerate(out_branches):
        r['branch_id'] = f'br{i}'

    result = {
        'experiment': 'Exp1 same-camera-pose IK branch enumeration',
        'source_stage': P.rel(P.SCENE_USD),
        'reference_camera_world': {'position_m': ref_pos.tolist(),
                                   'rotation_xyzw': ref_quat_xyzw.tolist()},
        'reference_consistency_check': {'pos_err_m': chk_dp, 'rot_err_deg': chk_dr},
        'position_tolerance_m': POSITION_TOL_M,
        'rotation_tolerance_deg': ROTATION_TOL_DEG,
        'light_az_el_deg': list(LIGHT_AZ_EL),
        'target_top_corners_world_m': [c.tolist() for c in corners],
        'target_bbox_world_m': {'min': lo.tolist(), 'max': hi.tolist()},
        'joint_order': K_JOINTS,
        'n_seeds': len(seeds),
        'n_converged': len(converged),
        'n_distinct_branches': len(out_branches),
        'proxy_note': 'geometric capsule proxies only; rendered semantic-mask '
                      'metrics in Isaac Sim are the ground truth',
        'branches': out_branches}
    out = E / 'results/offline_branches.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(f'seeds={len(seeds)} converged={len(converged)} '
          f'distinct_branches={len(out_branches)}')
    for r in out_branches:
        print(f"  {r['branch_id']}: jdistB1={r['joint_distance_to_B1_rad']:.2f} "
              f"pos={r['pos_err_m']*1e6:.2f}um rot={r['rot_err_deg']*1e3:.1f}mdeg "
              f"occ={r['proxy_self_occlusion_hinge']:.2e} "
              f"shadow={r['proxy_robot_shadow_hinge']:.2e} "
              f"coll={r['capsule_self_collision_loss']:.2e} "
              f"members={r['cluster_members']}")
    print('written', out)


K_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']

if __name__ == '__main__':
    main()
