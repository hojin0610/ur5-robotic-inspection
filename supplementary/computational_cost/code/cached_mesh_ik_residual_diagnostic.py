# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: todo29_ik_residual_diagnostic.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""Diagnostic only (not a paper number): why the original enumerate_case IK (~4 s/placement in the e2e run) differs from the
T20/T21 harness value (1.625 s + 0.029 s on h000). Same placement (seed 5050 draw 1 = h000), same 181 seeds, same
least_squares settings; only the residual differs:
  orig    : generate_exp2_cases.enumerate_case residual -> pose_err(q,T) [camera_pose + Rotation] + camera_pose again (2 FK per call)
  harness : T20 perf_harness residual -> camera_pose once (1 FK per call), otherwise identical
Each variant 1 warm-up + 3 timed repeats; thread env reported (run once with =1, once without)."""
import os, sys, json, time, statistics
from pathlib import Path
sys.dont_write_bytecode = True
E2 = Path(ARCHIVE + '/inspection_exp2_selfocclusion_20261031')
sys.path.insert(0, str(E2 / 'code'))
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import generate_exp2_cases as G
EB = G.EB; K = EB.K
OUT = Path(sys.argv[1]); tag = sys.argv[2]


def draw_h000():
    rng = np.random.default_rng(5050)
    tx = float(rng.uniform(*G.TX_RANGE)); ty = float(rng.uniform(*G.TY_RANGE)); h = float(rng.uniform(*G.H_RANGE)); yaw = float(rng.uniform(*G.YAW_RANGE))
    q_start = rng.uniform(-np.pi, np.pi, 6)
    return G.T_case(tx, ty, h), q_start, rng


def enumerate_light(T, q_start, rng):  # identical to G.enumerate_case except the residual (1 FK per call, T20 harness form)
    def residual(q):
        A = EB.camera_pose(q)
        d = np.r_[A[:3, 3] - T[:3, 3], Rotation.from_matrix(T[:3, :3].T @ A[:3, :3]).as_rotvec()]
        return np.r_[d[:3] / G.POS_TOL, d[3:] / np.deg2rad(G.ROT_TOL)]
    seeds = [np.asarray(q_start, float)] + [rng.uniform(-np.pi, np.pi, 6) for _ in range(G.N_SEEDS)]
    sols = [least_squares(residual, s, bounds=(K._QMIN, K._QMAX), max_nfev=120, ftol=1e-11, xtol=1e-11, gtol=1e-11).x for s in seeds]
    clusters = []
    for q in sols:
        L = np.asarray(EB.world_links(q))
        for c in clusters:
            if np.max(np.abs(L - c['L'])) < G.CLUSTER_M:
                c['members'].append(q); break
        else:
            clusters.append({'L': L, 'members': [q]})
    out = []
    for c in clusters:
        rep = min(c['members'], key=lambda q: np.max(np.abs(q)))
        q = least_squares(residual, rep, bounds=(K._QMIN, K._QMAX), max_nfev=400, ftol=1e-13, xtol=1e-13, gtol=1e-13).x
        dp, dr = G.pose_err(q, T); lim = bool(np.all(q >= K._QMIN - 1e-6) and np.all(q <= K._QMAX + 1e-6))
        if dp < G.POS_TOL and dr < G.ROT_TOL and lim:
            out.append({'q': q})
    return out


res = {'tag': tag, 'env': {v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}, 'numpy': np.__version__}
ref = None
for name, fn in (('orig_enumerate_case', G.enumerate_case), ('harness_residual_1FK', enumerate_light)):
    ts = []
    for r in range(4):
        T, qs, rng = draw_h000(); t = time.perf_counter_ns(); br = fn(T, qs, rng); dt = (time.perf_counter_ns() - t) / 1e9
        if r:
            ts.append(dt)
        qs_ = np.array([b['q'] for b in br])
        if ref is None:
            ref = qs_
    res[name] = {'timed_s': ts, 'mean_s': statistics.fmean(ts), 'n_branches': len(br),
                 'max_q_diff_vs_orig': float(np.max(np.abs(qs_ - ref))) if qs_.shape == ref.shape else 'shape differs'}
    print(name, res[name], flush=True)
p = OUT / 'ik_residual_diagnostic.json'
allr = json.loads(p.read_text()) if p.exists() else []
allr.append(res); p.write_text(json.dumps(allr, indent=1) + '\n')
