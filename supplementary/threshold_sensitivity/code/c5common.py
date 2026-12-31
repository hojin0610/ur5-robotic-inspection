# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: c5common.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
"""Shared paths, FK, capsule and timing helpers for the remaining-experiment scripts.

Read-only with respect to all experiment folders. Every script writes only below
OUT_ROOT (default: remaining_experiments_handoff/outputs), or the path given by
the environment variable C5_OUT.

Root folder:
  - set C5_ROOT to the root of the research archive (UR5I_ARCHIVE), where the experiment
    folders keep the same names (inspection_exp2_selfocclusion_20261031, ...).

The FK, camera offset and capsule model are taken from the original code:
case1_solver_np.py (MD5 519E6FD21FA9D1D2C22F111A4D8F2337) and
inspection_exp1_samepose_20261031/code/enumerate_branches.py (BASE_POS, BASE_QUAT,
CAMERA_POS_IN_WRIST, CAMERA_QUAT, world_capsules, ray_capsule_hinge).
"""
from __future__ import annotations
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Never write __pycache__ next to the original modules (case1_solver_np.py, c5_geometry.py) that
# these scripts import from the experiment folders.
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('C5_ROOT', HERE.parents[1]))
OUT_ROOT = Path(os.environ.get('C5_OUT', HERE.parent / 'outputs'))
# v4 files needed by the scripts. Default = the minimal copy shipped in this package (v4_min/, same
# relative layout as the earlier manuscript-data folder, byte-identical files),
# so the scripts do not need the whole v4 manuscript folder. C5_V4 may point to a full v4 folder.
V4 = Path(os.environ.get('C5_V4', HERE.parent / 'v4_min'))

EXP1 = ROOT / 'inspection_exp1_samepose_20261031'
EXP2 = ROOT / 'inspection_exp2_selfocclusion_20261031'
EXP3 = ROOT / 'inspection_exp3_shadow_20261031'
EXP4 = ROOT / 'inspection_exp4geom_20261105'
FIGDATA = V4 / 'paper' / 'figures' / 'data'
FIGSRC = V4 / 'paper' / 'figures' / 'src'

# Exp4 (held-out) inputs
E4_CASES = EXP4 / 'results' / 'finalval2_cases.json'
E4_GEOM = EXP4 / 'results' / 'finalval2_geom.json'
E4_RENDER = EXP4 / 'results' / 'c5_finalval2_render.json'
E4_CAND = FIGDATA / 'candidates.csv'
# Exp2/3 (development) inputs
E2_CASES = EXP2 / 'results' / 'exp2_cases.json'
E3_CASES = EXP3 / 'results' / 'exp3_cases.json'
E3_RESULTS = EXP3 / 'results' / 'exp3_results_c5.json'
E3_FK = EXP3 / 'results' / 'exp3_fk.json'
E3_FILL = EXP3 / 'results' / 'exp3_collision_fill.json'
E23_4WAY = EXP4 / 'results' / 'geom_4way_dev.json'


def solver_dir() -> Path:
    for p in [ROOT / 'shadow_avoidance_demo_20260717' / 'code',
              V4 / 'paper' / 'evidence' / 'robot arm UR5' / 'robot arm UR5' / 'self-occlusion' / 'code' / 'code']:
        if (p / 'case1_solver_np.py').is_file():
            return p
    hit = next((V4 / 'paper' / 'evidence').rglob('case1_solver_np.py'), None)
    if hit is None:
        raise FileNotFoundError('case1_solver_np.py not found below ' + str(ROOT))
    return hit.parent


sys.path.insert(0, str(solver_dir()))
import case1_solver_np as K  # noqa: E402  (pure numpy, __main__-guarded)

# --- world placement and camera extrinsic, copied from enumerate_branches.py L31-34 ---
BASE_POS = np.array([0.0, 0.05, 0.79])
BASE_QUAT_WXYZ = [-0.70710677, 0.0, 0.0, 0.70710677]
CAMERA_POS_IN_WRIST = np.array([0.0, 0.0, 0.05])
CAMERA_QUAT_WXYZ = [0.0, 1.0, 0.0, 0.0]
OCC_MARGIN = 0.01          # generate_exp2_cases.py L47
JOINT_TOL = 0.002          # finalval2_fkgeom_mesh.py / run_exp2_standalone.py
BOX_HALF = np.array([0.0449, 0.0568, 0.0192])


def _H(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


def _R_wxyz(q):
    """enumerate_branches.R_wxyz: scipy Rotation (normalises the quaternion)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


T_BASE_WORLD = _H(_R_wxyz(BASE_QUAT_WXYZ), BASE_POS)
T_CAM_IN_WRIST = _H(_R_wxyz(CAMERA_QUAT_WXYZ), CAMERA_POS_IN_WRIST)


def wrist_frame(q):
    T = T_BASE_WORLD.copy()
    for i in range(6):
        T = T @ K._CONST[i] @ K._Rz(q[i])
    return T


def camera_pose(q):
    """World 4x4 camera pose, as enumerate_branches.camera_pose."""
    return wrist_frame(q) @ T_CAM_IN_WRIST


def world_links(q):
    pts, _, _ = K.fk(q)
    return np.array([(T_BASE_WORLD @ np.r_[p, 1.0])[:3] for p in pts])


def world_capsules(q):
    pts, _, _ = K.fk(q)
    out = []
    for name, p0, p1, r in K._caps(pts):
        out.append((name, (T_BASE_WORLD @ np.r_[p0, 1.0])[:3], (T_BASE_WORLD @ np.r_[p1, 1.0])[:3], r))
    return out


def ray_capsule_hinge(r0, r1, caps, margin=OCC_MARGIN, skip=()):
    """Max over capsules of max(0, r+m-d)^2 (enumerate_branches.ray_capsule_hinge)."""
    worst = 0.0
    for name, p0, p1, r in caps:
        if name in skip:
            continue
        d = K._seg(np.asarray(r0, float), np.asarray(r1, float), p0, p1)
        worst = max(worst, max(0.0, r + margin - d) ** 2)
    return worst


def grid9(c):
    """9x9 bilinear grid over 4 top corners, same order as c5_geometry.samples."""
    a, b, d, e = [np.asarray(x, float) for x in c]
    return np.array([(1 - u) * (1 - v) * a + (1 - u) * v * b + u * (1 - v) * d + u * v * e
                     for u in np.linspace(0, 1, 9) for v in np.linspace(0, 1, 9)])


def light_dir_world(az, el):
    """Unit vector from the light toward the scene, world frame.

    /ur5/DistantLight is a child of /ur5 (rotated 90 deg about z), so the stored
    az/el are in the robot base frame; same as c5_geometry.direction()."""
    a, b = np.radians([az, el])
    return np.array([np.cos(b) * np.sin(a), np.cos(b) * np.cos(a), -np.sin(b)]) @ T_BASE_WORLD[:3, :3].T


# --- I/O helpers ---
def read_json(p: Path):
    return json.loads(Path(p).read_text(encoding='utf8'))


def write_json(p: Path, obj):
    """Atomic: write to <name>.tmp in the same folder, then os.replace (no half-written file on a crash)."""
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=float) + '\n', encoding='utf8')
    os.replace(tmp, p)


def append_jsonl(p: Path, obj):
    """One JSON object per line, flushed and fsynced; used for timing logs that must survive restarts."""
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'a', encoding='utf8') as f:
        f.write(json.dumps(obj, default=float) + '\n'); f.flush(); os.fsync(f.fileno())


def read_jsonl(p: Path):
    p = Path(p)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding='utf8').splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:   # a line cut by a crash is ignored, never half-parsed
            pass
    return out


def ensure_pxr():
    """Make `pxr` importable. In Isaac Sim's python.sh, pxr is usable only after SimulationApp has
    started; outside Isaac (plain usd-core) the import works directly. Returns the SimulationApp
    (call .close() at the end) or None. Must be called before importing c5_geometry."""
    try:
        from pxr import Sdf  # noqa: F401
        return None
    except Exception:
        pass
    from isaacsim import SimulationApp
    kit = SimulationApp({'headless': True})
    from pxr import Sdf  # noqa: F401  (raises if still unavailable)
    return kit


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def host_info() -> dict:
    import platform
    info = {'python': sys.version.split()[0], 'platform': platform.platform(),
            'processor': platform.processor(), 'machine': platform.machine(),
            'numpy': np.__version__, 'cpu_count': os.cpu_count()}
    try:
        import scipy; info['scipy'] = scipy.__version__
    except Exception:
        info['scipy'] = None
    # Do not import pxr here: in Isaac's python it must not be imported before SimulationApp starts.
    pxr = sys.modules.get('pxr.Usd')
    info['usd'] = str(pxr.GetVersion()) if pxr is not None else None
    info['simulation_app_loaded'] = 'isaacsim' in sys.modules
    try:  # CPU model and GPU (Linux / NVIDIA); missing tools are recorded as None
        info['cpu_model'] = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), None)
    except Exception:
        info['cpu_model'] = None
    try:
        import subprocess
        info['gpu'] = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                                     capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        info['gpu'] = None
    try:
        info['cpu_governor'] = Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor').read_text().strip()
    except Exception:
        info['cpu_governor'] = None
    info['thread_env'] = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    return info


class Timer:
    """perf_counter_ns wall-clock timer; record() returns milliseconds."""
    def __init__(self, sync=None):
        self.sync = sync  # optional callable, e.g. a GPU synchronisation, run before start and stop

    def __enter__(self):
        if self.sync: self.sync()
        self.t0 = time.perf_counter_ns(); return self

    def __exit__(self, *a):
        if self.sync: self.sync()
        self.ms = (time.perf_counter_ns() - self.t0) / 1e6


def summarise(ms):
    a = np.asarray(ms, float)
    if a.size == 0:
        return {'n': 0}
    return {'n': int(a.size), 'median_ms': float(np.median(a)), 'p25_ms': float(np.percentile(a, 25)),
            'p75_ms': float(np.percentile(a, 75)), 'min_ms': float(a.min()), 'max_ms': float(a.max()),
            'mean_ms': float(a.mean()), 'sum_ms': float(a.sum())}
