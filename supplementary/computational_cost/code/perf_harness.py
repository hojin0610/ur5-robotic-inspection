# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: perf_harness.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T20/T21 PERF-MATCHED stage-timing harness (i9-14900KF / RTX 4070 Ti).

Measures, on the SAME placement+candidates+lighting, the wall-clock of every
pipeline stage so A_optical and A_total can be computed from matched ranges.

Stages (sub-granular; paper may group them):
  t_ik_multistart   : 181 multi-start least_squares to the 6D camera pose   [numpy]
  t_cluster_refine  : geometry clustering + per-cluster refine + feasibility [numpy]
  t_capsule_O       : capsule occlusion proxy O (+collision proxy) per branch [numpy]
  t_elig_collision  : PhysX overlap eligibility (collision/target-contact)    [Isaac]
  t_mesh_prep       : world-space visual-triangle extraction per branch       [Isaac]
  t_mesh_shadow_S   : mesh blocking-ratio S over 9x9 top grid per branch       [Isaac]
  t_selection       : 4-way argmin selection (pose/occ/shadow/full)           [numpy]
  t_render_vis      : robot-visible render (256 subframes x REPEATS) per branch[RTX]
  t_render_hid      : robot-hidden reference M0 (shared per placement,cond)    [RTX]
  t_image           : V/D evaluation (combine) per branch                     [numpy]

Reproduction checks vs frozen originals:
  O   vs finalval2_cases.json occ_proxy
  S   vs finalval2_geom.json  shadow_mesh_ratio[cond]
  V,D vs c5_finalval2_render.json
Functions are copied VERBATIM from the original scripts (finalval2_fkgeom_mesh.py,
c5_render.py, generate_exp2_cases.py) so the timed workload is identical.

Run: $ISAAC_SIM/python.sh perf_harness.py [case_id=h000] [out.json]
Writes NOTHING to the experiment tree; output JSON path is under this folder.
"""
import json, sys, time, statistics
from pathlib import Path

CASE = sys.argv[1] if len(sys.argv) > 1 else 'h000'
OUTJSON = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / f'pilot_timing_{CASE}.json'

E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
E2 = Path(ARCHIVE + '/inspection_exp2_selfocclusion_20261031')
STAGE = Path(ARCHIVE + '/inspection_exp4geom_20261105/scene/c5_target_override.usda')
TARGET = '/ur5/Cube'; DLIGHT = '/ur5/DistantLight'
CAMERA = '/ur5/wrist_3_link/Camera'; EXTERNAL = '/Replicator/Camera_Xform/Camera'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
ADJ = {('base_link', 'shoulder_link'), ('shoulder_link', 'upper_arm_link'), ('upper_arm_link', 'forearm_link'), ('forearm_link', 'wrist_1_link'), ('wrist_1_link', 'wrist_2_link'), ('wrist_2_link', 'wrist_3_link')}
POS_TOL = 0.001; ROT_TOL = 0.1; JOINT_TOL = 0.002; GRID = 9; FAR = 5.0; CONDS = ['G1', 'S1']
BUDGET = 256; REPEATS = 2; DARKEN_FLOOR = 0.03; MIN_OVERLAP_PX = 500; MIN_ROBOT_PX = 200

# numpy IK/proxy modules (import-safe, main()-guarded). Must import BEFORE SimulationApp
# so scipy/numpy load cleanly; they launch no Isaac.
sys.path.insert(0, str(E4G / 'code'))
sys.path.insert(0, str(E2 / 'code'))
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import generate_exp2_cases as G   # -> imports enumerate_branches as EB -> case1_solver_np as K
EB = G.EB; K = EB.K
from geom_proxy import az_el_to_dir as gp_az_el_to_dir
from tri_dist import seg_tris_intersect
from light_frame import parent_rotation, world_light_dir

cases = {c['case_id']: c for c in json.loads((E4G / 'results/finalval2_cases.json').read_text())['cases']}
geom = json.loads((E4G / 'results/finalval2_geom.json').read_text())
rend = {(r['case_id'], r['condition'], r['branch_index']): r for r in json.loads((E4G / 'results/c5_finalval2_render.json').read_text())['results']}
case = cases[CASE]
tx, ty = case['target_xy']; tz = case['target_z']; yaw = case['target_yaw_deg']
q_start = np.asarray(case['q_start_rad'], float)

# ---------- timing helper ----------
def timeit(fn, warmup=1, repeats=3):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return ts

def stat(ts):
    return {'mean': statistics.mean(ts), 'median': statistics.median(ts), 'sd': (statistics.stdev(ts) if len(ts) > 1 else 0.0),
            'min': min(ts), 'max': max(ts), 'n': len(ts), 'all': ts}

T = {}   # timing results
RC = {}  # reproduction checks

# ====================================================================
# PHASE A — numpy-only stages (no Isaac). t_IK, t_cluster, t_capsule_O.
# ====================================================================
Tcase = G.T_case(tx, ty, case['working_distance_m'])

def residual(q):
    A = EB.camera_pose(q)
    d = np.r_[A[:3, 3] - Tcase[:3, 3], Rotation.from_matrix(Tcase[:3, :3].T @ A[:3, :3]).as_rotvec()]
    return np.r_[d[:3] / POS_TOL, d[3:] / np.deg2rad(ROT_TOL)]

def ik_multistart(rng):
    seeds = [q_start] + [rng.uniform(-np.pi, np.pi, 6) for _ in range(G.N_SEEDS)]
    sols = []
    for s in seeds:
        fit = least_squares(residual, s, bounds=(K._QMIN, K._QMAX), max_nfev=120, ftol=1e-11, xtol=1e-11, gtol=1e-11)
        sols.append(fit.x)
    return sols

def cluster_refine(sols):
    clusters = []
    for q in sols:
        L = np.asarray(EB.world_links(q))
        for c in clusters:
            if np.max(np.abs(L - c['L'])) < G.CLUSTER_M:
                c['members'].append(q); break
        else:
            clusters.append({'L': L, 'members': [q]})
    branches = []
    for c in clusters:
        rep = min(c['members'], key=lambda q: np.max(np.abs(q)))
        fit = least_squares(residual, rep, bounds=(K._QMIN, K._QMAX), max_nfev=400, ftol=1e-13, xtol=1e-13, gtol=1e-13)
        q = fit.x; dp, dr = G.pose_err(q, Tcase)
        lim = bool(np.all(q >= K._QMIN - 1e-6) and np.all(q <= K._QMAX + 1e-6))
        if dp < POS_TOL and dr < ROT_TOL and lim:
            branches.append({'q': q, 'dp': dp, 'dr': dr})
    return branches

# time IK multistart (fresh rng each repeat for identical workload)
_sols_holder = {}
def _ik(): _sols_holder['s'] = ik_multistart(np.random.default_rng(5050))
T['t_ik_multistart'] = stat(timeit(_ik, warmup=1, repeats=3))
sols = _sols_holder['s']
_br_holder = {}
def _cl(): _br_holder['b'] = cluster_refine(sols)
T['t_cluster_refine'] = stat(timeit(_cl, warmup=1, repeats=3))
gen_branches = _br_holder['b']

# capsule O (+coll) on the STORED branch q's (so O is comparable to stored occ_proxy)
corners_np = G.top_corners(tx, ty, yaw)
stored_q = [np.asarray(b['q_rad'], float) for b in case['branches']]
def _capO():
    for q in stored_q:
        G.proxies(q, corners_np)
T['t_capsule_O_allbranches'] = stat(timeit(_capO, warmup=1, repeats=5))
# reproduction: O
O_repro = []
for i, q in enumerate(stored_q):
    occ, coll = G.proxies(q, corners_np)
    O_repro.append({'branch': i, 'O_recomputed': occ, 'O_stored': case['branches'][i]['occ_proxy'],
                    'O_absdiff': abs(occ - case['branches'][i]['occ_proxy'])})
RC['capsule_O'] = O_repro

# ====================================================================
# PHASE B — Isaac stages. Launch SimulationApp ONCE.
# ====================================================================
from isaacsim import SimulationApp
kit = SimulationApp({'headless': True})
import carb.settings, omni.timeline, omni.usd
import omni.replicator.core as rep
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.types import ArticulationAction
from pxr import Gf, PhysicsSchemaTools, Sdf, Semantics, Usd, UsdGeom

def az_el_quat(az, el):
    az, el = np.deg2rad([az, el]); d = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)])
    src = np.array([0., 0., -1.]); ax = np.cross(src, d); n = np.linalg.norm(ax)
    if n < 1e-10: return Gf.Quatd(1, 0, 0, 0)
    ax /= n; h = np.arccos(np.clip(np.dot(src, d), -1, 1)) / 2
    return Gf.Quatd(float(np.cos(h)), *(ax * np.sin(h)))

s = carb.settings.get_settings()
INT = {'/rtx/rendermode': 'RealTimePathTracing', '/rtx/post/histogram/enabled': False, '/rtx/rtpt/cached/enabled': False, '/physics/updateToUsd': True}
for k, v in INT.items():
    (s.set_string if isinstance(v, str) else s.set_bool)(k, v)
rep.orchestrator.set_capture_on_play(False)
t_stage0 = time.perf_counter()
open_stage(str(STAGE))
while is_stage_loading():
    kit.update()
for _ in range(30):
    kit.update()
T['t_stage_open'] = time.perf_counter() - t_stage0
stage = omni.usd.get_context().get_stage()
for p in ['/ur5/wrist_3_link/InspectionLight', '/World/case1_light']:
    pr = stage.GetPrimAtPath(p)
    if pr and pr.GetAttribute('inputs:intensity'):
        pr.GetAttribute('inputs:intensity').Set(0.0)
for cp2 in (CAMERA, EXTERNAL):
    pr = stage.GetPrimAtPath(cp2); pr.CreateAttribute('omni:rtx:autoExposure:enabled', Sdf.ValueTypeNames.Bool).Set(False)
    for n, v in [('exposure:time', 0.02), ('exposure:fStop', 5.0), ('exposure:responsivity', 1.1026709)]:
        pr.CreateAttribute(n, Sdf.ValueTypeNames.Float).Set(v)
rvis = []
for link in LINKS:
    for ch in stage.GetPrimAtPath('/ur5/' + link).GetChildren():
        if ch.GetName() not in ('Camera', 'InspectionLight') and ch.IsActive() and UsdGeom.Imageable(ch):
            rvis.append(ch.GetPath().pathString)
for p in rvis:
    sem = Semantics.SemanticsAPI.Apply(stage.GetPrimAtPath(p), 'Semantics'); sem.CreateSemanticTypeAttr().Set('class'); sem.CreateSemanticDataAttr().Set('ur5_robot')
_tr = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(TARGET)))
OR_, OS_ = _tr.GetRotation(), _tr.GetScale()
xc0 = UsdGeom.XformCache(Usd.TimeCode.Default())
parent_R = parent_rotation(np.array(xc0.GetLocalToWorldTransform(stage.GetPrimAtPath(DLIGHT).GetParent())).reshape(4, 4))
omni.timeline.get_timeline_interface().play()
for _ in range(40):
    kit.update()
for _ in range(4):
    s.set_bool('/rtx/rtpt/cached/enabled', False)
    for _ in range(5):
        kit.update()
mism = [k for k in INT if s.get(k) != INT[k]]
robot = SingleArticulation(prim_path='/ur5', name='c5r'); robot.initialize(); dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()
wr = rep.create.render_product(CAMERA, (512, 512), force_new=True, name='C5W'); ex = rep.create.render_product(EXTERNAL, (480, 360), force_new=True, name='C5E')
wr_rgb = rep.AnnotatorRegistry.get_annotator('rgb'); wr_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False}); ex_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
wr_rgb.attach(wr); wr_seg.attach(wr); ex_seg.attach(ex)

# ---- render helpers (verbatim from c5_render.py) ----
def settle(n):
    for _ in range(n):
        kit.update()
def lum(rgb):
    x = np.asarray(rgb, np.float32)[:, :, :3] / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
def segm(an, lab):
    sd = an.get_data()
    if not (isinstance(sd, dict) and sd.get('data') is not None): return None
    labels = sd.get('info', {}).get('idToLabels', {}); ids_ = [int(k) for k, v in labels.items() if lab in str(v)]; arr = np.squeeze(np.asarray(sd['data']))
    return np.isin(arr, ids_) if ids_ else np.zeros(arr.shape, bool)
def cap():
    for _ in range(max(4, BUDGET // 64)):
        rep.orchestrator.step(rt_subframes=64, pause_timeline=False)
    tm = segm(wr_seg, 'target_cube'); erm = segm(ex_seg, 'ur5_robot'); rgb = np.asarray(wr_rgb.get_data())[:, :, :3].astype(np.uint8)
    return rgb, tm, (int(erm.sum()) if erm is not None else None), (tm is not None and erm is not None)
def warm():
    for _ in range(8):
        settle(6); r = cap()
        if r[3] and r[1] is not None and int(r[1].sum()) > 1000:
            return
def move(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())
def setlights(lights):
    stage.GetPrimAtPath(DLIGHT).GetAttribute('inputs:intensity').Set(0.0)
    for lt in lights:
        if lt['type'] == 'distant':
            d = stage.GetPrimAtPath(DLIGHT); d.GetAttribute('xformOp:orient').Set(az_el_quat(lt['az'], lt['el'])); d.GetAttribute('inputs:intensity').Set(float(lt['intensity']))
def render_vis(q):
    robot.set_joint_positions(q); robot.apply_action(ArticulationAction(joint_positions=q)); sim.update_articulations_kinematic(); settle(30); sim.update_articulations_kinematic(); settle(6)
    settle(6); _ = cap(); caps = [cap() for _ in range(REPEATS)]
    return caps[0][1], np.stack([lum(c[0]) for c in caps]).mean(0), np.stack([lum(c[0]) for c in caps]), caps[0][2], all(c[3] for c in caps)
def render_hid():
    prev = {}
    for p in rvis:
        a = UsdGeom.Imageable(stage.GetPrimAtPath(p)).GetVisibilityAttr(); prev[p] = (bool(a.HasAuthoredValueOpinion()), a.Get()); a.Set(UsdGeom.Tokens.invisible)
    settle(14)
    for _ in range(8):
        settle(6); rr = cap()
        if rr[3] and rr[1] is not None and int(rr[1].sum()) > 1000:
            break
    caps = [cap() for _ in range(REPEATS)]
    for p in rvis:
        a = UsdGeom.Imageable(stage.GetPrimAtPath(p)).GetVisibilityAttr(); au, va = prev[p]; a.Set(va) if au else a.Clear()
    settle(6)
    return caps[0][1], np.stack([lum(c[0]) for c in caps]).mean(0), np.stack([lum(c[0]) for c in caps]), caps[0][2], all(c[3] for c in caps)
def combine(m0, y0, y0s, eh, hs, m1, y1, y1s, ev, vs):
    seg_ok = hs and vs; ov = (m0 & m1) if (m0 is not None and m1 is not None) else None; opx = int(ov.sum()) if ov is not None else 0
    st = 'ok'
    if not seg_ok: st = 'bad_seg'
    elif ev is None or ev < MIN_ROBOT_PX: st = 'robot_not_in_ext'
    elif eh != 0: st = 'stale_toggle'
    elif opx < MIN_OVERLAP_PX: st = 'insufficient_overlap'
    elif m1 is not None and int(m1.sum()) > MIN_OVERLAP_PX and opx < 0.8 * int(m1.sum()): st = 'stale_target_mismatch'
    V = float(opx / m0.sum()) if (m0 is not None and m0.any()) else None
    res = {'measurable': st == 'ok', 'status': st, 'V': V, 'overlap_px': opx, 'm1_px': int(m1.sum()) if m1 is not None else None}
    if st == 'ok':
        noise = float(np.percentile(np.maximum(np.max(np.abs(y0s - y0), 0), np.max(np.abs(y1s - y1), 0))[ov], 99)); tau = max(DARKEN_FLOOR, 3 * noise)
        res.update({'tau': tau, 'darkening': float((ov & ((y0 - y1) > tau)).sum() / opx)})
    else:
        res.update({'tau': None, 'darkening': None})
    return res

# ---- geometry helpers (verbatim from finalval2_fkgeom_mesh.py) ----
def link_origins():
    xf = UsdGeom.XformCache(Usd.TimeCode.Default()); out = []
    for lk in LINKS:
        t = Gf.Transform(xf.GetLocalToWorldTransform(stage.GetPrimAtPath('/ur5/' + lk))).GetTranslation(); out.append([float(t[0]), float(t[1]), float(t[2])])
    return out
def top_corners_isaac():
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]); bb = cache.ComputeWorldBound(stage.GetPrimAtPath(TARGET)); m = bb.GetMatrix(); rng = bb.GetRange(); mn, mx = rng.GetMin(), rng.GetMax(); zt = mx[2]
    return [[float(p[0]), float(p[1]), float(p[2])] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for p in [m.Transform(Gf.Vec3d(x, y, zt))]]
def visual_tris():
    cache = UsdGeom.XformCache(Usd.TimeCode.Default()); V0 = []; V1 = []; V2 = []
    for link in LINKS:
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/ur5/' + link), Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or 'collision' in prim.GetPath().pathString.lower(): continue
            img = UsdGeom.Imageable(prim)
            if str(img.ComputePurpose()) in ('proxy', 'guide') or str(img.ComputeVisibility()) == 'invisible': continue
            m = UsdGeom.Mesh(prim); pts = m.GetPointsAttr().Get(); fvc = m.GetFaceVertexCountsAttr().Get(); fvi = m.GetFaceVertexIndicesAttr().Get()
            if not pts or not fvc: continue
            Mm = cache.GetLocalToWorldTransform(prim); P = np.array([list(Mm.Transform(Gf.Vec3d(p[0], p[1], p[2]))) for p in pts])
            idx = list(fvi); off = 0
            for c in fvc:
                for k in range(1, c - 1):
                    V0.append(P[idx[off]]); V1.append(P[idx[off + k]]); V2.append(P[idx[off + k + 1]])
                off += c
    return np.array(V0), np.array(V1), np.array(V2)
def mesh_shadow_ratio(V0, V1, V2, grid, lights):
    best = 0.0
    for lt in lights:
        em, _ = world_light_dir(gp_az_el_to_dir, lt['az'], lt['el'], parent_R)
        blk = sum(1 for p in grid if len(V0) and bool(seg_tris_intersect(p - FAR * em, p, V0, V1, V2).any()))
        best = max(best, blk / len(grid))
    return best
def collision_detail():
    shapes = []
    for link in LINKS:
        root = stage.GetPrimAtPath('/ur5/' + link + '/collisions')
        if root.IsValid():
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Gprim):
                    shapes.append((link, prim.GetPath().pathString))
    iface = __import__('omni.physx', fromlist=['get_physx_scene_query_interface']).get_physx_scene_query_interface(); sh, eh, tgt, er = [], [], 0, 0
    for link, sp in shapes:
        hits = []
        def on_hit(h):
            hits.append((str(getattr(h, 'rigid_body', '')), str(getattr(h, 'collision', '')))); return True
        try:
            enc = PhysicsSchemaTools.encodeSdfPath(Sdf.Path(sp)); iface.overlap_shape(enc[0], enc[1], on_hit, False)
        except Exception:
            er += 1; continue
        for rb, col in hits:
            other = rb or col
            if TARGET in other or '/Cube' in other:
                tgt += 1; continue
            ol = next((l for l in LINKS if f'/ur5/{l}' in other), None)
            if ol:
                if ol != link and (link, ol) not in ADJ and (ol, link) not in ADJ:
                    sh.append([link, ol])
            elif '/ur5' not in other and not (link == 'base_link' and 'table' in other.lower()):
                eh.append([link, other])
    return sh, eh, tgt, er

# ---- place target, set joints helper ----
def set_branch(q_reordered):
    robot.set_joint_positions(q_reordered); robot.apply_action(ArticulationAction(joint_positions=q_reordered)); sim.update_articulations_kinematic()
    for _ in range(16): kit.update()
    sim.update_articulations_kinematic()
    for _ in range(4): kit.update()

s.set_bool('/physics/updateToUsd', True)
move(tx, ty, tz, yaw); settle(8); warm()
corners_isaac = top_corners_isaac()
c00, c01, c10, c11 = [np.asarray(x, float) for x in corners_isaac]; us = np.linspace(0, 1, GRID)
grid = [((1 - u) * (1 - v) * c00 + (1 - u) * v * c01 + u * (1 - v) * c10 + u * v * c11) for u in us for v in us]

nb = len(case['branches'])
# per-branch Isaac geometry timing (set joints once per branch, then time stages)
T['per_branch'] = []
S_repro = []
for bi in range(nb):
    qJ = np.asarray(case['branches'][bi]['q_rad'], np.float32)
    set_branch(qJ[reorder])
    # eligibility (collision) timing
    t_el = stat(timeit(lambda: collision_detail(), warmup=1, repeats=3))
    # mesh prep timing
    _mh = {}
    def _mp(): _mh['v'] = visual_tris()
    t_mp = stat(timeit(_mp, warmup=1, repeats=3))
    V0, V1, V2 = _mh['v']
    # mesh shadow S timing (per condition)
    t_sh = {}; s_val = {}
    for cond in CONDS:
        lights = case['conditions'][cond]['lights']
        t_sh[cond] = stat(timeit(lambda: mesh_shadow_ratio(V0, V1, V2, grid, lights), warmup=1, repeats=3))
        s_val[cond] = round(mesh_shadow_ratio(V0, V1, V2, grid, lights), 4)
        stored_S = geom[CASE]['branches'][str(bi)]['shadow_mesh_ratio'][cond]
        S_repro.append({'branch': bi, 'cond': cond, 'S_recomputed': s_val[cond], 'S_stored': stored_S, 'S_absdiff': abs(s_val[cond] - stored_S)})
    T['per_branch'].append({'branch': bi, 't_elig_collision': t_el, 't_mesh_prep': t_mp, 't_mesh_shadow_S': t_sh})
RC['mesh_S'] = S_repro

# ---- render timing per condition ----
T['render'] = {}
VD_repro = []
for cond in CONDS:
    setlights(case['conditions'][cond]['lights']); settle(10); warm()
    # render_vis per branch (timed: 1 warm + 2 repeats)
    vis_times = {}; vis_data = {}
    for bi in range(nb):
        q = np.asarray(case['branches'][bi]['q_rad'], np.float32)[reorder]
        _vh = {}
        def _rv(): _vh['r'] = render_vis(q)
        vis_times[bi] = stat(timeit(_rv, warmup=1, repeats=2))
        vis_data[bi] = _vh['r']
    # render_hid once (shared), timed
    _hh = {}
    def _rh(): _hh['r'] = render_hid()
    t_hid = stat(timeit(_rh, warmup=1, repeats=2))
    m0, y0, y0s, eh, hs = _hh['r']
    # image eval (combine) per branch, timed
    img_times = {}
    for bi in range(nb):
        m1, y1, y1s, ev, vs = vis_data[bi]
        def _im(): combine(m0, y0, y0s, eh, hs, m1, y1, y1s, ev, vs)
        img_times[bi] = stat(timeit(_im, warmup=1, repeats=5))
        r = combine(m0, y0, y0s, eh, hs, m1, y1, y1s, ev, vs)
        st = rend.get((CASE, cond, bi))
        VD_repro.append({'branch': bi, 'cond': cond, 'V_recomputed': (round(r['V'], 4) if r['V'] is not None else None),
                         'V_stored': (round(st['V'], 4) if st and st.get('V') is not None else None),
                         'D_recomputed': (round(r['darkening'], 4) if r['darkening'] is not None else None),
                         'D_stored': (round(st['darkening'], 4) if st and st.get('darkening') is not None else None),
                         'status_recomputed': r['status'], 'status_stored': (st['status'] if st else None)})
    T['render'][cond] = {'t_render_vis_per_branch': vis_times, 't_render_hid_shared': t_hid, 't_image_per_branch': img_times}
RC['render_VD'] = VD_repro

# ---- selection timing (numpy, trivial) ----
def selection():
    elig = list(range(nb))
    dstart = {bi: float(geom[CASE]['branches'][str(bi)].get('dist_start_rad', 9e9)) for bi in elig}
    occp = {bi: float(geom[CASE]['branches'][str(bi)].get('occ_proxy', 9e9)) for bi in elig}
    for cond in CONDS:
        shp = {bi: float(geom[CASE]['branches'][str(bi)].get('shadow_mesh_ratio', {}).get(cond, 9e9)) for bi in elig}
        _ = {'pose': min(elig, key=lambda bi: (dstart[bi], bi)), 'occ': min(elig, key=lambda bi: (occp[bi], bi)),
             'shadow': min(elig, key=lambda bi: (shp[bi], bi)), 'full': min(elig, key=lambda bi: (occp[bi] > 1e-9, shp[bi], bi))}
T['t_selection'] = stat(timeit(selection, warmup=2, repeats=20))

out = {'case': CASE, 'target_xy': [tx, ty], 'target_yaw_deg': yaw, 'working_distance_m': case['working_distance_m'],
       'n_branches': nb, 'conds': CONDS, 'budget': BUDGET, 'repeats': REPEATS,
       'settings_mismatches': mism, 'stage': str(STAGE),
       'env': {'cpu': 'i9-14900KF', 'gpu': 'RTX 4070 Ti', 'driver': '595.99.02', 'os': 'Ubuntu 24.04.4', 'rendermode': 'RealTimePathTracing',
               'wrist_res': [512, 512], 'external_res': [480, 360]},
       'timings': T, 'reproduction': RC}
OUTJSON.write_text(json.dumps(out, indent=2, default=str) + '\n')
print('[perf] wrote', OUTJSON, flush=True)

# brief console summary
def _m(d): return d['mean'] if isinstance(d, dict) and 'mean' in d else None
print(f"[perf] {CASE} nb={nb}", flush=True)
print(f"[perf] t_ik_multistart={_m(T['t_ik_multistart']):.3f}s t_cluster_refine={_m(T['t_cluster_refine']):.3f}s t_capsule_O(all)={_m(T['t_capsule_O_allbranches']):.4f}s", flush=True)
print(f"[perf] O max|diff|={max(x['O_absdiff'] for x in RC['capsule_O']):.2e}  S max|diff|={max(x['S_absdiff'] for x in RC['mesh_S']):.4f}", flush=True)
vd_bad = [x for x in RC['render_VD'] if x['V_stored'] is not None and x['V_recomputed'] is not None and abs(x['V_recomputed']-x['V_stored'])>0.01]
print(f"[perf] render reproduced: {len(RC['render_VD'])} obs, V mismatches(>0.01)={len(vd_bad)}", flush=True)
for cond in CONDS:
    vt = [T['render'][cond]['t_render_vis_per_branch'][bi]['mean'] for bi in range(nb)]
    print(f"[perf] {cond} render_vis/branch mean={statistics.mean(vt):.2f}s  render_hid={T['render'][cond]['t_render_hid_shared']['mean']:.2f}s  image/branch~{T['render'][cond]['t_image_per_branch'][0]['mean']*1000:.1f}ms", flush=True)
kit.close()
print('[perf] DONE', flush=True)
