# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: geom_timing_all.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T20/T21 geometry-stage timing over ALL finalval2 25x8 configs, with mesh-prep
DECOMPOSITION so t_geometry can be reported both as-implemented and ray-test-only.
No render (separated from render timing to avoid contamination). Also re-validates
S (mesh shadow) reproduction across all 25 cases. Run after any render job finishes.

Decomposition of visual_tris():
  t_usd_read   : USD traversal + GetPointsAttr().Get() + GetLocalToWorldTransform (no vert transform)
  t_py_xform   : per-vertex Python Gf.Transform loop (the frozen-pipeline bottleneck)
  t_np_xform   : optimized numpy batch transform of the SAME points (achievable)
  t_raytest_S  : mesh_shadow_ratio over 9x9 grid given V0,V1,V2 (per cond)
Run: $ISAAC_SIM/python.sh geom_timing_all.py [out.json]
"""
import json, sys, time, statistics
from pathlib import Path
import numpy as np
OUTJSON = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / 'geom_timing_all.json'
E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
E2 = Path(ARCHIVE + '/inspection_exp2_selfocclusion_20261031')
STAGE = Path(ARCHIVE + '/inspection_exp4geom_20261105/scene/c5_target_override.usda')
TARGET = '/ur5/Cube'; DLIGHT = '/ur5/DistantLight'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
ADJ = {('base_link', 'shoulder_link'), ('shoulder_link', 'upper_arm_link'), ('upper_arm_link', 'forearm_link'), ('forearm_link', 'wrist_1_link'), ('wrist_1_link', 'wrist_2_link'), ('wrist_2_link', 'wrist_3_link')}
GRID = 9; FAR = 5.0; CONDS = ['G1', 'S1']
sys.path.insert(0, str(E4G / 'code')); sys.path.insert(0, str(E2 / 'code'))
import generate_exp2_cases as G
EB = G.EB; K = EB.K
from geom_proxy import az_el_to_dir as gp_az_el_to_dir
from tri_dist import seg_tris_intersect
from light_frame import parent_rotation, world_light_dir
cases = json.loads((E4G / 'results/finalval2_cases.json').read_text())['cases']
geom = json.loads((E4G / 'results/finalval2_geom.json').read_text())

def rep3(fn, warm=1, n=3):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return {'mean': statistics.mean(ts), 'median': statistics.median(ts), 'sd': (statistics.stdev(ts) if n > 1 else 0.0), 'min': min(ts), 'max': max(ts), 'n': n}

from isaacsim import SimulationApp
kit = SimulationApp({'headless': True})
import carb.settings, omni.timeline, omni.usd
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.types import ArticulationAction
from omni.physx import get_physx_scene_query_interface
from pxr import Gf, PhysicsSchemaTools, Sdf, Usd, UsdGeom
s = carb.settings.get_settings(); s.set_bool('/physics/updateToUsd', True)
open_stage(str(STAGE))
while is_stage_loading(): kit.update()
for _ in range(30): kit.update()
stage = omni.usd.get_context().get_stage()
_tr = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(TARGET)))
OR_, OS_ = _tr.GetRotation(), _tr.GetScale()
xc0 = UsdGeom.XformCache(Usd.TimeCode.Default())
parent_R = parent_rotation(np.array(xc0.GetLocalToWorldTransform(stage.GetPrimAtPath(DLIGHT).GetParent())).reshape(4, 4))
omni.timeline.get_timeline_interface().play()
for _ in range(40): kit.update()
robot = SingleArticulation(prim_path='/ur5', name='gt'); robot.initialize(); dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()

def move(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())

def top_corners():
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]); bb = cache.ComputeWorldBound(stage.GetPrimAtPath(TARGET)); m = bb.GetMatrix(); rng = bb.GetRange(); mn, mx = rng.GetMin(), rng.GetMax(); zt = mx[2]
    return [[float(p[0]), float(p[1]), float(p[2])] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for p in [m.Transform(Gf.Vec3d(x, y, zt))]]

def gather_meshes():
    """USD read only: return list of (localPts Nx3 np, 4x4 world matrix np, faceVtxCounts, faceVtxIdx)."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default()); out = []
    for link in LINKS:
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/ur5/' + link), Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or 'collision' in prim.GetPath().pathString.lower(): continue
            img = UsdGeom.Imageable(prim)
            if str(img.ComputePurpose()) in ('proxy', 'guide') or str(img.ComputeVisibility()) == 'invisible': continue
            m = UsdGeom.Mesh(prim); pts = m.GetPointsAttr().Get(); fvc = m.GetFaceVertexCountsAttr().Get(); fvi = m.GetFaceVertexIndicesAttr().Get()
            if not pts or not fvc: continue
            Mm = cache.GetLocalToWorldTransform(prim)
            out.append((np.array([[p[0], p[1], p[2]] for p in pts], float), np.array(Mm, float).reshape(4, 4), list(fvc), list(fvi)))
    return out

def tris_py(meshes):
    """frozen-pipeline per-vertex Python transform."""
    V0 = []; V1 = []; V2 = []
    for localpts, M4, fvc, fvi in meshes:
        Mm = Gf.Matrix4d(*M4.flatten().tolist())
        P = np.array([list(Mm.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))) for p in localpts])
        off = 0
        for c in fvc:
            for k in range(1, c - 1):
                V0.append(P[fvi[off]]); V1.append(P[fvi[off + k]]); V2.append(P[fvi[off + k + 1]])
            off += c
    return np.array(V0), np.array(V1), np.array(V2)

def tris_np(meshes):
    """optimized numpy batch transform (row-vector convention matches Gf: p' = p*M)."""
    V0 = []; V1 = []; V2 = []
    for localpts, M4, fvc, fvi in meshes:
        n = localpts.shape[0]; Ph = np.hstack([localpts, np.ones((n, 1))]); P = (Ph @ M4)[:, :3]
        off = 0
        for c in fvc:
            for k in range(1, c - 1):
                V0.append(P[fvi[off]]); V1.append(P[fvi[off + k]]); V2.append(P[fvi[off + k + 1]])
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
                if prim.IsA(UsdGeom.Gprim): shapes.append((link, prim.GetPath().pathString))
    iface = get_physx_scene_query_interface(); sh, eh, tgt, er = [], [], 0, 0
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
            if TARGET in other or '/Cube' in other: tgt += 1; continue
            ol = next((l for l in LINKS if f'/ur5/{l}' in other), None)
            if ol:
                if ol != link and (link, ol) not in ADJ and (ol, link) not in ADJ: sh.append([link, ol])
            elif '/ur5' not in other and not (link == 'base_link' and 'table' in other.lower()): eh.append([link, other])
    return sh, eh, tgt, er

def set_branch(qJ):
    robot.set_joint_positions(qJ[reorder]); robot.apply_action(ArticulationAction(joint_positions=qJ[reorder])); sim.update_articulations_kinematic()
    for _ in range(16): kit.update()
    sim.update_articulations_kinematic()
    for _ in range(4): kit.update()

DECOMP_SUBSET = {('h000', 0), ('h000', 2), ('h006', 4), ('h012', 0), ('h018', 3), ('h024', 0)}
records = []; decomp = []; S_bad = 0; S_maxdiff = 0.0
import traceback
for ci, c in enumerate(cases):
    cid = c['case_id']
    try:
        move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg'])
        for _ in range(6): kit.update()
        corners = top_corners(); c00, c01, c10, c11 = [np.asarray(x, float) for x in corners]; us = np.linspace(0, 1, GRID)
        grid = [((1 - u) * (1 - v) * c00 + (1 - u) * v * c01 + u * (1 - v) * c10 + u * v * c11) for u in us for v in us]
        for bi, b in enumerate(c['branches']):
            qJ = np.asarray(b['q_rad'], np.float32); set_branch(qJ)
            # cheap stages for ALL configs: collision eligibility + fast-mesh ray-test S
            t_coll = rep3(lambda: collision_detail(), warm=1, n=2)
            meshes = gather_meshes()
            V0, V1, V2 = tris_np(meshes)                 # fast build (identical tris to py path)
            t_S = {}; s_val = {}
            for cond in CONDS:
                lights = c['conditions'][cond]['lights']
                t_S[cond] = rep3(lambda: mesh_shadow_ratio(V0, V1, V2, grid, lights), warm=1, n=2)
                s_val[cond] = round(mesh_shadow_ratio(V0, V1, V2, grid, lights), 4)
                stored = geom[cid]['branches'][str(bi)]['shadow_mesh_ratio'][cond]
                dd = abs(s_val[cond] - stored); S_maxdiff = max(S_maxdiff, dd); S_bad += (dd > 1e-4)
            nverts = int(sum(mm[0].shape[0] for mm in meshes)); ntris = int(len(V0))
            records.append({'case': cid, 'branch': bi, 'n_verts': nverts, 'n_tris': ntris,
                            't_elig_collision': t_coll, 't_raytest_S': t_S, 'S_recomputed': s_val})
            # mesh-prep DECOMPOSITION only on subset (config-independent: same robot mesh)
            if (cid, bi) in DECOMP_SUBSET:
                _h = {}
                def _read(): _h['m'] = gather_meshes()
                t_read = rep3(_read, warm=1, n=3); meshes2 = _h['m']
                def _py(): _h['vpy'] = tris_py(meshes2)
                t_py = rep3(_py, warm=1, n=3)
                def _np(): _h['vnp'] = tris_np(meshes2)
                t_np = rep3(_np, warm=1, n=3)
                # verify py and np build identical triangles
                vpy = _h['vpy']; vnp = _h['vnp']
                maxd = float(np.max(np.abs(vpy[0] - vnp[0]))) if len(vpy[0]) and len(vnp[0]) else None
                decomp.append({'case': cid, 'branch': bi, 'n_verts': nverts, 'n_tris': ntris,
                               't_usd_read': t_read, 't_py_xform': t_py, 't_np_xform': t_np, 'py_vs_np_max_vert_absdiff': maxd})
        print(f'[gt] {ci+1}/{len(cases)} {cid} done', flush=True)
    except Exception:
        print(f'[gt] FAILED {cid}\n{traceback.format_exc()}', flush=True)

# capsule O timing (numpy) over all stored branches, once (very fast)
def capO_all():
    for c in cases:
        corners_np = G.top_corners(c['target_xy'][0], c['target_xy'][1], c['target_yaw_deg'])
        for b in c['branches']:
            G.proxies(np.asarray(b['q_rad'], float), corners_np)
t_capO = rep3(capO_all, warm=1, n=3)
n_configs = len(records)
t_capO_per = t_capO['mean'] / n_configs if n_configs else None

out = {'scope': 'geometry-stage timing over all finalval2 25x8; mesh-prep decomposed on subset; render separate',
       'n_configs': n_configs, 'conds': CONDS, 'grid': GRID,
       'S_reproduction': {'max_absdiff': S_maxdiff, 'n_mismatch_gt_1e-4': S_bad, 'n_obs': n_configs * len(CONDS)},
       't_capsule_O_all': t_capO, 't_capsule_O_per_config': t_capO_per,
       'mesh_prep_decomposition_subset': decomp,
       'env': {'cpu': 'i9-14900KF', 'gpu': 'RTX 4070 Ti', 'os': 'Ubuntu 24.04.4', 'note': 'no render; geometry CPU stages under SimulationApp; mesh built via numpy batch transform for all configs, decomposition (usd_read/py_xform/np_xform) on subset (config-independent mesh)'},
       'records': records}
OUTJSON.write_text(json.dumps(out, indent=2, default=str) + '\n')
print(f'[gt] wrote {OUTJSON}: {n_configs} configs; S max|diff|={S_maxdiff:.4f} mismatch={S_bad}', flush=True)
# summary
def col(key, sub=None):
    vals = []
    for r in records:
        x = r[key]
        if sub: x = x[sub]
        vals.append(x['mean'])
    return vals
def dcol(key):
    return [d[key]['mean'] for d in decomp]
print(f"[gt] t_elig_collision/cfg mean={statistics.mean(col('t_elig_collision'))*1000:.3f}ms (all {n_configs})", flush=True)
print(f"[gt] t_raytest_S[G1]/cfg  mean={statistics.mean(col('t_raytest_S','G1')):.3f}s  S[S1]={statistics.mean(col('t_raytest_S','S1')):.3f}s", flush=True)
print(f"[gt] t_capsule_O/cfg      {t_capO_per*1000:.3f}ms", flush=True)
if decomp:
    print(f"[gt] DECOMP subset n={len(decomp)}: usd_read={statistics.mean(dcol('t_usd_read')):.3f}s  py_xform={statistics.mean(dcol('t_py_xform')):.3f}s  np_xform={statistics.mean(dcol('t_np_xform'))*1000:.2f}ms", flush=True)
    print(f"[gt] py vs np triangle max|diff| = {max(d['py_vs_np_max_vert_absdiff'] for d in decomp if d['py_vs_np_max_vert_absdiff'] is not None):.2e}", flush=True)
kit.close()
print('[gt] DONE', flush=True)
