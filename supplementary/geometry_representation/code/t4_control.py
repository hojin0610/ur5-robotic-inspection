# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t4_control.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T4 CONTROL (rev2 E): same-link-exclusion capsule-vs-mesh sight comparison + per-element
attribution of capsule FP/FN + timing of the missing variants (mesh 4-ray, capsule 81-ray).
Frozen finalval2 200 configs, geometry only (no RGB). Sight truth = rendered V<0.99.

Exclusion sets:
  EXISTING  : capsule skip {w2}; mesh exclude {wrist_2_link, wrist_3_link}  (asymmetric; the T4 default)
  MATCHED   : capsule caps {upper,fore,w1} (skip base,w2); mesh include only {upper_arm,forearm,wrist_1}
              -> both use exactly the three arm segments with a clean capsule<->link correspondence.
Per-ray attribution records which capsule / which link blocks, to explain capsule FP (blocked but V>=.99)
and FN (clear but V<.99). Run: $ISAAC_SIM/python.sh t4_control.py [out.json]
"""
import json, sys, time, statistics
from pathlib import Path
import numpy as np
OUTJSON = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / 't4_control.json'
E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
E2 = Path(ARCHIVE + '/inspection_exp2_selfocclusion_20261031')
STAGE = Path(ARCHIVE + '/inspection_exp4geom_20261105/scene/c5_target_override.usda')
TARGET = '/ur5/Cube'; CAMERA = '/ur5/wrist_3_link/Camera'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
ARM3 = {'upper_arm_link', 'forearm_link', 'wrist_1_link'}
GRID = 9; OCC_MARGIN = 0.01; V_PASS = 0.99
sys.path.insert(0, str(E4G / 'code')); sys.path.insert(0, str(E2 / 'code'))
import generate_exp2_cases as G
EB = G.EB; K = EB.K
from tri_dist import seg_tris_intersect
cases = json.loads((E4G / 'results/finalval2_cases.json').read_text())['cases']
rendj = {(r['case_id'], r['condition'], r['branch_index']): r for r in json.load(open(E4G / 'results/c5_finalval2_render.json'))['results']}
CONDS = ['G1', 'S1']

def Vof(cid, bi):
    # review §3: use V where PRESENT over all 200 poses; do NOT require D-measurable.
    vs = [rendj[(cid, c, bi)]['V'] for c in CONDS if (cid, c, bi) in rendj and rendj[(cid, c, bi)].get('V') is not None]
    return sum(vs) / len(vs) if vs else None

def V_only_present_not_dmeasurable(cid, bi):
    # the poses newly ADDED by dropping the D-measurable filter
    pres = any((cid, c, bi) in rendj and rendj[(cid, c, bi)].get('V') is not None for c in CONDS)
    dmeas = any((cid, c, bi) in rendj and rendj[(cid, c, bi)].get('V') is not None and rendj[(cid, c, bi)]['measurable'] for c in CONDS)
    return pres and not dmeas

def grid81(corners):
    c00, c01, c10, c11 = [np.asarray(x, float) for x in corners]; us = np.linspace(0, 1, GRID)
    return [((1 - u) * (1 - v) * c00 + (1 - u) * v * c01 + u * (1 - v) * c10 + u * v * c11) for u in us for v in us]

def cap_block_which(r0, r1, caps, skip=()):
    """return list of capsule names that block this ray (squared-hinge>1e-9)."""
    which = []
    for name, p0, p1, r in caps:
        if name in skip: continue
        d = K._seg(np.asarray(r0, float), np.asarray(r1, float), p0, p1)
        if max(0.0, r + OCC_MARGIN - d) ** 2 > 1e-9:
            which.append(name)
    return which

from isaacsim import SimulationApp
kit = SimulationApp({'headless': True})
import carb.settings, omni.timeline, omni.usd
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.types import ArticulationAction
from pxr import Gf, Usd, UsdGeom
s = carb.settings.get_settings(); s.set_bool('/physics/updateToUsd', True)
open_stage(str(STAGE))
while is_stage_loading(): kit.update()
for _ in range(30): kit.update()
stage = omni.usd.get_context().get_stage()
_tr = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(TARGET)))
OR_, OS_ = _tr.GetRotation(), _tr.GetScale()
omni.timeline.get_timeline_interface().play()
for _ in range(40): kit.update()
robot = SingleArticulation(prim_path='/ur5', name='t4c'); robot.initialize(); dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()

def move(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())

def set_branch(qJ):
    robot.set_joint_positions(qJ[reorder]); robot.apply_action(ArticulationAction(joint_positions=qJ[reorder])); sim.update_articulations_kinematic()
    for _ in range(16): kit.update()
    sim.update_articulations_kinematic()
    for _ in range(4): kit.update()

def tris_per_link():
    cache = UsdGeom.XformCache(Usd.TimeCode.Default()); out = {}
    for link in LINKS:
        V0 = []; V1 = []; V2 = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/ur5/' + link), Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or 'collision' in prim.GetPath().pathString.lower(): continue
            img = UsdGeom.Imageable(prim)
            if str(img.ComputePurpose()) in ('proxy', 'guide') or str(img.ComputeVisibility()) == 'invisible': continue
            m = UsdGeom.Mesh(prim); pts = m.GetPointsAttr().Get(); fvc = m.GetFaceVertexCountsAttr().Get(); fvi = m.GetFaceVertexIndicesAttr().Get()
            if not pts or not fvc: continue
            M4 = np.array(cache.GetLocalToWorldTransform(prim), float).reshape(4, 4)
            lp = np.array([[p[0], p[1], p[2]] for p in pts], float); P = (np.hstack([lp, np.ones((lp.shape[0], 1))]) @ M4)[:, :3]
            fvi = list(fvi); off = 0
            for c in fvc:
                for k in range(1, c - 1):
                    V0.append(P[fvi[off]]); V1.append(P[fvi[off + k]]); V2.append(P[fvi[off + k + 1]])
                off += c
        out[link] = (np.array(V0), np.array(V1), np.array(V2))
    return out

def mesh_block_which(a, b, tri, links):
    hits = []
    for lk in links:
        V0, V1, V2 = tri[lk]
        if len(V0) and bool(seg_tris_intersect(a, b, V0, V1, V2).any()):
            hits.append(lk)
    return hits

CAP_SKIP_EXIST = ('w2',); CAP_KEEP_MATCH = ('upper', 'fore', 'w1')   # skip base,w2
MESH_EXCL_EXIST = {'wrist_2_link', 'wrist_3_link'}; MESH_KEEP_MATCH = ARM3

records = []
import traceback
for ci, c in enumerate(cases):
    cid = c['case_id']
    try:
        move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg'])
        for _ in range(6): kit.update()
        ncorners = [np.asarray(x, float) for x in G.top_corners(c['target_xy'][0], c['target_xy'][1], c['target_yaw_deg'])]
        ngrid = grid81(ncorners)
        for bi, b in enumerate(c['branches']):
            qJ = np.asarray(b['q_rad'], np.float32); q = np.asarray(b['q_rad'], float); set_branch(qJ)
            cam = EB.camera_pose(q)[:3, 3]; caps = EB.world_capsules(q); tri = tris_per_link()
            V = Vof(cid, bi); occluded = (None if V is None else (V < V_PASS))
            # capsule sight (existing skip w2) with attribution
            cap4_which = [cap_block_which(cam, cc, caps, CAP_SKIP_EXIST) for cc in ncorners]
            cap4_block = any(w for w in cap4_which)
            cap81_block = any(cap_block_which(cam, gg, caps, CAP_SKIP_EXIST) for gg in ngrid)
            # capsule sight MATCHED (keep only upper,fore,w1)
            capm4_block = any([n for n in cap_block_which(cam, cc, caps, skip=('base', 'w2')) if n in CAP_KEEP_MATCH] for cc in ncorners)
            # mesh sight existing (exclude w2,w3) with attribution
            meshE = [lk for lk in LINKS if lk not in MESH_EXCL_EXIST]
            m4_which = [mesh_block_which(cam, cc, tri, meshE) for cc in ncorners]
            m4_block = any(w for w in m4_which)
            m81_block = any(mesh_block_which(cam, gg, tri, meshE) for gg in ngrid)
            # mesh sight MATCHED (only arm3)
            mm4_block = any(mesh_block_which(cam, cc, tri, list(MESH_KEEP_MATCH)) for cc in ncorners)
            records.append({'case': cid, 'branch': bi, 'V': V, 'occluded_true': occluded,
                            'added_by_dropping_dmeasurable': V_only_present_not_dmeasurable(cid, bi),
                            'cap4_block_exist': cap4_block, 'cap81_block_exist': cap81_block, 'capm4_block_matched': capm4_block,
                            'mesh4_block_exist': m4_block, 'mesh81_block_exist': m81_block, 'meshm4_block_matched': mm4_block,
                            'cap4_blocking_capsules': sorted({n for w in cap4_which for n in w}),
                            'mesh4_blocking_links': sorted({n for w in m4_which for n in w})})
        print(f'[t4c] {ci+1}/{len(cases)} {cid}', flush=True)
    except Exception:
        print(f'[t4c] FAILED {cid}\n{traceback.format_exc()}', flush=True)

# ---- confusion helper ----
def confusion(key):
    tp = fp = tn = fn = 0; fps = []; fns = []
    for r in records:
        if r['occluded_true'] is None or r['V'] is None: continue
        pred = r[key]; truth = r['occluded_true']
        if pred and truth: tp += 1
        elif pred and not truth: fp += 1; fps.append(r)
        elif not pred and truth: fn += 1; fns.append(r)
        else: tn += 1
    n = tp + fp + tn + fn
    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'n': n, 'acc': round((tp + tn) / n, 4) if n else None}, fps, fns

keys = ['cap4_block_exist', 'cap81_block_exist', 'capm4_block_matched', 'mesh4_block_exist', 'mesh81_block_exist', 'meshm4_block_matched']
conf = {k: confusion(k)[0] for k in keys}
# capsule FP/FN attribution (existing cap4)
_, cap_fps, cap_fns = confusion('cap4_block_exist')
fp_attr = [{'case': r['case'], 'branch': r['branch'], 'V': round(r['V'], 4), 'blocking_capsules': r['cap4_blocking_capsules']} for r in cap_fps]
# for FN: capsule clear but occluded -> which mesh links block (that capsule missed)
fn_attr = [{'case': r['case'], 'branch': r['branch'], 'V': round(r['V'], 4), 'mesh_blocking_links': r['mesh4_blocking_links']} for r in cap_fns]
from collections import Counter
fp_caps_count = Counter(n for r in cap_fps for n in r['cap4_blocking_capsules'])
fn_links_count = Counter(n for r in cap_fns for n in r['mesh4_blocking_links'])

# ---- timing of missing variants (same device), subset with warm+repeats ----
def timeit(fn, warm=1, n=5):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return {'mean_ms': round(statistics.mean(ts) * 1000, 4), 'sd_ms': round(statistics.pstdev(ts) * 1000, 4), 'n': n}
# rebuild a representative config (h000 b0) for timing
c0 = cases[0]; move(c0['target_xy'][0], c0['target_xy'][1], c0['target_z'], c0['target_yaw_deg'])
for _ in range(6): kit.update()
ncorners = [np.asarray(x, float) for x in G.top_corners(c0['target_xy'][0], c0['target_xy'][1], c0['target_yaw_deg'])]; ngrid = grid81(ncorners)
qJ = np.asarray(c0['branches'][0]['q_rad'], np.float32); set_branch(qJ); q = np.asarray(c0['branches'][0]['q_rad'], float)
cam = EB.camera_pose(q)[:3, 3]; caps = EB.world_capsules(q); tri = tris_per_link(); meshE = [lk for lk in LINKS if lk not in MESH_EXCL_EXIST]
timing = {
    'capsule_4ray': timeit(lambda: [cap_block_which(cam, cc, caps, CAP_SKIP_EXIST) for cc in ncorners]),
    'capsule_81ray': timeit(lambda: [cap_block_which(cam, gg, caps, CAP_SKIP_EXIST) for gg in ngrid]),
    'mesh_4ray': timeit(lambda: [mesh_block_which(cam, cc, tri, meshE) for cc in ncorners]),
    'mesh_81ray': timeit(lambda: [mesh_block_which(cam, gg, tri, meshE) for gg in ngrid]),
}

added = [{'case': r['case'], 'branch': r['branch'], 'V': (round(r['V'], 4) if r['V'] is not None else None), 'occluded_true': r['occluded_true'],
          'cap4_block_exist': r['cap4_block_exist'], 'mesh4_block_exist': r['mesh4_block_exist'],
          'cap4_blocking_capsules': r['cap4_blocking_capsules'], 'mesh4_blocking_links': r['mesh4_blocking_links']}
         for r in records if r.get('added_by_dropping_dmeasurable')]
out = {'scope': 'T4 control: same-link capsule-vs-mesh sight + FP/FN attribution + missing-variant timing; ALL 200 poses with V present (D-measurable filter removed, review §3); no RGB',
       'n_records': len(records), 'v_pass': V_PASS,
       'poses_added_by_dropping_dmeasurable': {'count': len(added), 'cases': added},
       'timing_provenance': 'missing_variant_timing_ms is single-pose ray-test FUNCTION cost only; mesh preparation (USD read + per-vertex transform, ~2.3-2.8 s) NOT included; do not use as full-method cost',
       'exclusion_sets': {'existing': {'capsule_skip': list(CAP_SKIP_EXIST), 'mesh_exclude': sorted(MESH_EXCL_EXIST)},
                          'matched': {'capsule_keep': list(CAP_KEEP_MATCH), 'mesh_keep': sorted(MESH_KEEP_MATCH),
                                      'rationale': 'both use exactly the three arm segments upper_arm/forearm/wrist_1'}},
       'confusion_vs_V': conf,
       'capsule_FP_attribution': {'count': len(fp_attr), 'by_capsule': dict(fp_caps_count), 'cases': fp_attr},
       'capsule_FN_attribution': {'count': len(fn_attr), 'by_mesh_link': dict(fn_links_count), 'cases': fn_attr},
       'missing_variant_timing_ms': timing,
       'env': {'cpu': 'i9-14900KF', 'gpu': 'RTX 4070 Ti', 'note': 'user GUI (full.kit) running concurrently; geometry is CPU-bound'}}
OUTJSON.write_text(json.dumps(out, indent=2, default=str) + '\n')
print('\n[t4c] confusion vs V (acc):', {k: conf[k]['acc'] for k in keys})
print('[t4c] capsule FP by capsule:', dict(fp_caps_count), '| FN by mesh link:', dict(fn_links_count))
print('[t4c] timing ms:', {k: v['mean_ms'] for k, v in timing.items()})
kit.close()
print('[t4c] DONE', flush=True)
