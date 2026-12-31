# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t4_geometry_validation.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T4 — Capsule vs Mesh x 4-corner vs 81-sample geometric validation over finalval2 25x8.

For every frozen config (real q, FK, frozen capsules, Isaac visual mesh) compute, for BOTH
roles, the predicted blocking under 4 geometry/sampling variants on IDENTICAL ray endpoints:
  SIGHT  (camera -> target point; arm occludes wrist view):
     sight_capsule_4 / _81, sight_mesh_4 / _81   (mesh excludes camera-mount links w2,w3)
  SHADOW (light -> target point; arm casts shadow), per cond G1/S1:
     shadow_capsule_4 / _81, shadow_mesh_4 / _81
Ray endpoints: numpy camera (EB.camera_pose) + numpy target corners/9x9 grid (same frame as the
frozen capsule proxy occ_proxy). Light dir via world_light_dir(@R_parent) (same as frozen mesh S).
Frame coincidence (numpy vs Isaac) is measured and recorded. Mesh triangles from Isaac at the config.

Binary thresholds: capsule blocked = squared-hinge(radius+margin - seg_seg_dist) > 1e-9 (margin 0.01,
matches frozen proxy); mesh blocked = any segment-triangle intersection. 4-variant reproduces frozen:
  sight_capsule_4  == occ_proxy>1e-9 ;  shadow_mesh_81 ratio ~ stored shadow_mesh_ratio.
Ground truth joined later: sight truth = rendered V<0.99 ; shadow truth = rendered D>0.05.
No RGB render here (geometry only). Run: $ISAAC_SIM/python.sh t4_geometry_validation.py [out.json]
"""
import json, sys, time
from pathlib import Path
import numpy as np
OUTJSON = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / 't4_scores.json'
E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
E2 = Path(ARCHIVE + '/inspection_exp2_selfocclusion_20261031')
STAGE = Path(ARCHIVE + '/inspection_exp4geom_20261105/scene/c5_target_override.usda')
TARGET = '/ur5/Cube'; DLIGHT = '/ur5/DistantLight'; CAMERA = '/ur5/wrist_3_link/Camera'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
SIGHT_EXCLUDE_LINKS = {'wrist_2_link', 'wrist_3_link'}   # camera mount; mirrors capsule skip w2 (+no w3 cap)
GRID = 9; FAR = 5.0; OCC_MARGIN = 0.01; CONDS = ['G1', 'S1']
sys.path.insert(0, str(E4G / 'code')); sys.path.insert(0, str(E2 / 'code'))
import generate_exp2_cases as G
EB = G.EB; K = EB.K
from geom_proxy import az_el_to_dir as gp_az_el_to_dir
from tri_dist import seg_tris_intersect
from light_frame import parent_rotation, world_light_dir
cases = json.loads((E4G / 'results/finalval2_cases.json').read_text())['cases']
geom = json.loads((E4G / 'results/finalval2_geom.json').read_text())

def grid81(corners):
    c00, c01, c10, c11 = [np.asarray(x, float) for x in corners]; us = np.linspace(0, 1, GRID)
    return [((1 - u) * (1 - v) * c00 + (1 - u) * v * c01 + u * (1 - v) * c10 + u * v * c11) for u in us for v in us]

# capsule blocking (squared-hinge > 1e-9), per-ray boolean
def cap_blocked(r0, r1, caps, skip=()):
    for name, p0, p1, r in caps:
        if name in skip: continue
        d = K._seg(np.asarray(r0, float), np.asarray(r1, float), p0, p1)
        if max(0.0, r + OCC_MARGIN - d) ** 2 > 1e-9:
            return True
    return False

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
xc0 = UsdGeom.XformCache(Usd.TimeCode.Default())
parent_R = parent_rotation(np.array(xc0.GetLocalToWorldTransform(stage.GetPrimAtPath(DLIGHT).GetParent())).reshape(4, 4))
omni.timeline.get_timeline_interface().play()
for _ in range(40): kit.update()
robot = SingleArticulation(prim_path='/ur5', name='t4'); robot.initialize(); dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()

def move(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())

def isaac_top_corners():
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]); bb = cache.ComputeWorldBound(stage.GetPrimAtPath(TARGET)); m = bb.GetMatrix(); rng = bb.GetRange(); mn, mx = rng.GetMin(), rng.GetMax(); zt = mx[2]
    return [np.array([float(p[0]), float(p[1]), float(p[2])]) for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for p in [m.Transform(Gf.Vec3d(x, y, zt))]]

def isaac_cam_pos():
    t = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(CAMERA))).GetTranslation()
    return np.array([float(t[0]), float(t[1]), float(t[2])])

def build_tris(exclude=()):
    cache = UsdGeom.XformCache(Usd.TimeCode.Default()); V0 = []; V1 = []; V2 = []
    for link in LINKS:
        if link in exclude: continue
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
    return np.array(V0), np.array(V1), np.array(V2)

def mesh_hits(endpoints_pairs, V0, V1, V2):
    if not len(V0): return 0
    return sum(1 for (a, b) in endpoints_pairs if bool(seg_tris_intersect(a, b, V0, V1, V2).any()))

def set_branch(qJ):
    robot.set_joint_positions(qJ[reorder]); robot.apply_action(ArticulationAction(joint_positions=qJ[reorder])); sim.update_articulations_kinematic()
    for _ in range(16): kit.update()
    sim.update_articulations_kinematic()
    for _ in range(4): kit.update()

records = []; frame_chk = {'cam_max': 0.0, 'corner_max': 0.0}
import traceback
for ci, c in enumerate(cases):
    cid = c['case_id']
    try:
        move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg'])
        for _ in range(6): kit.update()
        ic = isaac_top_corners(); icam_ref = None
        ncorners = [np.asarray(x, float) for x in G.top_corners(c['target_xy'][0], c['target_xy'][1], c['target_yaw_deg'])]
        # frame check on corners (numpy vs isaac; order may differ, compare sorted-by-xy nearest)
        cdiff = max(min(np.linalg.norm(nc - icc) for icc in ic) for nc in ncorners)
        frame_chk['corner_max'] = max(frame_chk['corner_max'], float(cdiff))
        ngrid = grid81(ncorners)
        for bi, b in enumerate(c['branches']):
            qJ = np.asarray(b['q_rad'], np.float32); q = np.asarray(b['q_rad'], float); set_branch(qJ)
            cam = EB.camera_pose(q)[:3, 3]
            camdiff = float(np.linalg.norm(cam - isaac_cam_pos())); frame_chk['cam_max'] = max(frame_chk['cam_max'], camdiff)
            caps = EB.world_capsules(q)
            Vs0, Vs1, Vs2 = build_tris(exclude=SIGHT_EXCLUDE_LINKS)   # sight mesh (no camera mount)
            Va0, Va1, Va2 = build_tris(exclude=())                    # full mesh (shadow)
            # ---- SIGHT (camera -> target) ----
            sight = {}
            sc4 = [cap_blocked(cam, cc, caps, skip=('w2',)) for cc in ncorners]
            sc81 = [cap_blocked(cam, gg, caps, skip=('w2',)) for gg in ngrid]
            sm4 = mesh_hits([(cam, cc) for cc in ncorners], Vs0, Vs1, Vs2)
            sm81 = mesh_hits([(cam, gg) for gg in ngrid], Vs0, Vs1, Vs2)
            sight = {'capsule_4_hits': int(sum(sc4)), 'capsule_4_blocked': bool(any(sc4)),
                     'capsule_81_hits': int(sum(sc81)), 'capsule_81_blocked': bool(any(sc81)),
                     'mesh_4_hits': int(sm4), 'mesh_4_blocked': bool(sm4 > 0),
                     'mesh_81_hits': int(sm81), 'mesh_81_blocked': bool(sm81 > 0)}
            # ---- SHADOW (light -> target), per cond ----
            shadow = {}
            for cond in CONDS:
                lights = c['conditions'][cond]['lights']
                # worst-over-lights (frozen S is max over lights). here single light per cond.
                em, _ = world_light_dir(gp_az_el_to_dir, lights[0]['az'], lights[0]['el'], parent_R)
                c4 = [cap_blocked(cc - FAR * em, cc, caps) for cc in ncorners]
                c81 = [cap_blocked(gg - FAR * em, gg, caps) for gg in ngrid]
                m4 = mesh_hits([(cc - FAR * em, cc) for cc in ncorners], Va0, Va1, Va2)
                m81 = mesh_hits([(gg - FAR * em, gg) for gg in ngrid], Va0, Va1, Va2)
                shadow[cond] = {'capsule_4_hits': int(sum(c4)), 'capsule_4_blocked': bool(any(c4)),
                                'capsule_81_hits': int(sum(c81)), 'capsule_81_ratio': round(sum(c81) / 81, 4), 'capsule_81_blocked': bool(any(c81)),
                                'mesh_4_hits': int(m4), 'mesh_4_blocked': bool(m4 > 0),
                                'mesh_81_hits': int(m81), 'mesh_81_ratio': round(m81 / 81, 4), 'mesh_81_blocked': bool(m81 > 0)}
            # frozen cross-check values
            occ_stored = b['occ_proxy']; S_stored = {cond: geom[cid]['branches'][str(bi)]['shadow_mesh_ratio'][cond] for cond in CONDS}
            records.append({'case': cid, 'branch': bi, 'n_sight_tris': int(len(Vs0)), 'n_full_tris': int(len(Va0)),
                            'sight': sight, 'shadow': shadow,
                            'xcheck': {'occ_proxy_stored': occ_stored, 'sight_capsule_4_blocked_vs_occ>1e-9': bool(any(sc4)) == bool(occ_stored > 1e-9),
                                       'S_mesh81_recomp': {cond: shadow[cond]['mesh_81_ratio'] for cond in CONDS}, 'S_stored': S_stored}})
        print(f'[t4] {ci+1}/{len(cases)} {cid} done', flush=True)
    except Exception:
        print(f'[t4] FAILED {cid}\n{traceback.format_exc()}', flush=True)

out = {'scope': 'T4 capsule-vs-mesh x 4-vs-81 over finalval2 25x8; sight & shadow roles; geometry only (no RGB)',
       'n_records': len(records), 'conds': CONDS, 'grid': GRID, 'occ_margin': OCC_MARGIN, 'sight_exclude_links': sorted(SIGHT_EXCLUDE_LINKS),
       'frame_coincidence_numpy_vs_isaac_m': frame_chk,
       'notes': 'sight rays: numpy camera->numpy target corners/grid (same frame as frozen occ_proxy). shadow rays: (p-FAR*lightdir)->p, light via world_light_dir@R_parent (frozen S convention). mesh from Isaac at config; sight mesh excludes camera-mount links.',
       'env': {'cpu': 'i9-14900KF', 'gpu': 'RTX 4070 Ti', 'os': 'Ubuntu 24.04.4'},
       'records': records}
OUTJSON.write_text(json.dumps(out, indent=2, default=str) + '\n')
# quick cross-check summary
sc_ok = sum(1 for r in records if r['xcheck']['sight_capsule_4_blocked_vs_occ>1e-9'])
Sdiff = 0.0
for r in records:
    for cond in CONDS:
        Sdiff = max(Sdiff, abs(r['xcheck']['S_mesh81_recomp'][cond] - r['xcheck']['S_stored'][cond]))
print(f'[t4] wrote {OUTJSON}: {len(records)} records', flush=True)
print(f'[t4] frame coincidence: cam_max={frame_chk["cam_max"]*1000:.3f}mm corner_max={frame_chk["corner_max"]*1000:.3f}mm', flush=True)
print(f'[t4] xcheck: sight_capsule_4==occ_proxy sign on {sc_ok}/{len(records)} ; mesh_81 S vs stored max|diff|={Sdiff:.4f}', flush=True)
kit.close()
print('[t4] DONE', flush=True)
