# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `finalval2_fkgeom_mesh.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""finalval2: FK branch_link_origins + oriented top corners + PhysX collision + FROZEN geometric SHADOW score
(mesh blocking-ratio over 9x9 top grid, CORRECTED light dir via light_frame, R_parent read generically) for G1/S1.
One Isaac pass, NO render. Selection inputs only (geometry). Writes finalval2_fk.json, finalval2_geom.json.
Run: $ISAAC_SIM/python.sh finalval2_fkgeom_mesh.py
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
E4G = P.workdir('exp4')  # write target (finalval2_fk/geom, checkpoints)
STAGE = P.SCENE_USD
TARGET = '/ur5/Cube'; DLIGHT = '/ur5/DistantLight'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
ADJ = {('base_link', 'shoulder_link'), ('shoulder_link', 'upper_arm_link'), ('upper_arm_link', 'forearm_link'), ('forearm_link', 'wrist_1_link'), ('wrist_1_link', 'wrist_2_link'), ('wrist_2_link', 'wrist_3_link')}
POS_TOL = 0.001; ROT_TOL = 0.1; JOINT_TOL = 0.002; GRID = 9; FAR = 5.0; CONDS = ['G1', 'S1']
sys.path.insert(0, str(P.LIB))
from geom_proxy import az_el_to_dir
from tri_dist import seg_tris_intersect
from light_frame import parent_rotation, world_light_dir
from isaacsim import SimulationApp
kit = SimulationApp({'headless': True})
import carb.settings, omni.timeline, omni.usd
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.types import ArticulationAction
from omni.physx import get_physx_scene_query_interface
from pxr import Gf, PhysicsSchemaTools, Sdf, Usd, UsdGeom
cases = json.loads(P.data('exp4', 'finalval2_cases.json').read_text())['cases']
s = carb.settings.get_settings(); s.set_bool('/physics/updateToUsd', True)
open_stage(str(STAGE))
while is_stage_loading():
    kit.update()
for _ in range(30):
    kit.update()
stage = omni.usd.get_context().get_stage()
_tr = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(TARGET)))
OR_, OS_ = _tr.GetRotation(), _tr.GetScale()
xc0 = UsdGeom.XformCache(Usd.TimeCode.Default())
parent_R = parent_rotation(np.array(xc0.GetLocalToWorldTransform(stage.GetPrimAtPath(DLIGHT).GetParent())).reshape(4, 4))
omni.timeline.get_timeline_interface().play()
for _ in range(40):
    kit.update()
robot = SingleArticulation(prim_path='/ur5', name='f2'); robot.initialize(); dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()


def move(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())


def link_origins():
    xf = UsdGeom.XformCache(Usd.TimeCode.Default()); out = []
    for lk in LINKS:
        t = Gf.Transform(xf.GetLocalToWorldTransform(stage.GetPrimAtPath('/ur5/' + lk))).GetTranslation(); out.append([float(t[0]), float(t[1]), float(t[2])])
    return out


def top_corners():
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]); bb = cache.ComputeWorldBound(stage.GetPrimAtPath(TARGET)); m = bb.GetMatrix(); rng = bb.GetRange(); mn, mx = rng.GetMin(), rng.GetMax(); zt = mx[2]
    return [[float(p[0]), float(p[1]), float(p[2])] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for p in [m.Transform(Gf.Vec3d(x, y, zt))]]


def visual_tris():
    cache = UsdGeom.XformCache(Usd.TimeCode.Default()); V0 = []; V1 = []; V2 = []
    for link in LINKS:
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/ur5/' + link), Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or 'collision' in prim.GetPath().pathString.lower():
                continue
            img = UsdGeom.Imageable(prim)
            if str(img.ComputePurpose()) in ('proxy', 'guide') or str(img.ComputeVisibility()) == 'invisible':
                continue
            m = UsdGeom.Mesh(prim); pts = m.GetPointsAttr().Get(); fvc = m.GetFaceVertexCountsAttr().Get(); fvi = m.GetFaceVertexIndicesAttr().Get()
            if not pts or not fvc:
                continue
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
        em, _ = world_light_dir(az_el_to_dir, lt['az'], lt['el'], parent_R)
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
            if TARGET in other or '/Cube' in other:
                tgt += 1; continue
            ol = next((l for l in LINKS if f'/ur5/{l}' in other), None)
            if ol:
                if ol != link and (link, ol) not in ADJ and (ol, link) not in ADJ:
                    sh.append([link, ol])
            elif '/ur5' not in other and not (link == 'base_link' and 'table' in other.lower()):
                eh.append([link, other])
    return sh, eh, tgt, er


FKF = E4G / 'results/finalval2_fk.json'; GEOMF = E4G / 'results/finalval2_geom.json'
# resume support: load any existing partial
fkout = json.loads(FKF.read_text()) if FKF.exists() else {'cases': []}
geomout = json.loads(GEOMF.read_text()) if GEOMF.exists() else {'_R_parent': parent_R.tolist(), '_frozen': {'shadow': 'mesh blocking-ratio 9x9 top grid, light dir=az_el_to_dir@R_parent', 'FAR': FAR}, '_failed_cases': []}
geomout.setdefault('_failed_cases', [])
done = {c['case_id'] for c in fkout['cases']}
SKIPF = E4G / 'results/finalval2_skip.json'; ATTF = E4G / 'results/finalval2_attempt.txt'
skip = set(json.loads(SKIPF.read_text())) if SKIPF.exists() else set()
# if a previous launch left an attempt marker for a case that never finished -> it crashed natively -> skip it
if ATTF.exists():
    att = ATTF.read_text().strip()
    if att and att not in done:
        skip.add(att); geomout['_failed_cases'] = sorted(set(geomout['_failed_cases']) | {att})
        SKIPF.write_text(json.dumps(sorted(skip)) + '\n'); print(f'[f2] marking crashed case as skip: {att}', flush=True)


def flush():
    FKF.write_text(json.dumps(fkout, default=str) + '\n'); GEOMF.write_text(json.dumps(geomout, indent=2, default=str) + '\n')


import traceback
for ci, c in enumerate(cases):
    if c['case_id'] in done or c['case_id'] in skip:
        continue
    ATTF.write_text(c['case_id'])  # native-crash marker
    try:
        move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg'])
        for _ in range(6):
            kit.update()
        corners = top_corners()
        c00, c01, c10, c11 = [np.asarray(x, float) for x in corners]; us = np.linspace(0, 1, GRID)
        grid = [((1 - u) * (1 - v) * c00 + (1 - u) * v * c01 + u * (1 - v) * c10 + u * v * c11) for u in us for v in us]
        br_fk = {}; br_g = {}
        for b in c['branches']:
            bi = int(b['branch'][1:]); intended = np.asarray(b['q_rad'], np.float32)
            robot.set_joint_positions(intended[reorder]); robot.apply_action(ArticulationAction(joint_positions=intended[reorder])); sim.update_articulations_kinematic()
            for _ in range(16):
                kit.update()
            sim.update_articulations_kinematic()
            for _ in range(4):
                kit.update()
            meas = np.asarray(robot.get_joint_positions()).reshape(-1); mj = np.zeros(6)
            for j, nm in enumerate(dof):
                mj[JOINTS.index(nm)] = meas[j]
            jerr = float(np.max(np.abs(mj - intended)))
            br_fk[str(bi)] = link_origins()
            sh, eh, tgt, er = collision_detail(); cf = bool(not sh and not eh)
            pose_ok = bool(float(b.get('cam_pos_err_m', 9)) <= POS_TOL and float(b.get('cam_rot_err_deg', 9)) <= ROT_TOL and jerr <= JOINT_TOL)
            V0, V1, V2 = visual_tris()
            shadow = {cond: round(mesh_shadow_ratio(V0, V1, V2, grid, c['conditions'][cond]['lights']), 4) for cond in CONDS}
            br_g[str(bi)] = {'collision_free': cf, 'pose_ok': pose_ok, 'self_hits': sh, 'ext_hits': eh, 'target_overlap_shapes': tgt, 'query_errors': er, 'joint_err_rad': jerr,
                             'shadow_mesh_ratio': shadow, 'occ_proxy': float(b.get('occ_proxy', 9e9)), 'dist_start_rad': float(b.get('dist_start_rad', 9e9))}
        fkout['cases'].append({'case_id': c['case_id'], 'target_top_corners_world': corners, 'branch_link_origins': br_fk})
        geomout[c['case_id']] = {'oriented_top_corners_world': corners, 'branches': br_g}
        print(f'[f2] {ci+1}/{len(cases)} {c["case_id"]}', flush=True)
    except Exception:
        geomout['_failed_cases'].append(c['case_id']); print(f'[f2] FAILED {c["case_id"]}\n{traceback.format_exc()}', flush=True)
    flush()  # checkpoint after every case
    ATTF.write_text('')  # clear marker: this case did not crash natively
allb = [b for g in geomout.values() if isinstance(g, dict) and 'branches' in g for b in g['branches'].values()]
print(f'[f2] wrote; branches {len(allb)}; collision_free {sum(1 for b in allb if b["collision_free"])}; query_err>0 {sum(1 for b in allb if b["query_errors"])}; target_overlap>0 {sum(1 for b in allb if b["target_overlap_shapes"])}', flush=True)
kit.close()
