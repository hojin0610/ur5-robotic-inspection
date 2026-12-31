# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `exp4_geom_recheck.py`
# (written for an earlier ablation stage that reused the 123 placements of Experiments 2 and 3;
# its output is the eligibility set E of Experiments 2 and 3 in the paper).
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; output written to outputs/exp2/results/exp23_geom_checks.json
#     (archived copy: data/exp2/exp23_geom_checks.json) so that re-running never overwrites the archived file
# --------------------------------------------------------------------------------------------------
"""Experiments 2/3 - geometry/collision checks of all 980 IK candidates (NO render), fixing two issues:
 - ORIENTED top-face corners: store the TRUE (yaw-rotated) target top-face corners in WORLD frame per
   case (via the target's oriented world bbox), so the improved proxy can sample the real top face.
 - COLLISION with the target MOVED to the case placement; store DETAILS separately — self-collision
   partners, external(non-robot) partners, query errors, joint error. collision_free = NOT(self ∨ ext);
   query errors are kept SEPARATE (not coerced to collision). Robot↔target overlap reported separately
   (intended exclusion from collision_free, matching Exp2, but made visible).
Writes outputs/exp2/results/exp23_geom_checks.json.
Run: $ISAAC_SIM/python.sh experiments/exp2/exp23_geometry_checks.py
"""
import json
from pathlib import Path

# --- repository bootstrap (added for the public package) ---
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
# --- end bootstrap ---
OUT = P.workdir('exp2') / 'results' / 'exp23_geom_checks.json'  # write target
STAGE = P.SCENE_USD
TARGET = '/ur5/Cube'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
ADJ = {('base_link', 'shoulder_link'), ('shoulder_link', 'upper_arm_link'), ('upper_arm_link', 'forearm_link'),
       ('forearm_link', 'wrist_1_link'), ('wrist_1_link', 'wrist_2_link'), ('wrist_2_link', 'wrist_3_link')}
POS_TOL = 0.001; ROT_TOL = 0.1; JOINT_TOL = 0.002
from isaacsim import SimulationApp  # noqa
kit = SimulationApp({'headless': True})
import numpy as np  # noqa
import carb.settings, omni.timeline, omni.usd  # noqa
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage  # noqa
from isaacsim.core.prims import SingleArticulation  # noqa
from isaacsim.core.simulation_manager import SimulationManager  # noqa
from isaacsim.core.utils.types import ArticulationAction  # noqa
from omni.physx import get_physx_scene_query_interface  # noqa
from pxr import Gf, PhysicsSchemaTools, Sdf, Usd, UsdGeom  # noqa
cases = json.loads(P.data('exp2', 'exp2_cases.json').read_text())['cases']
s = carb.settings.get_settings(); s.set_bool('/physics/updateToUsd', True)
open_stage(str(STAGE))
while is_stage_loading():
    kit.update()
for _ in range(30):
    kit.update()
stage = omni.usd.get_context().get_stage()
_tr = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(TARGET)))
OR_, OS_ = _tr.GetRotation(), _tr.GetScale()
omni.timeline.get_timeline_interface().play()
for _ in range(40):
    kit.update()
robot = SingleArticulation(prim_path='/ur5', name='gr'); robot.initialize()
dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()


def move_target(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())


def oriented_top_corners():
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bb = cache.ComputeWorldBound(stage.GetPrimAtPath(TARGET))
    m = bb.GetMatrix(); rng = bb.GetRange(); mn, mx = rng.GetMin(), rng.GetMax()
    zt = mx[2]  # local top face
    out = []
    for x in (mn[0], mx[0]):
        for y in (mn[1], mx[1]):
            p = m.Transform(Gf.Vec3d(x, y, zt)); out.append([float(p[0]), float(p[1]), float(p[2])])
    return out


def collision_detail():
    shapes = []
    for link in LINKS:
        root = stage.GetPrimAtPath('/ur5/' + link + '/collisions')
        if root.IsValid():
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Gprim):
                    shapes.append((link, prim.GetPath().pathString))
    iface = get_physx_scene_query_interface(); selfh, exth, tgt, errs = [], [], 0, 0
    for link, sp in shapes:
        hits = []

        def on_hit(h):
            hits.append((str(getattr(h, 'rigid_body', '')), str(getattr(h, 'collision', '')))); return True
        try:
            enc = PhysicsSchemaTools.encodeSdfPath(Sdf.Path(sp)); iface.overlap_shape(enc[0], enc[1], on_hit, False)
        except Exception:
            errs += 1; continue
        for rb, col in hits:
            other = rb or col
            if TARGET in other or '/Cube' in other:
                tgt += 1; continue  # robot↔target overlap: reported separately, NOT in collision_free (as Exp2)
            ol = next((l for l in LINKS if f'/ur5/{l}' in other), None)
            if ol:
                if ol != link and (link, ol) not in ADJ and (ol, link) not in ADJ:
                    selfh.append([link, ol])
            elif '/ur5' not in other and not (link == 'base_link' and 'table' in other.lower()):
                exth.append([link, other])
    return selfh, exth, tgt, errs


out = {}
for ci, c in enumerate(cases):
    tx, ty = c['target_xy']
    move_target(tx, ty, c['target_z'], c['target_yaw_deg'])
    for _ in range(6):
        kit.update()
    corners = oriented_top_corners()
    br = {}
    for b in c['branches']:
        bi = int(b['branch'][1:]); intended = np.asarray(b['q_rad'], np.float32)
        robot.set_joint_positions(intended[reorder]); robot.apply_action(ArticulationAction(joint_positions=intended[reorder]))
        sim.update_articulations_kinematic()
        for _ in range(16):
            kit.update()
        sim.update_articulations_kinematic()
        for _ in range(4):
            kit.update()
        meas = np.asarray(robot.get_joint_positions()).reshape(-1); mj = np.zeros(6)
        for j, nm in enumerate(dof):
            mj[JOINTS.index(nm)] = meas[j]
        jerr = float(np.max(np.abs(mj - intended)))
        selfh, exth, tgt, errs = collision_detail()
        cf = bool(not selfh and not exth)  # query errors NOT coerced to collision; target overlap excluded
        pose_ok = bool(float(b.get('cam_pos_err_m', 9)) <= POS_TOL and float(b.get('cam_rot_err_deg', 9)) <= ROT_TOL and jerr <= JOINT_TOL)
        br[bi] = {'collision_free': cf, 'pose_ok': pose_ok, 'self_hits': selfh, 'ext_hits': exth,
                  'target_overlap_shapes': tgt, 'query_errors': errs, 'joint_err_rad': jerr}
    out[c['case_id']] = {'oriented_top_corners_world': corners, 'branches': br}
    if (ci + 1) % 20 == 0:
        print(f'[gr] {ci+1}/{len(cases)}', flush=True)
        OUT.write_text(json.dumps(out, indent=2) + '\n')
OUT.write_text(json.dumps(out, indent=2) + '\n')
allb = [b for c in out.values() for b in c['branches'].values()]
print(f'[gr] wrote {len(out)} cases; branches {len(allb)}; collision_free {sum(1 for b in allb if b["collision_free"])}; '
      f'query_errors>0 {sum(1 for b in allb if b["query_errors"])}; target_overlap>0 {sum(1 for b in allb if b["target_overlap_shapes"])}', flush=True)
kit.close()
