# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `exp3_fk_readout.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Exp3 — FK readout (NO rendering): per (case, branch) read the 7 UR5 link world-frame origins,
and per case read the target top-face corner world positions. Used to compute the reused box-corner
shadow proxy in the SAME world frame as the render (avoids the prior solver's custom base-frame
mismatch). Fast (kinematic set + transform read, no orchestrator.step).
Writes results/exp3_fk.json.
Run: $ISAAC_SIM/python.sh exp3_fk_readout.py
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
E3 = P.workdir('exp3')  # write target
STAGE = P.SCENE_USD
TARGET = '/ur5/Cube'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
HALF = (0.0568, 0.0449, 0.0192)  # measured pudding-box half-extent (exp3_target_bbox.json)

from isaacsim import SimulationApp  # noqa
kit = SimulationApp({'headless': True})
import numpy as np  # noqa
import omni.timeline, omni.usd  # noqa
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage  # noqa
from isaacsim.core.prims import SingleArticulation  # noqa
from isaacsim.core.simulation_manager import SimulationManager  # noqa
from isaacsim.core.utils.types import ArticulationAction  # noqa
from pxr import Gf, Usd, UsdGeom  # noqa

data = json.loads(P.upstream('exp3', 'results/exp3_cases.json', P.data('exp3', 'exp3_cases.json')).read_text())
cases = data['cases']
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
robot = SingleArticulation(prim_path='/ur5', name='fk'); robot.initialize()
dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()


def settle(n):
    for _ in range(n):
        kit.update()


def move_target(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())


def link_world_origins():
    xf = UsdGeom.XformCache(Usd.TimeCode.Default())
    out = []
    for lk in LINKS:
        t = Gf.Transform(xf.GetLocalToWorldTransform(stage.GetPrimAtPath('/ur5/' + lk))).GetTranslation()
        out.append([float(t[0]), float(t[1]), float(t[2])])
    return out


def target_top_corners_world():
    # world-aligned bbox of the moved target; top face (max z) 4 corners
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = cache.ComputeWorldBound(stage.GetPrimAtPath(TARGET)).ComputeAlignedRange()
    mn, mx = np.array(r.GetMin()), np.array(r.GetMax()); zt = mx[2]
    return [[float(x), float(y), float(zt)] for x in (mn[0], mx[0]) for y in (mn[1], mx[1])]


out = []
for ci, c in enumerate(cases):
    tx, ty = c['target_xy']
    move_target(tx, ty, c['target_z'], c['target_yaw_deg']); settle(6)
    corners = target_top_corners_world()
    br = {}
    for b in c['branches']:
        bi = int(b['branch'][1:]) if isinstance(b['branch'], str) and b['branch'].startswith('b') else int(b.get('branch', 0))
        q = np.asarray(b['q_rad'], np.float32)[reorder]
        robot.set_joint_positions(q); robot.apply_action(ArticulationAction(joint_positions=q))
        sim.update_articulations_kinematic(); settle(3); sim.update_articulations_kinematic(); settle(1)
        br[bi] = link_world_origins()
    out.append({'case_id': c['case_id'], 'target_top_corners_world': corners, 'branch_link_origins': br})
    if (ci + 1) % 20 == 0:
        print(f'[fk] {ci+1}/{len(cases)}', flush=True)

(E3 / 'results/exp3_fk.json').write_text(json.dumps({'half_extent': HALF, 'links': LINKS, 'cases': out}, default=str) + '\n')
print(f'[fk] wrote results/exp3_fk.json ({len(out)} cases)', flush=True)
kit.close()
