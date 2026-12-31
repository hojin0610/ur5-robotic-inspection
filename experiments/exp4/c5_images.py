# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `c5_images.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
#   * figure capture: representative wrist/external views (Fig. 7(b), h000 G1)
# --------------------------------------------------------------------------------------------------
"""Representative RGB for the C5 (unbranded painted-steel) target, from the wrist camera, using the saved C5 scene
(c5_target_override.usda; C5 material already bound). Same rule-based cases as finalval2 (NOT cherry-picked):
 h000 G1 pose-pick b2 (shadowed FAIL) vs full-pick b0 (shadow-free OK); h023 S1 full-pick b2 (=oracle, no shadow-free).
Writes results/c5_images/. Run: $ISAAC_SIM/python.sh c5_images.py
"""
import json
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
E4G = P.workdir('exp4'); IMG = E4G / 'results/c5_images'; IMG.mkdir(parents=True, exist_ok=True)
STAGE = P.C5_SCENE_USD
CAMERA = '/ur5/wrist_3_link/Camera'; EXTERNAL = '/Replicator/Camera_Xform/Camera'; TARGET = '/ur5/Cube'; DLIGHT = '/ur5/DistantLight'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
BUDGET = 256
SHOTS = [('h000', 'G1', 2, 'pose_pick_shadowed_FAIL'), ('h000', 'G1', 0, 'full_pick_shadowfree_OK'),
         ('h023', 'S1', 2, 'full_pick_eq_oracle_no_shadowfree')]
cases = {c['case_id']: c for c in json.loads(P.data('exp4', 'finalval2_cases.json').read_text())['cases']}
from isaacsim import SimulationApp
kit = SimulationApp({'headless': True})
import omni.usd, omni.timeline, carb.settings
import omni.replicator.core as rep
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.types import ArticulationAction
from pxr import Gf, Sdf, Usd, UsdGeom


def az_el_quat(az, el):
    az, el = np.deg2rad([az, el]); d = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)])
    src = np.array([0., 0., -1.]); ax = np.cross(src, d); n = np.linalg.norm(ax)
    if n < 1e-10:
        return Gf.Quatd(1, 0, 0, 0)
    ax /= n; h = np.arccos(np.clip(np.dot(src, d), -1, 1)) / 2
    return Gf.Quatd(float(np.cos(h)), *(ax * np.sin(h)))


s = carb.settings.get_settings()
for k, v in {'/rtx/rendermode': 'RealTimePathTracing', '/rtx/post/histogram/enabled': False, '/physics/updateToUsd': True}.items():
    (s.set_string if isinstance(v, str) else s.set_bool)(k, v)
rep.orchestrator.set_capture_on_play(False)
open_stage(str(STAGE))
while is_stage_loading():
    kit.update()
for _ in range(40):
    kit.update()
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
_tr = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(TARGET)))
OR_, OS_ = _tr.GetRotation(), _tr.GetScale()
omni.timeline.get_timeline_interface().play()
for _ in range(40):
    kit.update()
robot = SingleArticulation(prim_path='/ur5', name='c5i'); robot.initialize(); dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()
wr = rep.create.render_product(CAMERA, (512, 512), force_new=True, name='C5iW'); ex = rep.create.render_product(EXTERNAL, (480, 360), force_new=True, name='C5iE')
an = rep.AnnotatorRegistry.get_annotator('rgb'); an.attach(wr); ane = rep.AnnotatorRegistry.get_annotator('rgb'); ane.attach(ex)


def settle(n):
    for _ in range(n):
        kit.update()


def cap():
    for _ in range(max(6, BUDGET // 64)):
        rep.orchestrator.step(rt_subframes=64, pause_timeline=False)
    return np.asarray(an.get_data())[:, :, :3].astype(np.uint8), np.asarray(ane.get_data())[:, :, :3].astype(np.uint8)


def move(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())


def save(a, path, title):
    plt.figure(figsize=(4, 4)); plt.imshow(a); plt.title(title, fontsize=9); plt.axis('off'); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


hid_done = set()
for cid, cond, bi, label in SHOTS:
    c = cases[cid]; move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg']); settle(6)
    lt = c['conditions'][cond]['lights'][0]; dl = stage.GetPrimAtPath(DLIGHT); dl.GetAttribute('xformOp:orient').Set(az_el_quat(lt['az'], lt['el'])); dl.GetAttribute('inputs:intensity').Set(float(lt['intensity'])); settle(8)
    q = np.asarray(c['branches'][bi]['q_rad'], np.float32)[reorder]
    robot.set_joint_positions(q); robot.apply_action(ArticulationAction(joint_positions=q)); sim.update_articulations_kinematic(); settle(30)
    settle(6); _ = cap(); w, e = cap()
    save(w, IMG / f'{cid}_{cond}_b{bi}_wrist_C5_{label}.png', f'C5 {cid} {cond} b{bi} wrist\n{label}')
    save(e, IMG / f'{cid}_{cond}_b{bi}_external_C5_{label}.png', f'C5 {cid} {cond} b{bi} external\n{label}')
    print(f'[c5i] {cid} {cond} b{bi} {label}', flush=True)
    if (cid, cond) not in hid_done:
        prev = {}
        for p in rvis:
            a = UsdGeom.Imageable(stage.GetPrimAtPath(p)).GetVisibilityAttr(); prev[p] = (bool(a.HasAuthoredValueOpinion()), a.Get()); a.Set(UsdGeom.Tokens.invisible)
        settle(14); _ = cap(); w2, _ = cap()
        for p in rvis:
            a = UsdGeom.Imageable(stage.GetPrimAtPath(p)).GetVisibilityAttr(); au, va = prev[p]; a.Set(va) if au else a.Clear()
        settle(6)
        save(w2, IMG / f'{cid}_{cond}_wrist_C5_norobot.png', f'C5 {cid} {cond} no robot (baseline)')
        hid_done.add((cid, cond)); print(f'[c5i] {cid} {cond} no-robot', flush=True)
print('wrote', IMG)
kit.close()
