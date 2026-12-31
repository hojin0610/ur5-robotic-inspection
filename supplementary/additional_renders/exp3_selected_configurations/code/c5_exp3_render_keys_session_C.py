# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: todo7_c5_exp3_run_34.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""Exp3 — robot-shadow benchmark RENDER engine (per design, frozen).

For each (case, condition, method): reuse the Exp2 target placement + candidate branches +
method selection; set the condition's lighting; set the method's branch pose; render VISIBLE
(robot shown) and HIDDEN (robot removed) on the wrist cam (target mask + luminance) AND the
external cam (robot semantic, for PROXY-INDEPENDENT validity). Compute V, robot-induced
darkening (adaptive tau on M0∩M1), and the independent validity verdict. Collision/pose are
lighting-independent and joined from Exp2 in analysis.

Args (via argv): conditions (comma list, default = ALL SIX G1,G2,G3,G4,S1,S2), case_start, case_end, out_tag.
  The full C5 render used all 6 conditions (2952 = 123x4x6). Default now includes S2 so a plain re-run
  reproduces the full set; pass a subset explicitly if you only want some conditions.
  e.g. python.sh c5_exp3_run.py G1,S1 0 3 pilot  |  full: python.sh c5_exp3_run.py G1,G2,G3,G4,S1,S2 0 123 c5
Run: $ISAAC_SIM/python.sh exp3_run.py <conds> <start> <end> <tag>
"""
import json
import sys
from pathlib import Path

E3 = Path(ARCHIVE + '/inspection_exp3_shadow_20261031')
STAGE = E3 / 'scene/0521_1.usda'
CAMERA = '/ur5/wrist_3_link/Camera'; EXTERNAL = '/Replicator/Camera_Xform/Camera'
TARGET = '/ur5/Cube'; DLIGHT = '/ur5/DistantLight'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
METHODS = ['pose_only', 'pose_collision', 'pose_occlusion', 'pose_occ_collision']
BUDGET = 256; REPEATS = 2; DARKEN_FLOOR = 0.03
MIN_OVERLAP_PX = 500; MIN_ROBOT_PX = 200  # validity = external robot (vis>MIN & hid==0); global_change kept as diagnostic only

CONDS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['G1', 'G2', 'G3', 'G4', 'S1', 'S2']  # default = full 6 (incl S2)
CASE_START = int(sys.argv[2]) if len(sys.argv) > 2 else 0
CASE_END = int(sys.argv[3]) if len(sys.argv) > 3 else 123
TAG = sys.argv[4] if len(sys.argv) > 4 else 'run'
OUT = E3 / f'results/exp3_results_{TAG}.json'

from isaacsim import SimulationApp  # noqa
kit = SimulationApp({'headless': True})
import numpy as np  # noqa
import carb.settings, omni.timeline, omni.usd  # noqa
import omni.replicator.core as rep  # noqa
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage  # noqa
from isaacsim.core.prims import SingleArticulation  # noqa
from isaacsim.core.simulation_manager import SimulationManager  # noqa
from isaacsim.core.utils.types import ArticulationAction  # noqa
from pxr import Gf, Sdf, Semantics, Usd, UsdGeom, UsdLux, UsdShade  # noqa

data = json.loads((E3 / 'results/exp3_cases.json').read_text())
cases = data['cases'][CASE_START:CASE_END]


def az_el_quat(az, el):
    az, el = np.deg2rad([az, el]); d = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)])
    src = np.array([0., 0., -1.]); ax = np.cross(src, d); n = np.linalg.norm(ax)
    if n < 1e-10:
        return Gf.Quatd(1, 0, 0, 0)
    ax /= n; h = np.arccos(np.clip(np.dot(src, d), -1, 1)) / 2
    return Gf.Quatd(float(np.cos(h)), *(ax * np.sin(h)))


s = carb.settings.get_settings()
s.set_string('/rtx/rendermode', 'RealTimePathTracing'); s.set_bool('/rtx/post/histogram/enabled', False)
s.set_bool('/rtx/rtpt/cached/enabled', False); s.set_bool('/physics/updateToUsd', True)
rep.orchestrator.set_capture_on_play(False)
open_stage(str(STAGE))
while is_stage_loading():
    kit.update()
for _ in range(30):
    kit.update()
stage = omni.usd.get_context().get_stage()
# create two sphere lights for point-light conditions (off by default)
for i in range(2):
    p = f'/World/exp3_pt{i}'
    if not stage.GetPrimAtPath(p):
        sl = UsdLux.SphereLight.Define(stage, Sdf.Path(p))
        sl.AddTranslateOp(); sl.CreateIntensityAttr(0.0); sl.CreateRadiusAttr(0.05)
for p in ['/ur5/wrist_3_link/InspectionLight', '/World/case1_light']:
    pr = stage.GetPrimAtPath(p)
    if pr and pr.GetAttribute('inputs:intensity'):
        pr.GetAttribute('inputs:intensity').Set(0.0)
for cp in (CAMERA, EXTERNAL):
    pr = stage.GetPrimAtPath(cp); pr.CreateAttribute('omni:rtx:autoExposure:enabled', Sdf.ValueTypeNames.Bool).Set(False)
    for n, v in [('exposure:time', 0.02), ('exposure:fStop', 5.0), ('exposure:responsivity', 1.1026709)]:
        pr.CreateAttribute(n, Sdf.ValueTypeNames.Float).Set(v)
# robot semantics for external-view validity
rvis = []
for link in LINKS:
    for ch in stage.GetPrimAtPath('/ur5/' + link).GetChildren():
        if ch.GetName() not in ('Camera', 'InspectionLight') and ch.IsActive() and UsdGeom.Imageable(ch):
            rvis.append(ch.GetPath().pathString)
for p in rvis:
    sem = Semantics.SemanticsAPI.Apply(stage.GetPrimAtPath(p), 'Semantics')
    sem.CreateSemanticTypeAttr().Set('class'); sem.CreateSemanticDataAttr().Set('ur5_robot')
_tr = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(TARGET)))
OR_, OS_ = _tr.GetRotation(), _tr.GetScale()
# --- C5 paper target: bind unbranded painted-steel material (RUNTIME; original scene/material untouched) ---
_mesh = stage.GetPrimAtPath('/ur5/Cube/_08_pudding_box')
_c5m = UsdShade.Material.Define(stage, '/World/Looks/C5_painted_steel_blue')
_c5s = UsdShade.Shader.Define(stage, '/World/Looks/C5_painted_steel_blue/Shader'); _c5s.CreateIdAttr('UsdPreviewSurface')
_c5s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.30, 0.34, 0.40))
_c5s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.5)
_c5s.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.15)
_c5m.CreateSurfaceOutput().ConnectToSource(_c5s.ConnectableAPI(), 'surface')
UsdShade.MaterialBindingAPI(_mesh).Bind(_c5m)
for _ in range(8):
    kit.update()
print('[c5] C5 painted-steel material bound (runtime); original scene untouched.', flush=True)
omni.timeline.get_timeline_interface().play()
for _ in range(40):
    kit.update()
for _ in range(4):
    s.set_bool('/rtx/rtpt/cached/enabled', False)
    for _ in range(5):
        kit.update()
robot = SingleArticulation(prim_path='/ur5', name='e3'); robot.initialize()
dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()
wr = rep.create.render_product(CAMERA, (512, 512), force_new=True, name='E3W')
ex = rep.create.render_product(EXTERNAL, (480, 360), force_new=True, name='E3E')
wr_rgb = rep.AnnotatorRegistry.get_annotator('rgb'); wr_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
ex_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
wr_rgb.attach(wr); wr_seg.attach(wr); ex_seg.attach(ex)


def settle(n):
    for _ in range(n):
        kit.update()


def move_target(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())


def all_lights_off():
    stage.GetPrimAtPath(DLIGHT).GetAttribute('inputs:intensity').Set(0.0)
    for i in range(2):
        stage.GetPrimAtPath(f'/World/exp3_pt{i}').GetAttribute('inputs:intensity').Set(0.0)


def set_lights(lights):
    all_lights_off(); pti = 0
    for lt in lights:
        if lt['type'] == 'distant':
            d = stage.GetPrimAtPath(DLIGHT)
            d.GetAttribute('xformOp:orient').Set(az_el_quat(lt['az'], lt['el']))
            d.GetAttribute('inputs:intensity').Set(float(lt['intensity']))
        else:  # sphere point light
            p = stage.GetPrimAtPath(f'/World/exp3_pt{pti}')
            p.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*lt['pos']))
            p.GetAttribute('inputs:intensity').Set(float(lt['intensity']))
            p.GetAttribute('inputs:radius').Set(float(lt.get('radius', 0.05)))
            pti += 1


def lum(rgb):
    x = np.asarray(rgb, np.float32)[:, :, :3] / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def seg_px_mask(an, label):
    sd = an.get_data()
    if not (isinstance(sd, dict) and sd.get('data') is not None):
        return None, None
    labels = sd.get('info', {}).get('idToLabels', {}); ids = [int(k) for k, v in labels.items() if label in str(v)]
    arr = np.squeeze(np.asarray(sd['data']))
    m = np.isin(arr, ids) if ids else np.zeros(arr.shape, bool)
    return int(m.sum()), m


def capture():
    chunk = 64; nsteps = max(4, BUDGET // chunk)
    for _ in range(nsteps):
        rep.orchestrator.step(rt_subframes=chunk, pause_timeline=False)
    tpx, tmask = seg_px_mask(wr_seg, 'target_cube')
    erobot, _ = seg_px_mask(ex_seg, 'ur5_robot')
    rgb = np.asarray(wr_rgb.get_data())[:, :, :3].astype(np.uint8)
    seg_ok = tmask is not None and erobot is not None
    return rgb, tmask, erobot, seg_ok


def warmup_target(maxtries=8):
    """flush the semantic idToLabels lag after a target move: render (robot visible) until the
    target mask is live, so the shared-hidden M0 captured next isn't empty/stale."""
    for _ in range(maxtries):
        settle(6); _, tm, _, ok = capture()
        if ok and tm is not None and int(tm.sum()) > 1000:
            return True
    return False


def render_hidden():
    """robot hidden; render the no-robot reference ONCE per (case,condition). Robot pose is
    irrelevant when hidden, so this is shared by all methods. Returns (m0, y0, y0s, ext_hid, seg_ok)."""
    prev = {}
    for p in rvis:
        a = UsdGeom.Imageable(stage.GetPrimAtPath(p)).GetVisibilityAttr(); prev[p] = (bool(a.HasAuthoredValueOpinion()), a.Get()); a.Set(UsdGeom.Tokens.invisible)
    # robust warmup: the FIRST hide-toggle per case lags (semantic/visibility toggle) and yields an
    # empty M0; render until the robot-removed target mask is actually live before measuring.
    settle(14)
    for _ in range(8):
        settle(6); rr = capture()
        if rr[3] and rr[1] is not None and int(rr[1].sum()) > 1000:
            break
    caps = [capture() for _ in range(REPEATS)]
    for p in rvis:
        a = UsdGeom.Imageable(stage.GetPrimAtPath(p)).GetVisibilityAttr(); au, va = prev[p]; a.Set(va) if au else a.Clear()
    settle(6)
    seg_ok = all(c[3] for c in caps)
    m0 = caps[0][1]; ext_hid = caps[0][2]
    y0s = np.stack([lum(c[0]) for c in caps]); y0 = y0s.mean(0)
    return m0, y0, y0s, ext_hid, seg_ok


def render_visible(q):
    """robot visible at pose q. Returns (m1, y1, y1s, ext_vis, seg_ok)."""
    robot.set_joint_positions(q); robot.apply_action(ArticulationAction(joint_positions=q))
    sim.update_articulations_kinematic(); settle(30); sim.update_articulations_kinematic(); settle(6)
    settle(6); _ = capture()
    caps = [capture() for _ in range(REPEATS)]
    seg_ok = all(c[3] for c in caps)
    m1 = caps[0][1]; ext_vis = caps[0][2]
    y1s = np.stack([lum(c[0]) for c in caps]); y1 = y1s.mean(0)
    return m1, y1, y1s, ext_vis, seg_ok


def combine(m0, y0, y0s, ext_hid, hseg, m1, y1, y1s, ext_vis, vseg):
    """proxy-INDEPENDENT validity (external robot toggle verification) + V + adaptive-tau darkening.
    global_change is recorded as a diagnostic only, NOT a gate (ext check + lockstep rendering
    already verify freshness; gating on it would wrongly exclude legit zero-darkening cases)."""
    seg_ok = hseg and vseg
    overlap = (m0 & m1) if (m0 is not None and m1 is not None) else None
    opx = int(overlap.sum()) if overlap is not None else 0
    gchange = float(np.mean(np.abs(y1 - y0)))
    status = 'ok'
    if not seg_ok:
        status = 'bad_segmentation'
    elif ext_hid is None or ext_vis is None:
        status = 'no_external'
    elif ext_vis < MIN_ROBOT_PX:
        status = 'robot_not_in_external_view'
    elif ext_hid > 0:
        status = 'stale_or_toggle_failed'       # hidden frame still shows the robot -> stale
    elif opx < MIN_OVERLAP_PX:
        status = 'insufficient_overlap'
    elif m1 is not None and int(m1.sum()) > MIN_OVERLAP_PX and opx < 0.8 * int(m1.sum()):
        status = 'stale_target_mismatch'        # M1 must be a subset of M0 (hiding only reveals more);
        #                                         low overlap => M0 at a stale/mismoved target position
    valid = status == 'ok'
    V = float(opx / m0.sum()) if (m0 is not None and m0.any()) else None
    res = {'measurable': valid, 'status': status, 'V': V, 'overlap_px': opx, 'measured_area_frac': V,
           'm0_px': int(m0.sum()) if m0 is not None else None, 'm1_px': int(m1.sum()) if m1 is not None else None,
           'ext_robot_vis': ext_vis, 'ext_robot_hid': ext_hid, 'global_change': gchange}
    if valid:
        noise = float(np.percentile(np.maximum(np.max(np.abs(y0s - y0), 0), np.max(np.abs(y1s - y1), 0))[overlap], 99))
        tau = max(DARKEN_FLOOR, 3.0 * noise); diff = y0 - y1
        res.update({'noise_p99': noise, 'tau': tau, 'darkening': float((overlap & (diff > tau)).sum() / opx),
                    'mean_luminance_drop': float(np.mean(diff[overlap]))})
    else:
        res.update({'noise_p99': None, 'tau': None, 'darkening': None, 'mean_luminance_drop': None})
    return res


# ======================================================================================================
# SESSION C DRIVER (2026-12-12). Lines above = c5_exp3_run.py lines 1-264 VERBATIM (sha256 9d5a4d31... source):
# stage 0521_1.usda (E3), runtime C5 binding, exposure, lights (set_lights incl. 2 sphere prims), render products,
# capture / warmup_target / render_hidden / render_visible / combine -- unchanged. The original main loop
# (method_selection, writes into inspection_exp3_shadow.../results) is NOT used: the 34 (case, condition, branch) keys
# come from search/keys_34.json (fixed key list; no method_selection re-run) and every output goes ONLY to
# UR5_TODO_<run>/raw/todo7. Adapted from the verified T11 G2/S2 driver; difference: the light check is generalised to
# every light type of the stored condition (distant: world emission read-back vs az_el_to_dir(label)@R_parent, label
# unmodified; sphere: world position / intensity / radius read-back vs stored) plus a whole-stage light inventory
# (active lights must be exactly the configured ones). Per case: move_target -> warmup; per condition (original CONDS
# order G1,G2,G3,G4,S1,S2): set_lights -> warmup -> render_visible(listed branch) -> render_hidden LAST (shared only
# within this case+condition group) -> combine(). Run: python.sh todo7_c5_exp3_run_34.py G1,G2,G3,G4,S1,S2 0 123 todo7 <max|all>
# ======================================================================================================
import hashlib, os, uuid, traceback
from datetime import datetime, timezone
WD = Path(ARCHIVE + '/UR5_TODO_20261212T231022')
RAW = WD / 'raw/todo7'; GRP = RAW / 'groups'; GRP.mkdir(parents=True, exist_ok=True)
CKPT = RAW / 'todo7_results.json'; ATT = RAW / '_attempt.json'; CRASH = RAW / '_crashes.json'
MAXG = sys.argv[5] if len(sys.argv) > 5 else 'all'
SESSION_ID = 'todo7_c5_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
KEYS = json.loads((WD / 'search/keys_34.json').read_text())
KEYEXP = {(k['case_id'], k['condition']): k for k in KEYS}
CASE2 = {c['case_id']: c for c in json.loads(Path(ARCHIVE + '/inspection_exp2_selfocclusion_20261031/results/exp2_cases.json').read_text())['cases']}
BYID = {c['case_id']: c for c in data['cases']}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(p, o):
    t = p.with_name(p.name + '.tmp'); t.write_text(json.dumps(o, indent=1, default=str) + '\n'); t.replace(p)


ck = json.loads(CKPT.read_text()) if CKPT.exists() else {'records': {}, 'groups': {}, 'sessions': []}
if len(sys.argv) > 6 and sys.argv[6] == 'retry_failed':  # one retry of TECH_FAILURE groups; history kept
    ck.setdefault('failed_attempts', [])
    for gname in [gn for gn, gv in ck['groups'].items() if gv.get('status') == 'TECH_FAILURE']:
        ck['failed_attempts'].append({'group': gname, 'group_record': ck['groups'].pop(gname),
                                      'key_records': {k: ck['records'].pop(k) for k in list(ck['records']) if ck['records'][k].get('group') == gname}})
crashes = json.loads(CRASH.read_text()) if CRASH.exists() else {}
if ATT.exists():
    a = json.loads(ATT.read_text())
    if a.get('group') and a['group'] not in ck['groups']:
        crashes[a['group']] = crashes.get(a['group'], 0) + 1
        atomic_json(CRASH, crashes)
        print(f'[todo7] previous process died inside group {a["group"]} (count {crashes[a["group"]]})', flush=True)
    ATT.unlink()

cp_an = rep.AnnotatorRegistry.get_annotator('CameraParams'); cp_an.attach(wr)


def _cp():
    d = cp_an.get_data(); o = {}
    for k in ('cameraViewTransform', 'cameraProjection', 'renderProductResolution', 'cameraFocalLength', 'cameraAperture', 'cameraNearFar'):
        if isinstance(d, dict) and k in d:
            try:
                o[k] = np.asarray(d[k]).tolist()
            except Exception:
                o[k] = str(d[k])
    return o


LOG = []; PHASE = {'tag': 'init'}
_engine_capture = capture


def capture():  # identical return value; also logs raw outputs of every capture
    rgb, tmask, erobot, seg_ok = _engine_capture()
    sd = wr_seg.get_data()
    raw = np.squeeze(np.asarray(sd['data'])) if isinstance(sd, dict) and sd.get('data') is not None else None
    LOG.append({'phase': PHASE['tag'], 'rgb': rgb, 'tmask': tmask, 'erobot': erobot, 'seg_ok': seg_ok,
                'seg_shape': None if raw is None else list(raw.shape), 'cam': _cp()})
    return rgb, tmask, erobot, seg_ok


def usd_pose(path):
    m = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    q = Gf.Transform(m).GetRotation().GetQuat().GetNormalized(); v = q.GetImaginary()
    return [*[float(x) for x in m.ExtractTranslation()], float(v[0]), float(v[1]), float(v[2]), float(q.GetReal())]


def rot_err_deg(a, b):
    from scipy.spatial.transform import Rotation as Rr
    return float((Rr.from_quat(a).inv() * Rr.from_quat(b)).magnitude() * 180 / np.pi)


def vec_angle_deg(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), float(np.dot(a, b)))))


def light_inventory():
    inv = []
    for pr in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        tn = pr.GetTypeName()
        if not (pr.HasAPI(UsdLux.LightAPI) or tn.endswith('Light')):
            continue
        ia = pr.GetAttribute('inputs:intensity'); it = float(ia.Get()) if ia and ia.Get() is not None else None
        vis = str(UsdGeom.Imageable(pr).ComputeVisibility()) if UsdGeom.Imageable(pr) else 'n/a'
        m = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(pr)
        e = {'path': pr.GetPath().pathString, 'type': tn, 'intensity': it, 'visibility': vis, 'prim_active': pr.IsActive(),
             'world_translation': [float(x) for x in m.ExtractTranslation()]}
        for an in ('inputs:radius', 'inputs:angle', 'inputs:exposure', 'inputs:color', 'inputs:enableColorTemperature'):
            at = pr.GetAttribute(an)
            if at and at.Get() is not None:
                v = at.Get(); e[an] = list(v) if hasattr(v, '__len__') else v
        if tn == 'DistantLight':
            d = m.TransformDir(Gf.Vec3d(0, 0, -1)); d = np.asarray([d[0], d[1], d[2]], float); e['world_emission_dir'] = (d / np.linalg.norm(d)).tolist()
            q = pr.GetAttribute('xformOp:orient').Get(); e['local_orient_wxyz'] = [float(q.GetReal()), *[float(x) for x in q.GetImaginary()]] if q is not None else None
        if tn == 'SphereLight':
            tr = pr.GetAttribute('xformOp:translate').Get(); e['local_translate'] = list(tr) if tr is not None else None
        e['emitting'] = bool(pr.IsActive() and vis != 'invisible' and (it or 0) > 0)
        inv.append(e)
    return inv


def light_check(cfg_lights, expected):
    inv = light_inventory(); by = {e['path']: e for e in inv}
    exp_paths = []; items = []; ok = True; pti = 0
    for lt, ex in zip(cfg_lights, expected):
        if lt['type'] == 'distant':
            e = by[DLIGHT]; exp_paths.append(DLIGHT)
            ang = vec_angle_deg(e['world_emission_dir'], ex['expected_world_emission'])
            it_ok = abs(e['intensity'] - float(lt['intensity'])) < 1e-3
            items.append({'type': 'distant', 'path': DLIGHT, 'label_az': lt['az'], 'label_el': lt['el'], 'label_passed_to_set_lights_unmodified': True,
                          'expected_world_emission_offline': ex['expected_world_emission'], 'readback_world_emission': e['world_emission_dir'],
                          'angle_deg': ang, 'intensity_label': lt['intensity'], 'intensity_readback': e['intensity'], 'angle_readback': e.get('inputs:angle'),
                          'ok': bool(ang <= 0.01 and it_ok)})
            ok &= items[-1]['ok']
        else:
            p = f'/World/exp3_pt{pti}'; pti += 1; e = by[p]; exp_paths.append(p)
            pe = float(np.linalg.norm(np.asarray(e['world_translation']) - np.asarray(lt['pos'], float)))
            it_ok = abs(e['intensity'] - float(lt['intensity'])) < 1e-3; r_ok = abs(float(e.get('inputs:radius', -1)) - float(lt.get('radius', 0.05))) < 1e-6
            items.append({'type': lt['type'], 'path': p, 'stored_pos': lt['pos'], 'readback_world_pos': e['world_translation'], 'readback_local_translate': e.get('local_translate'),
                          'pos_err_m': pe, 'intensity_stored': lt['intensity'], 'intensity_readback': e['intensity'],
                          'radius_stored': lt.get('radius', 0.05), 'radius_readback': e.get('inputs:radius'), 'ok': bool(pe <= 1e-6 and it_ok and r_ok)})
            ok &= items[-1]['ok']
    emitting = sorted(e['path'] for e in inv if e['emitting'])
    set_ok = emitting == sorted(exp_paths)
    return {'n_lights_configured': len(cfg_lights), 'items': items, 'emitting_lights': emitting, 'expected_emitting': sorted(exp_paths),
            'emitting_set_ok': set_ok, 'light_ok': bool(ok and set_ok), 'inventory': inv}


def settings_rb():
    return {k: s.get(k) for k in ['/rtx/rendermode', '/rtx/rtpt/maxBounces', '/rtx/post/histogram/enabled', '/rtx/rtpt/cached/enabled',
                                  '/rtx/post/aa/op', '/rtx/post/tonemap/op', '/rtx/rtpt/spp', '/physics/updateToUsd']}


def material_state():
    mesh = stage.GetPrimAtPath('/ur5/Cube/_08_pudding_box')
    tg = UsdShade.MaterialBindingAPI(mesh).GetDirectBindingRel().GetTargets()
    sh = stage.GetPrimAtPath('/World/Looks/C5_painted_steel_blue/Shader')
    vals = {n: (list(sh.GetAttribute('inputs:' + n).Get()) if n == 'diffuseColor' else sh.GetAttribute('inputs:' + n).Get()) for n in ('diffuseColor', 'roughness', 'metallic')} if sh else None
    cb = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
    return {'direct_binding_targets': [str(t) for t in tg], 'c5_shader_inputs': vals, 'compute_bound_material': str(cb[0].GetPath()) if cb and cb[0] else None}


def exposure_state():
    o = {}
    for cp_ in (CAMERA, EXTERNAL):
        pr = stage.GetPrimAtPath(cp_)
        o[cp_] = {n: pr.GetAttribute(n).Get() for n in ('omni:rtx:autoExposure:enabled', 'exposure:time', 'exposure:fStop', 'exposure:responsivity') if pr.GetAttribute(n)}
    return o


def pose_state(cid, q_cmd):
    meas = np.asarray(robot.get_joint_positions(), float).reshape(-1)
    cam = usd_pose(CAMERA); ref = CASE2[cid]['camera_pose_world']
    pe = float(np.linalg.norm(np.asarray(cam[:3]) - np.asarray(ref['position_m']))); re_ = rot_err_deg(cam[3:], ref['rotation_xyzw'])
    je = float(np.max(np.abs(meas - q_cmd)))
    return {'dof_order': dof, 'q_commanded_dof_order': [float(x) for x in q_cmd], 'q_measured_dof_order': meas.tolist(),
            'max_joint_err_rad': je, 'camera_world_usd_xyz_xyzw': cam, 'camera_ref_exp2': ref,
            'camera_err_position_m': pe, 'camera_err_rotation_deg': re_,
            'pose_ok': bool(je <= 0.002 and pe <= 0.001 and re_ <= 0.1),
            'target_world_xyz_xyzw': usd_pose(TARGET)}


def save_state(path, entries):
    np.savez_compressed(path, rgb=np.stack([e['rgb'] for e in entries]),
                        target_mask=np.stack([e['tmask'] if e['tmask'] is not None else np.zeros((512, 512), bool) for e in entries]),
                        target_mask_present=np.array([e['tmask'] is not None for e in entries]),
                        Y_reps=np.stack([lum(e['rgb']) for e in entries]),
                        ext_robot_px=np.array([-1 if e['erobot'] is None else e['erobot'] for e in entries]))
    return {'file': str(path.relative_to(WD)), 'sha256': sha_file(path),
            'reps': [{'phase': e['phase'], 'seg_ok': e['seg_ok'], 'seg_shape': e['seg_shape'],
                      'target_px': None if e['tmask'] is None else int(e['tmask'].sum()), 'ext_robot_px': e['erobot'],
                      'camera_params': e['cam']} for e in entries]}


groups = {}
for k in KEYS:
    groups.setdefault((k['case_id'], k['condition']), []).append(k['branch_index'])
case_order = [c['case_id'] for c in data['cases']]
order = sorted(groups, key=lambda g: (case_order.index(g[0]), CONDS.index(g[1])))
todo = [g for g in order if f'{g[0]}_{g[1]}' not in ck['groups']]
if MAXG != 'all':
    todo = todo[:int(MAXG)]
ck['sessions'].append({'session_id': SESSION_ID, 'started_utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
                       'isaac_version': (Path(_os.environ.get('ISAAC_PATH', '.')) / 'VERSION').read_text().strip(),
                       'driver': Path('/proc/driver/nvidia/version').read_text().splitlines()[0],
                       'gpu_nvidia_smi': __import__('subprocess').run(['nvidia-smi', '--query-gpu=name,driver_version,uuid,pci.bus_id', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip(),
                       'stage': str(STAGE), 'stage_sha256': sha_file(STAGE), 'engine_sha256_source': sha_file(Path(ARCHIVE + '/inspection_exp4geom_20261105/code/c5_exp3_run.py')),
                       'cases_json_sha256': sha_file(E3 / 'results/exp3_cases.json'),
                       'driver_script_sha256': sha_file(Path(__file__)), 'settings_readback_start': settings_rb(), 'material': material_state(), 'exposure': exposure_state(),
                       'applied': {'BUDGET': BUDGET, 'chunk': 64, 'steps_per_capture': max(4, BUDGET // 64), 'REPEATS': REPEATS,
                                   'DARKEN_FLOOR': DARKEN_FLOOR, 'MIN_OVERLAP_PX': MIN_OVERLAP_PX, 'MIN_ROBOT_PX': MIN_ROBOT_PX, 'resolution_wrist': [512, 512], 'resolution_external': [480, 360]},
                       'groups_planned': [f'{g[0]}_{g[1]}' for g in todo]})
atomic_json(CKPT, ck)
print(f'[todo7] session {SESSION_ID}: {len(todo)} groups to do ({len(ck["groups"])} already done)', flush=True)

cur_case = None
try:
    for (cid, cond) in todo:
        gname = f'{cid}_{cond}'
        branches = sorted(groups[(cid, cond)])
        if crashes.get(gname, 0) >= 2:
            g = {'group': gname, 'session_id': SESSION_ID, 'status': 'TECH_FAILURE', 'cause': f'process died inside this group {crashes[gname]} times (native crash/kill); skipped'}
            ck['groups'][gname] = g
            for b in branches:
                ck['records'][f'{cid}/{cond}/br{b}'] = {'key': f'{cid}/{cond}/br{b}', 'case_id': cid, 'condition': cond, 'branch_index': b, 'group': gname,
                                                        'final': 'TECH_FAILURE', 'cause': g['cause'], 'session_id': SESSION_ID}
            atomic_json(CKPT, ck); continue
        atomic_json(ATT, {'group': gname, 'session_id': SESSION_ID, 'at': datetime.now(timezone.utc).isoformat()})
        gd = GRP / gname; gd.mkdir(exist_ok=True)
        c = BYID[cid]
        try:
            if cur_case != cid:
                PHASE['tag'] = 'warmup_after_move'
                tx, ty = c['target_xy']
                move_target(tx, ty, c['target_z'], c['target_yaw_deg']); settle(8)
                warmup_target(); cur_case = cid
            cc = c['conditions'][cond]
            PHASE['tag'] = 'warmup_after_light'
            set_lights(cc['lights']); settle(10)
            warmup_target()
            ke = KEYEXP[(cid, cond)]
            assert cc['lights'] == ke['lights_stored'], 'stored lights changed vs key list'
            g = {'group': gname, 'session_id': SESSION_ID, 'case': {'target_xy': c['target_xy'], 'target_z': c['target_z'],
                 'target_yaw_deg': c['target_yaw_deg'], 'light_cfg': cc}, 'light_check': light_check(cc['lights'], ke['lights_expected_offline']),
                 'settings_readback': settings_rb(), 'material': material_state(), 'exposure': exposure_state(), 'visible': {}, 'started_utc': datetime.now(timezone.utc).isoformat()}
            lc = g['light_check']
            print(f'[todo7] {gname} lights={[(i["type"], round(i.get("angle_deg", i.get("pos_err_m", -1)), 9), i["ok"]) for i in lc["items"]]} '
                  f'emitting={lc["emitting_lights"]} light_ok={lc["light_ok"]}', flush=True)
            vis = {}
            for b in branches:
                PHASE['tag'] = f'render_visible_br{b}'
                n0 = len(LOG)
                q = np.asarray(c['branches'][b]['q_rad'], np.float32)[reorder]
                vis[b] = render_visible(q)
                caps = LOG[n0:]; meas, pre = caps[-REPEATS:], caps[:-REPEATS]
                same = bool(np.array_equal(np.stack([lum(e['rgb']) for e in meas]), vis[b][2]))
                ps = pose_state(cid, q)
                st = save_state(gd / f'visible_br{b}.npz', meas)
                from PIL import Image as _I
                _I.fromarray(meas[0]['rgb']).save(gd / f'visible_br{b}_rep0.png')
                g['visible'][f'br{b}'] = {'pose': ps, 'n_discard_or_warmup': len(pre), 'n_measurement_repeats': len(meas),
                                          'logged_equals_engine_average_input': same, 'data': st,
                                          'q_identical_exp2_exp3': c['branches'][b]['q_rad'] == CASE2[cid]['branches'][b]['q_rad']}
                print(f'[todo7] {gname} br{b}: m1={None if vis[b][0] is None else int(vis[b][0].sum())} jerr={ps["max_joint_err_rad"]:.1e} '
                      f'cam={ps["camera_err_position_m"]*1e3:.3f}mm/{ps["camera_err_rotation_deg"]:.4f}deg pose_ok={ps["pose_ok"]}', flush=True)
            PHASE['tag'] = 'render_hidden'
            n0 = len(LOG)
            hid = render_hidden()
            caps = LOG[n0:]; meas, pre = caps[-REPEATS:], caps[:-REPEATS]
            same = bool(np.array_equal(np.stack([lum(e['rgb']) for e in meas]), hid[2]))
            g['hidden'] = {'n_discard_or_warmup': len(pre), 'n_measurement_repeats': len(meas), 'logged_equals_engine_average_input': same,
                           'camera_world_usd_xyz_xyzw': usd_pose(CAMERA), 'robot_branch_pose_during_hidden': branches[-1],
                           'data': save_state(gd / 'hidden.npz', meas)}
            from PIL import Image as _I
            _I.fromarray(meas[0]['rgb']).save(gd / 'hidden_rep0.png')
            g['combine'] = {}
            for b in branches:
                r = combine(*hid, *vis[b]); g['combine'][f'br{b}'] = r
                key = f'{cid}/{cond}/br{b}'
                ps = g['visible'][f'br{b}']['pose']
                if not ps['pose_ok']:
                    final = 'TECH_FAILURE'; cause = 'pose not reproduced (joint>0.002rad or camera>1mm/0.1deg)'
                elif not lc['light_ok']:
                    final = 'TECH_FAILURE'; cause = 'light not reproduced (direction/position/intensity/radius read-back or emitting-light set)'
                elif r['status'] == 'ok':
                    final = 'NEW_MEASURED'; cause = None
                elif r['status'] == 'insufficient_overlap':
                    final = 'NEW_D_NOT_MEASURABLE'; cause = 'insufficient_overlap (original rule: D=null, V kept)' + (' ; R empty' if r['overlap_px'] == 0 else '')
                else:
                    final = 'TECH_FAILURE'; cause = f'original validity status {r["status"]}'
                ck['records'][key] = {'key': key, 'case_id': cid, 'condition': cond, 'branch_index': b, 'final': final, 'cause': cause,
                                      'session_id': SESSION_ID, 'group': gname, 'provenance': 'NEW_CAPTURE (UR5 TODO 7, separate run 2026-12-12, E3 scene + runtime C5)', **r,
                                      'pose_ok': ps['pose_ok'], 'max_joint_err_rad': ps['max_joint_err_rad'],
                                      'camera_err_position_m': ps['camera_err_position_m'], 'camera_err_rotation_deg': ps['camera_err_rotation_deg'],
                                      'visible_file': g['visible'][f'br{b}']['data']['file'], 'visible_sha256': g['visible'][f'br{b}']['data']['sha256'],
                                      'hidden_file': g['hidden']['data']['file'], 'hidden_sha256': g['hidden']['data']['sha256'],
                                      'lights_stored': cc['lights'], 'light_ok': lc['light_ok'],
                                      'light_items': [{k_: v_ for k_, v_ in i.items()} for i in lc['items']], 'emitting_lights': lc['emitting_lights']}
                print(f'[todo7] {key}: {final} status={r["status"]} V={r["V"]} D={r["darkening"]} tau={r["tau"]}', flush=True)
            g['status'] = 'done'; g['finished_utc'] = datetime.now(timezone.utc).isoformat()
            g['light_check_end'] = light_check(cc['lights'], ke['lights_expected_offline'])
            (gd / 'group.json').write_text(json.dumps(g, indent=1, default=str) + '\n')
            ck['groups'][gname] = {'status': 'done', 'session_id': SESSION_ID, 'group_json_sha256': sha_file(gd / 'group.json')}
        except Exception:
            tb = traceback.format_exc(); print('[todo7] GROUP ERROR', gname, tb, flush=True)
            ck['groups'][gname] = {'status': 'TECH_FAILURE', 'session_id': SESSION_ID, 'cause': 'python exception', 'traceback': tb}
            for b in branches:
                ck['records'][f'{cid}/{cond}/br{b}'] = {'key': f'{cid}/{cond}/br{b}', 'case_id': cid, 'condition': cond, 'branch_index': b, 'group': gname,
                                                        'final': 'TECH_FAILURE', 'cause': 'python exception: ' + tb.strip().splitlines()[-1], 'session_id': SESSION_ID}
            cur_case = None
        LOG.clear()
        atomic_json(CKPT, ck)
        ATT.unlink(missing_ok=True)
    ck['sessions'][-1]['finished_utc'] = datetime.now(timezone.utc).isoformat()
    ck['sessions'][-1]['settings_readback_end'] = settings_rb()
    atomic_json(CKPT, ck)
    print(f'[todo7] SESSION DONE {SESSION_ID}: groups done {len(ck["groups"])}, records {len(ck["records"])}', flush=True)
except Exception:
    print('[todo7] FATAL', traceback.format_exc(), flush=True)
finally:
    try:
        kit.close()
    except Exception:
        pass
