# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: todo6_c5_render_X1.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""All-branch render (V + robot-induced darkening) for the 20+ new cases, G1/S1. Proven pipeline:
visible-first, shared no-robot M0, external-cam robot-semantic validity, 256 subframes (4x64), REPEATS=2,
adaptive tau. Writes results/finalval2_render.json. (Render used for EVAL only; selection is geometric.)
Run: $ISAAC_SIM/python.sh render_newcases.py [start] [end]
"""
import json
import sys
from pathlib import Path
E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
STAGE = Path(ARCHIVE + '/inspection_exp4geom_20261105/scene/c5_target_override.usda')
CAMERA = '/ur5/wrist_3_link/Camera'; EXTERNAL = '/Replicator/Camera_Xform/Camera'; TARGET = '/ur5/Cube'; DLIGHT = '/ur5/DistantLight'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
CONDS = ['G1', 'S1']; BUDGET = 256; REPEATS = 2; DARKEN_FLOOR = 0.03; MIN_OVERLAP_PX = 500; MIN_ROBOT_PX = 200
START = int(sys.argv[1]) if len(sys.argv) > 1 else 0
END = int(sys.argv[2]) if len(sys.argv) > 2 else 999
OUT = E4G / 'results/c5_finalval2_render.json'
from isaacsim import SimulationApp  # noqa
kit = SimulationApp({'headless': True})
import numpy as np  # noqa
import carb.settings, omni.timeline, omni.usd  # noqa
import omni.replicator.core as rep  # noqa
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage  # noqa
from isaacsim.core.prims import SingleArticulation  # noqa
from isaacsim.core.simulation_manager import SimulationManager  # noqa
from isaacsim.core.utils.types import ArticulationAction  # noqa
from pxr import Gf, Sdf, Semantics, Usd, UsdGeom  # noqa
cases = json.loads((E4G / 'results/finalval2_cases.json').read_text())['cases'][START:END]


def az_el_quat(az, el):
    az, el = np.deg2rad([az, el]); d = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)])
    src = np.array([0., 0., -1.]); ax = np.cross(src, d); n = np.linalg.norm(ax)
    if n < 1e-10:
        return Gf.Quatd(1, 0, 0, 0)
    ax /= n; h = np.arccos(np.clip(np.dot(src, d), -1, 1)) / 2
    return Gf.Quatd(float(np.cos(h)), *(ax * np.sin(h)))


s = carb.settings.get_settings()
INT = {'/rtx/rendermode': 'RealTimePathTracing', '/rtx/post/histogram/enabled': False, '/rtx/rtpt/cached/enabled': False, '/physics/updateToUsd': True}
for k, v in INT.items():
    (s.set_string if isinstance(v, str) else s.set_bool)(k, v)
rep.orchestrator.set_capture_on_play(False)
open_stage(str(STAGE))
while is_stage_loading():
    kit.update()
for _ in range(30):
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
for p in rvis:
    sem = Semantics.SemanticsAPI.Apply(stage.GetPrimAtPath(p), 'Semantics'); sem.CreateSemanticTypeAttr().Set('class'); sem.CreateSemanticDataAttr().Set('ur5_robot')
_tr = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(TARGET)))
OR_, OS_ = _tr.GetRotation(), _tr.GetScale()
omni.timeline.get_timeline_interface().play()
for _ in range(40):
    kit.update()
for _ in range(4):
    s.set_bool('/rtx/rtpt/cached/enabled', False)
    for _ in range(5):
        kit.update()
mism = [k for k in INT if s.get(k) != INT[k]]; print('[rn] settings mismatches:', mism, flush=True)
robot = SingleArticulation(prim_path='/ur5', name='c5r'); robot.initialize(); dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()
wr = rep.create.render_product(CAMERA, (512, 512), force_new=True, name='C5W'); ex = rep.create.render_product(EXTERNAL, (480, 360), force_new=True, name='C5E')
wr_rgb = rep.AnnotatorRegistry.get_annotator('rgb'); wr_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False}); ex_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
wr_rgb.attach(wr); wr_seg.attach(wr); ex_seg.attach(ex)


def settle(n):
    for _ in range(n):
        kit.update()


def lum(rgb):
    x = np.asarray(rgb, np.float32)[:, :, :3] / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def segm(an, lab):
    sd = an.get_data()
    if not (isinstance(sd, dict) and sd.get('data') is not None):
        return None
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
    if not seg_ok:
        st = 'bad_seg'
    elif ev is None or ev < MIN_ROBOT_PX:
        st = 'robot_not_in_ext'
    elif eh != 0:
        st = 'stale_toggle'
    elif opx < MIN_OVERLAP_PX:
        st = 'insufficient_overlap'
    elif m1 is not None and int(m1.sum()) > MIN_OVERLAP_PX and opx < 0.8 * int(m1.sum()):
        st = 'stale_target_mismatch'
    V = float(opx / m0.sum()) if (m0 is not None and m0.any()) else None
    res = {'measurable': st == 'ok', 'status': st, 'V': V, 'overlap_px': opx, 'm1_px': int(m1.sum()) if m1 is not None else None}
    if st == 'ok':
        noise = float(np.percentile(np.maximum(np.max(np.abs(y0s - y0), 0), np.max(np.abs(y1s - y1), 0))[ov], 99)); tau = max(DARKEN_FLOOR, 3 * noise)
        res.update({'tau': tau, 'darkening': float((ov & ((y0 - y1) > tau)).sum() / opx)})
    else:
        res.update({'tau': None, 'darkening': None})
    return res


# ======================================================================================================
# h004 LIGHT-DIRECTION DRIVER (2026-12-12). Lines above = E4 code/c5_render.py lines 1-172 VERBATIM (sha256 31ec6ab5... source):
# stage scene/c5_target_override.usda (C5 material override on the ablation 0521_1.usda), RTPT settings, exposure
# 0.02/5.0/1.1026709, wrist 512x512 + external 480x360, cap() 4x64 subframes, warm(), move(), setlights() (distant),
# render_vis() / render_hid() / combine() -- unchanged. The original main loop (all 8 branches, G1/S1, writes into
# inspection_exp4geom.../results) is NOT used. One new group: h004 / X1 (single distant light, az label 325.0 unmodified,
# el 5.0, I 5000), visible branches A=br2, B=br0, C=br3 captured in ascending index order (original loop order), hidden
# reference captured LAST in the same session and shared only by these three. Outputs only to UR5_TODO_<run>/raw/todo6.
# Run: python.sh todo6_c5_render_X1.py 0 25
# ======================================================================================================
import hashlib, uuid, traceback
from datetime import datetime, timezone
from pxr import UsdLux, UsdShade  # noqa  (read-back only)
WD = Path(ARCHIVE + '/UR5_TODO_20261212T231022')
RAW = WD / 'raw/todo6'; GD = RAW / 'groups/h004_X1'; GD.mkdir(parents=True, exist_ok=True)
SESSION_ID = 'todo6_c5_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
CID = 'h004'; COND = 'X1'; BRANCHES = [0, 2, 3]; ROLE = {2: 'A', 0: 'B', 3: 'C'}
X1_LIGHTS = [{'type': 'distant', 'az': 325.0, 'el': 5.0, 'intensity': 5000.0}]
X1_EXPECTED_EMISSION = np.array([0.8160349430, 0.5713937769, -0.0871557427]); X1_EXPECTED_EMISSION /= np.linalg.norm(X1_EXPECTED_EMISSION)
c = [x for x in cases if x['case_id'] == CID][0]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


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
_engine_cap = cap


def cap():  # identical return value; also logs raw outputs of every capture
    rgb, tm, erp, ok = _engine_cap()
    LOG.append({'phase': PHASE['tag'], 'rgb': rgb, 'tmask': tm, 'erobot': erp, 'seg_ok': ok, 'cam': _cp()})
    return rgb, tm, erp, ok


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
        for an in ('inputs:radius', 'inputs:angle', 'inputs:exposure'):
            at = pr.GetAttribute(an)
            if at and at.Get() is not None:
                e[an] = at.Get()
        if tn == 'DistantLight':
            d = m.TransformDir(Gf.Vec3d(0, 0, -1)); d = np.asarray([d[0], d[1], d[2]], float); e['world_emission_dir'] = (d / np.linalg.norm(d)).tolist()
            q = pr.GetAttribute('xformOp:orient').Get(); e['local_orient_wxyz'] = [float(q.GetReal()), *[float(x) for x in q.GetImaginary()]] if q is not None else None
        e['emitting'] = bool(pr.IsActive() and vis != 'invisible' and (it or 0) > 0)
        inv.append(e)
    return inv


def light_check():
    inv = light_inventory(); by = {e['path']: e for e in inv}; d = by[DLIGHT]
    ang = vec_angle_deg(d['world_emission_dir'], X1_EXPECTED_EMISSION)
    emitting = sorted(e['path'] for e in inv if e['emitting'])
    ok = bool(ang <= 0.01 and abs(d['intensity'] - 5000.0) < 1e-3 and emitting == [DLIGHT])
    return {'label': X1_LIGHTS[0], 'label_passed_to_setlights_unmodified': True, 'expected_world_emission_request': X1_EXPECTED_EMISSION.tolist(),
            'readback_world_emission': d['world_emission_dir'], 'angle_deg': ang, 'intensity_readback': d['intensity'], 'angle_attr_readback': d.get('inputs:angle'),
            'local_orient_wxyz': d.get('local_orient_wxyz'), 'emitting_lights': emitting, 'light_ok': ok, 'inventory': inv}


def settings_rb():
    return {k: s.get(k) for k in ['/rtx/rendermode', '/rtx/rtpt/maxBounces', '/rtx/post/histogram/enabled', '/rtx/rtpt/cached/enabled',
                                  '/rtx/post/aa/op', '/rtx/post/tonemap/op', '/rtx/rtpt/spp', '/physics/updateToUsd']}


def material_state():
    mesh = stage.GetPrimAtPath('/ur5/Cube/_08_pudding_box')
    tg = UsdShade.MaterialBindingAPI(mesh).GetDirectBindingRel().GetTargets()
    sh = stage.GetPrimAtPath('/World/Looks/C5_painted_steel_blue/Shader')
    vals = {n: (list(sh.GetAttribute('inputs:' + n).Get()) if n == 'diffuseColor' else sh.GetAttribute('inputs:' + n).Get()) for n in ('diffuseColor', 'roughness', 'metallic')} if sh and sh.IsValid() else None
    return {'direct_binding_targets': [str(t) for t in tg], 'c5_shader_inputs': vals}


def exposure_state():
    o = {}
    for cp_ in (CAMERA, EXTERNAL):
        pr = stage.GetPrimAtPath(cp_)
        o[cp_] = {n: pr.GetAttribute(n).Get() for n in ('omni:rtx:autoExposure:enabled', 'exposure:time', 'exposure:fStop', 'exposure:responsivity') if pr.GetAttribute(n)}
    return o


def pose_state(q_cmd):
    meas = np.asarray(robot.get_joint_positions(), float).reshape(-1)
    cam = usd_pose(CAMERA); ref = c['camera_pose_world']
    pe = float(np.linalg.norm(np.asarray(cam[:3]) - np.asarray(ref['position_m']))); re_ = rot_err_deg(cam[3:], ref['rotation_xyzw'])
    je = float(np.max(np.abs(meas - q_cmd)))
    return {'dof_order': dof, 'q_commanded_dof_order': [float(x) for x in q_cmd], 'q_measured_dof_order': meas.tolist(), 'max_joint_err_rad': je,
            'camera_world_usd_xyz_xyzw': cam, 'camera_ref_finalval2': ref, 'camera_err_position_m': pe, 'camera_err_rotation_deg': re_,
            'pose_ok': bool(je <= 0.002 and pe <= 0.001 and re_ <= 0.1), 'target_world_xyz_xyzw': usd_pose(TARGET)}


def save_state(path, entries):
    np.savez_compressed(path, rgb=np.stack([e['rgb'] for e in entries]),
                        target_mask=np.stack([e['tmask'] if e['tmask'] is not None else np.zeros((512, 512), bool) for e in entries]),
                        target_mask_present=np.array([e['tmask'] is not None for e in entries]),
                        Y_reps=np.stack([lum(e['rgb']) for e in entries]),
                        ext_robot_px=np.array([-1 if e['erobot'] is None else e['erobot'] for e in entries]))
    return {'file': str(path.relative_to(WD)), 'sha256': sha_file(path),
            'reps': [{'phase': e['phase'], 'seg_ok': e['seg_ok'], 'target_px': None if e['tmask'] is None else int(e['tmask'].sum()),
                      'ext_robot_px': e['erobot'], 'camera_params': e['cam']} for e in entries]}


rec = {'session_id': SESSION_ID, 'started_utc': datetime.now(timezone.utc).isoformat(), 'isaac_version': (Path(_os.environ.get('ISAAC_PATH', '.')) / 'VERSION').read_text().strip(),
       'driver': Path('/proc/driver/nvidia/version').read_text().splitlines()[0],
       'gpu_nvidia_smi': __import__('subprocess').run(['nvidia-smi', '--query-gpu=name,driver_version,uuid,pci.bus_id', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip(),
       'stage': str(STAGE), 'stage_sha256': sha_file(STAGE), 'sublayer_sha256': sha_file(Path(ARCHIVE + '/inspection_exp4_ablation_20261102/scene/0521_1.usda')),
       'engine_sha256_source': sha_file(E4G / 'code/c5_render.py'), 'cases_json_sha256': sha_file(E4G / 'results/finalval2_cases.json'),
       'driver_script_sha256': sha_file(Path(__file__)), 'settings_mismatches_engine': mism, 'settings_readback_start': settings_rb(),
       'material': material_state(), 'exposure': exposure_state(),
       'applied': {'BUDGET': BUDGET, 'chunk': 64, 'steps_per_capture': max(4, BUDGET // 64), 'REPEATS': REPEATS, 'DARKEN_FLOOR': DARKEN_FLOOR,
                   'MIN_OVERLAP_PX': MIN_OVERLAP_PX, 'MIN_ROBOT_PX': MIN_ROBOT_PX, 'resolution_wrist': [512, 512], 'resolution_external': [480, 360]},
       'case_id': CID, 'condition': COND, 'lights': X1_LIGHTS, 'branches': BRANCHES, 'roles': ROLE, 'visible': {}}
print(f'[todo6] session {SESSION_ID} start; settings mismatches {mism}', flush=True)
try:
    PHASE['tag'] = 'warmup_after_move'
    move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg']); settle(8); warm()
    PHASE['tag'] = 'warmup_after_light'
    setlights(X1_LIGHTS); settle(10); warm()
    rec['light_check'] = light_check(); rec['settings_readback'] = settings_rb()
    print(f'[todo6] light readback {np.round(rec["light_check"]["readback_world_emission"], 10).tolist()} angle {rec["light_check"]["angle_deg"]:.2e} deg '
          f'emitting {rec["light_check"]["emitting_lights"]} light_ok {rec["light_check"]["light_ok"]}', flush=True)
    vis = {}
    for b in BRANCHES:
        PHASE['tag'] = f'render_visible_br{b}'; n0 = len(LOG)
        q = np.asarray(c['branches'][b]['q_rad'], np.float32)[reorder]
        vis[b] = render_vis(q)
        caps_ = LOG[n0:]; meas, pre = caps_[-REPEATS:], caps_[:-REPEATS]
        same = bool(np.array_equal(np.stack([lum(e['rgb']) for e in meas]), vis[b][2]))
        ps = pose_state(q); st = save_state(GD / f'visible_br{b}.npz', meas)
        from PIL import Image as _I
        _I.fromarray(meas[0]['rgb']).save(GD / f'visible_br{b}_rep0.png')
        rec['visible'][f'br{b}'] = {'role': ROLE[b], 'pose': ps, 'n_discard_or_warmup': len(pre), 'n_measurement_repeats': len(meas), 'logged_equals_engine_average_input': same, 'data': st}
        print(f'[todo6] br{b} ({ROLE[b]}): m1={None if vis[b][0] is None else int(vis[b][0].sum())} jerr={ps["max_joint_err_rad"]:.1e} '
              f'cam={ps["camera_err_position_m"]*1e3:.3f}mm/{ps["camera_err_rotation_deg"]:.4f}deg pose_ok={ps["pose_ok"]}', flush=True)
    PHASE['tag'] = 'render_hidden'; n0 = len(LOG)
    hid = render_hid()
    caps_ = LOG[n0:]; meas, pre = caps_[-REPEATS:], caps_[:-REPEATS]
    same = bool(np.array_equal(np.stack([lum(e['rgb']) for e in meas]), hid[2]))
    rec['hidden'] = {'n_discard_or_warmup': len(pre), 'n_measurement_repeats': len(meas), 'logged_equals_engine_average_input': same,
                     'camera_world_usd_xyz_xyzw': usd_pose(CAMERA), 'robot_branch_pose_during_hidden': BRANCHES[-1], 'data': save_state(GD / 'hidden.npz', meas)}
    from PIL import Image as _I
    _I.fromarray(meas[0]['rgb']).save(GD / 'hidden_rep0.png')
    rec['combine'] = {}
    for b in BRANCHES:
        r = combine(*hid, *vis[b]); r['m0_px'] = int(hid[0].sum()) if hid[0] is not None else None
        ps = rec['visible'][f'br{b}']['pose']
        if not ps['pose_ok']:
            final = 'TECH_FAILURE'; cause = 'pose not reproduced'
        elif not rec['light_check']['light_ok']:
            final = 'TECH_FAILURE'; cause = 'light not reproduced'
        elif r['status'] == 'ok':
            final = 'NEW_MEASURED'; cause = None
        elif r['status'] == 'insufficient_overlap':
            final = 'NEW_D_NOT_MEASURABLE'; cause = 'insufficient_overlap (original rule: D=null, V kept)'
        else:
            final = 'TECH_FAILURE'; cause = f'original validity status {r["status"]}'
        r.update({'final': final, 'cause': cause, 'role': ROLE[b]}); rec['combine'][f'br{b}'] = r
        print(f'[todo6] h004/X1/br{b} ({ROLE[b]}): {final} status={r["status"]} V={r["V"]} D={r["darkening"]} tau={r["tau"]} overlap={r["overlap_px"]}', flush=True)
    rec['light_check_end'] = light_check(); rec['settings_readback_end'] = settings_rb()
    rec['status'] = 'done'; rec['finished_utc'] = datetime.now(timezone.utc).isoformat()
except Exception:
    rec['status'] = 'TECH_FAILURE'; rec['traceback'] = traceback.format_exc(); print('[todo6] FATAL', rec['traceback'], flush=True)
finally:
    (GD / 'group.json').write_text(json.dumps(rec, indent=1, default=str) + '\n')
    print(f'[todo6] wrote {GD / "group.json"} status={rec.get("status")}', flush=True)
    try:
        kit.close()
    except Exception:
        pass
