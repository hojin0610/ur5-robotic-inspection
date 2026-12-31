# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: render_timing.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T20/T21 render-stage timing on additional placements (render ONLY; geometry measured
separately in geom_timing_all.py to avoid contamination). Gives placement-level variance of
render_vis / render_hid / image. Validates V reproduction. Functions verbatim from c5_render.py.
Run: $ISAAC_SIM/python.sh render_timing.py h008,h016,h024 [out.json]
"""
import json, sys, time, statistics
from pathlib import Path
CASELIST = (sys.argv[1] if len(sys.argv) > 1 else 'h008,h016,h024').split(',')
OUTJSON = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / 'render_timing_extra.json'
E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
STAGE = Path(ARCHIVE + '/inspection_exp4geom_20261105/scene/c5_target_override.usda')
CAMERA = '/ur5/wrist_3_link/Camera'; EXTERNAL = '/Replicator/Camera_Xform/Camera'; TARGET = '/ur5/Cube'; DLIGHT = '/ur5/DistantLight'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
CONDS = ['G1', 'S1']; BUDGET = 256; REPEATS = 2; DARKEN_FLOOR = 0.03; MIN_OVERLAP_PX = 500; MIN_ROBOT_PX = 200
from isaacsim import SimulationApp
kit = SimulationApp({'headless': True})
import numpy as np
import carb.settings, omni.timeline, omni.usd
import omni.replicator.core as rep
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.types import ArticulationAction
from pxr import Gf, Sdf, Semantics, Usd, UsdGeom
allcases = {c['case_id']: c for c in json.loads((E4G / 'results/finalval2_cases.json').read_text())['cases']}
rendj = {(r['case_id'], r['condition'], r['branch_index']): r for r in json.loads((E4G / 'results/c5_finalval2_render.json').read_text())['results']}
cases = [allcases[cid] for cid in CASELIST]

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
open_stage(str(STAGE))
while is_stage_loading(): kit.update()
for _ in range(30): kit.update()
stage = omni.usd.get_context().get_stage()
for p in ['/ur5/wrist_3_link/InspectionLight', '/World/case1_light']:
    pr = stage.GetPrimAtPath(p)
    if pr and pr.GetAttribute('inputs:intensity'): pr.GetAttribute('inputs:intensity').Set(0.0)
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
for _ in range(40): kit.update()
for _ in range(4):
    s.set_bool('/rtx/rtpt/cached/enabled', False)
    for _ in range(5): kit.update()
mism = [k for k in INT if s.get(k) != INT[k]]
robot = SingleArticulation(prim_path='/ur5', name='rt'); robot.initialize(); dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()
wr = rep.create.render_product(CAMERA, (512, 512), force_new=True, name='C5W'); ex = rep.create.render_product(EXTERNAL, (480, 360), force_new=True, name='C5E')
wr_rgb = rep.AnnotatorRegistry.get_annotator('rgb'); wr_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False}); ex_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
wr_rgb.attach(wr); wr_seg.attach(wr); ex_seg.attach(ex)

def settle(n):
    for _ in range(n): kit.update()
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
        if r[3] and r[1] is not None and int(r[1].sum()) > 1000: return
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
        if rr[3] and rr[1] is not None and int(rr[1].sum()) > 1000: break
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

out_cases = []; V_bad = 0; V_n = 0
import traceback
try:
    for c in cases:
        cid = c['case_id']; nb = len(c['branches'])
        move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg']); settle(8); warm()
        cres = {'case': cid, 'n_branches': nb, 'conds': {}}
        for cond in CONDS:
            setlights(c['conditions'][cond]['lights']); settle(10); warm()
            vis_t = {}; vis_data = {}
            for bi in range(nb):
                q = np.asarray(c['branches'][bi]['q_rad'], np.float32)[reorder]
                t = time.perf_counter(); r = render_vis(q); dt = time.perf_counter() - t
                vis_t[bi] = dt; vis_data[bi] = r
            t = time.perf_counter(); hidr = render_hid(); t_hid = time.perf_counter() - t
            m0, y0, y0s, eh, hs = hidr
            img_t = {}; vrep = []
            for bi in range(nb):
                m1, y1, y1s, ev, vs = vis_data[bi]
                t = time.perf_counter(); rr = combine(m0, y0, y0s, eh, hs, m1, y1, y1s, ev, vs); img_t[bi] = time.perf_counter() - t
                st = rendj.get((cid, cond, bi)); V_n += 1
                vr = rr['V']; vsd = st['V'] if st else None
                if vr is not None and vsd is not None and abs(vr - vsd) > 0.01: V_bad += 1
                vrep.append({'branch': bi, 'V_recomp': (round(vr, 4) if vr is not None else None), 'V_stored': (round(vsd, 4) if vsd is not None else None),
                             'D_recomp': (round(rr['darkening'], 4) if rr['darkening'] is not None else None), 'D_stored': (round(st['darkening'], 4) if st and st.get('darkening') is not None else None)})
            cres['conds'][cond] = {'t_render_vis_per_branch': vis_t, 't_render_hid_shared': t_hid, 't_image_per_branch': img_t, 'V_reproduction': vrep}
            print(f'[rt] {cid} {cond}: vis_mean={statistics.mean(list(vis_t.values())):.2f}s hid={t_hid:.2f}s', flush=True)
        out_cases.append(cres)
except Exception:
    print('[rt] FATAL', traceback.format_exc(), flush=True)

out = {'scope': 'render-stage timing on extra placements (render only)', 'cases': CASELIST, 'budget': BUDGET, 'repeats': REPEATS,
       'settings_mismatches': mism, 'V_reproduction_summary': {'n': V_n, 'mismatch_gt_0.01': V_bad},
       'env': {'cpu': 'i9-14900KF', 'gpu': 'RTX 4070 Ti', 'os': 'Ubuntu 24.04.4', 'rendermode': 'RealTimePathTracing', 'wrist_res': [512, 512], 'external_res': [480, 360]},
       'results': out_cases}
OUTJSON.write_text(json.dumps(out, indent=2, default=str) + '\n')
print(f'[rt] wrote {OUTJSON}; V reproduced {V_n-V_bad}/{V_n}', flush=True)
kit.close()
print('[rt] DONE', flush=True)
