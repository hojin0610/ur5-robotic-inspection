# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `c5_exp3_run.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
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

# --- repository bootstrap (added for the public package) ---
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
# --- end bootstrap ---
E3 = P.workdir('exp3')  # write target (results, checkpoints)
STAGE = P.SCENE_USD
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

data = json.loads(P.data('exp3', 'exp3_cases.json').read_text())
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


import traceback
ATTF = E3 / 'results/c5_exp3_attempt.txt'; SKIPF = E3 / 'results/c5_exp3_skip.json'
_prev = json.loads(OUT.read_text()) if OUT.exists() else {}
results = _prev.get('results', []) if isinstance(_prev, dict) else []
common_region = _prev.get('common_region', []) if isinstance(_prev, dict) else []
_done = {r['case_id'] for r in results}
_skip = set(json.loads(SKIPF.read_text())) if SKIPF.exists() else set()
if ATTF.exists() and ATTF.read_text().strip() and ATTF.read_text().strip() not in _done:
    _skip.add(ATTF.read_text().strip()); SKIPF.write_text(json.dumps(sorted(_skip)) + '\n')
    print('[c5] native-crash -> skip case', ATTF.read_text().strip(), flush=True)
print(f'[c5] resume: {len(_done)} cases done, {len(_skip)} skipped, {len(results)} measurements', flush=True)
try:
    for ci, c in enumerate(cases):
        if c['case_id'] in _done or c['case_id'] in _skip:
            continue
        ATTF.write_text(c['case_id'])
        tx, ty = c['target_xy']
        move_target(tx, ty, c['target_z'], c['target_yaw_deg']); settle(8)
        warmup_target()  # flush semantic lag so the shared-hidden M0 mask is live (not empty)
        sel = {m: int(c['method_selection'][m]) for m in METHODS}
        for cond in CONDS:
            cc = c['conditions'].get(cond)
            if not cc or cc.get('lights') is None:
                continue
            set_lights(cc['lights']); settle(10)
            warmup_target()  # per-condition: warm the pipeline (visible)
            # VISIBLE renders FIRST (this also propagates the target move into the render — capturing
            # the shared hidden M0 first gave a stale-position M0 disjoint from M1); HIDDEN last.
            vis_cap = {}
            for bi in sorted(set(sel.values())):
                q = np.asarray(c['branches'][bi]['q_rad'], np.float32)[reorder]
                vis_cap[bi] = render_visible(q)
            # shared no-robot reference (robot pose irrelevant when hidden), target now propagated
            m0, y0, y0s, ext_hid, hseg = render_hidden()
            per_branch = {}
            for bi, (m1, y1, y1s, ext_vis, vseg) in vis_cap.items():
                per_branch[bi] = combine(m0, y0, y0s, ext_hid, hseg, m1, y1, y1s, ext_vis, vseg)
            # COMMON co-visible-region sensitivity (point 2): compare darkening on R_c = M0 ∩ M1_po ∩
            # M1_aware (identical pixel set for both methods), fixed τ=δ=0.05. ΔD_c = D_po − D_aware.
            po_bi = sel['pose_only']
            for aw in METHODS[1:]:
                aw_bi = sel[aw]
                if per_branch[po_bi]['measurable'] and per_branch[aw_bi]['measurable']:
                    m1_po = vis_cap[po_bi][0]; m1_aw = vis_cap[aw_bi][0]
                    Rc = m0 & m1_po & m1_aw
                    rc = int(Rc.sum())
                    if rc >= MIN_OVERLAP_PX:
                        dpo = float((Rc & ((y0 - vis_cap[po_bi][1]) > 0.05)).sum() / rc)
                        daw = float((Rc & ((y0 - vis_cap[aw_bi][1]) > 0.05)).sum() / rc)
                        common_region.append({'case_id': c['case_id'], 'condition': cond, 'group': cc['group'],
                                              'aware': aw, 'Rc_px': rc, 'D_po_common': dpo, 'D_aware_common': daw,
                                              'delta_D_common': dpo - daw, 'tau': 0.05})
            for method in METHODS:
                bi = sel[method]
                m = dict(per_branch[bi])
                m.update({'case_id': c['case_id'], 'category': c.get('category'), 'condition': cond,
                          'group': cc['group'], 'method': method, 'branch_index': bi,
                          'occ_proxy': float(c['branches'][bi]['occ_proxy']), 'coll_proxy': float(c['branches'][bi]['coll_proxy'])})
                results.append(m)
            print(f'[e3] {c["case_id"]} {cond}({cc["group"]}): '
                  + ' '.join(f'{mm[:7]}={per_branch[sel[mm]]["darkening"]}' for mm in METHODS), flush=True)
        ATTF.write_text('')  # case finished without native crash
        if (ci + 1) % 2 == 0:  # frequent checkpoint (resume-safe)
            OUT.write_text(json.dumps({'meta': {'checkpoint_after_case_index': CASE_START + ci, 'conditions': CONDS, 'tag': TAG}, 'results': results, 'common_region': common_region}, indent=2, default=str) + '\n')
            print(f'[e3] checkpoint: {len(results)} measurements through case idx {CASE_START + ci}', flush=True)
    out = {'meta': {'experiment': 'Exp3 robot-shadow benchmark render', 'conditions': CONDS,
                    'case_range': [CASE_START, CASE_END], 'tag': TAG, 'budget': BUDGET, 'repeats': REPEATS,
                    'validity': 'proxy-independent: external robot vis>%d & hid==0 (global_change recorded as diagnostic only)' % MIN_ROBOT_PX,
                    'darken_floor': DARKEN_FLOOR, 'min_overlap_px': MIN_OVERLAP_PX},
           'results': results, 'common_region': common_region}
    OUT.write_text(json.dumps(out, indent=2, default=str) + '\n')
    print(f'[e3] wrote {OUT} ({len(results)} measurements)', flush=True)
except Exception:
    print('[e3] FATAL', traceback.format_exc(), flush=True)
    OUT.write_text(json.dumps({'error': traceback.format_exc(), 'partial': results}, indent=2, default=str) + '\n')
finally:
    try:
        kit.close()
    except Exception:
        pass
