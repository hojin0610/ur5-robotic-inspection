# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `fig8_render_e4h023b4.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
#   * figure capture: separate capture of h023/S1 br2 (Full) and br4 (Oracle); used for Fig. 7(b)
# --------------------------------------------------------------------------------------------------
"""All-branch render (V + robot-induced darkening) for the 20+ new cases, G1/S1. Proven pipeline:
visible-first, shared no-robot M0, external-cam robot-semantic validity, 256 subframes (4x64), REPEATS=2,
adaptive tau. Writes results/finalval2_render.json. (Render used for EVAL only; selection is geometric.)
Run: $ISAAC_SIM/python.sh render_newcases.py [start] [end]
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
E4G = P.workdir('exp4')  # write target
STAGE = P.C5_SCENE_USD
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
cases = json.loads(P.data('exp4', 'finalval2_cases.json').read_text())['cases'][START:END]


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
    return caps[0][1], np.stack([lum(c[0]) for c in caps]).mean(0), np.stack([lum(c[0]) for c in caps]), caps[0][2], all(c[3] for c in caps), [c[0] for c in caps]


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
    return caps[0][1], np.stack([lum(c[0]) for c in caps]).mean(0), np.stack([lum(c[0]) for c in caps]), caps[0][2], all(c[3] for c in caps), [c[0] for c in caps]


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

# ================== Fig 8 (E4-H023-S1-B4) figure-asset render ==================
# h023 / S1: render the ORACLE pick b4 robot-visible wrist RGB + M0/M1 + no-robot reference.
# Full pick b2 is REUSED from existing c5_images (not re-rendered). C5 via override scene (header STAGE).
import json as _json
from PIL import Image as _Image
RUN_ID='fig8_e4h023s1b4_c5_20261202'
OUTDIR=P.workdir('exp4') / 'fig7_h023_s1_capture'; OUTDIR.mkdir(parents=True, exist_ok=True)
cases=json.loads(P.data('exp4', 'finalval2_cases.json').read_text())['cases']
c=[x for x in cases if x['case_id']=='h023'][0]
cond='S1'; cc=c['conditions'][cond]
rend=json.loads(P.data('exp4', 'c5_finalval2_render.json').read_text()).get('results',[])
stored={(x['case_id'],x['condition'],x['branch_index']):x for x in rend}
move(*c['target_xy'], c['target_z'], c['target_yaw_deg']); settle(8); warm()
setlights(cc['lights']); settle(10); warm()
out={'run_id':RUN_ID,'case_id':'h023','condition':cond,'material':'C5_painted_steel_blue(override usda)',
     'mesh':'/ur5/Cube/_08_pudding_box','resolution':[512,512],'repeats':REPEATS,'display_repeat':0,
     'light':cc['lights'],'branches':{}}
def sp(a,p): _Image.fromarray(np.asarray(a).astype(np.uint8)).save(p)
# render b4 (oracle) and also b2 (full) for provenance cross-check of V/D (b2 wrist reused from c5_images for the figure)
vis={}
for bi in (4,2):
    q=np.asarray(c['branches'][bi]['q_rad'],np.float32)[reorder]
    vis[bi]=render_vis(q)
m0,y0,y0s,eh,hs,rgb_off=render_hid()
sp((m0.astype(np.uint8))*255, OUTDIR/'h023_S1_M0_mask.png')
for r in range(len(rgb_off)): sp(rgb_off[r], OUTDIR/f'h023_S1_norobot_rep{r}.png')
for bi in (4,2):
    m1,y1,y1s,ev,vs,rgb_on=vis[bi]
    res=combine(m0,y0,y0s,eh,hs,m1,y1,y1s,ev,vs)
    tag='oracle_b4' if bi==4 else 'full_b2'
    for r in range(len(rgb_on)): sp(rgb_on[r], OUTDIR/f'h023_S1_b{bi}_{tag}_wrist_rep{r}.png')
    sp((m1.astype(np.uint8))*255, OUTDIR/f'h023_S1_b{bi}_M1_mask.png')
    np.save(OUTDIR/f'h023_S1_b{bi}_mean_Y0_minus_Y1.npy', (y0-y1).astype(np.float32))
    st=stored.get(('h023',cond,bi),{})
    out['branches'][f'b{bi}']={'role':tag,'V_remeasure':res['V'],'D_remeasure':res['darkening'],'overlap_px':res['overlap_px'],
        'm1_px':res['m1_px'],'tau':res.get('tau'),'status':res['status'],
        'V_stored':st.get('V'),'D_stored':st.get('darkening'),
        'V_diff':round(res['V']-st.get('V'),6) if (res['V'] is not None and st.get('V') is not None) else None,
        'D_diff':round(res['darkening']-st.get('darkening'),6) if (res['darkening'] is not None and st.get('darkening') is not None) else None}
    print(f"[fig8] b{bi}({tag}): V={res['V']} (stored {st.get('V')}) D={res['darkening']} (stored {st.get('darkening')})", flush=True)
(OUTDIR/'fig8_metrics.json').write_text(_json.dumps(out,indent=2)+'\n')
print('[fig8] DONE ->', OUTDIR, flush=True)
kit.close()
