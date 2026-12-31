# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t20_geom_pose.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T20/T21 correction (review §4): measure the GEOMETRY pipeline's OWN pose-application cost
(set_branch with 20 kit.update, exactly as geom_timing_all.py / finalval2_fkgeom_mesh.py), NOT the
render pipeline's 42-update 229 ms. Reconstruct A_optical/A_total with verified render time and FROZEN
geometry eval time, no double-counting. No RGB render. Measured while the author GUI is running (noted).
Run EXCLUSIVELY (not concurrent with any render/timing).
Run: $ISAAC_SIM/python.sh t20_geom_pose.py
"""
import json, sys, time, statistics
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c5common as C
HERE = Path(__file__).resolve().parent
STAGE = str(C.EXP4 / 'scene' / 'c5_target_override.usda')
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
TARGET = '/ur5/Cube'
cases = json.loads((C.E4_CASES).read_text())['cases']
from isaacsim import SimulationApp
kit = SimulationApp({'headless': True})
import carb.settings, omni.timeline, omni.usd
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.types import ArticulationAction
from pxr import Gf, UsdGeom, Usd
s = carb.settings.get_settings(); s.set_bool('/physics/updateToUsd', True)
open_stage(STAGE)
while is_stage_loading(): kit.update()
for _ in range(30): kit.update()
stage = omni.usd.get_context().get_stage()
_tr = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(stage.GetPrimAtPath(TARGET)))
OR_, OS_ = _tr.GetRotation(), _tr.GetScale()
omni.timeline.get_timeline_interface().play()
for _ in range(40): kit.update()
robot = SingleArticulation(prim_path='/ur5', name='gp'); robot.initialize(); dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()
ns = lambda t0: (time.perf_counter_ns() - t0) / 1e6

def move(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())

def set_branch_geom_timed(qJ):
    """EXACT geometry pipeline set_branch (geom_timing_all.py): set+apply+kin+16kit+kin+4kit = 20 kit.update."""
    q = np.asarray(qJ, np.float32)[reorder]
    t0 = time.perf_counter_ns()
    robot.set_joint_positions(q); robot.apply_action(ArticulationAction(joint_positions=q)); sim.update_articulations_kinematic()
    for _ in range(16): kit.update()
    sim.update_articulations_kinematic()
    for _ in range(4): kit.update()
    t_total = ns(t0)
    t0 = time.perf_counter_ns(); meas = np.asarray(robot.get_joint_positions()).reshape(-1); _ = float(np.max(np.abs(meas))); t_read = ns(t0)
    return t_total, t_read

# warm
for b in cases[0]['branches'][:3]:
    set_branch_geom_timed(b['q_rad'])
rows_total = []; rows_read = []
for c in cases:
    move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg'])
    for _ in range(6): kit.update()
    for b in c['branches']:
        tt, tr = set_branch_geom_timed(b['q_rad']); rows_total.append(tt); rows_read.append(tr)
    print(f'[t20g] {c["case_id"]} ({len(rows_total)})', flush=True)

def summ(v):
    return {'mean_ms': round(statistics.mean(v), 4), 'median_ms': round(statistics.median(v), 4), 'sd_ms': round(statistics.pstdev(v), 4), 'min_ms': round(min(v), 4), 'max_ms': round(max(v), 4), 'n': len(v)}
sb_geom = summ(rows_total); readback = summ(rows_read)
sb = sb_geom['mean_ms'] / 1000.0   # s, geometry pose-application (20 kit.update)

# ---- reconstruct render time (verified) from stored timing JSONs for consistency ----
NB = 8
PERF = Path(ARCHIVE + '/remaining_experiments_20261203/T20_T21_PERF_MATCHED')
pilot = json.loads((PERF / 'pilot_timing_h000.json').read_text())
extra = json.loads((PERF / 'render_timing_extra.json').read_text())
vis = []; hid = []; img = []
for cond in pilot['conds']:
    R = pilot['timings']['render'][cond]
    hid.append(R['t_render_hid_shared']['mean'])
    for bi in range(pilot['n_branches']):
        vis.append(R['t_render_vis_per_branch'][str(bi)]['mean']); img.append(R['t_image_per_branch'][str(bi)]['mean'])
for cc in extra['results']:
    for cond, cd in cc['conds'].items():
        hid.append(cd['t_render_hid_shared'])
        for bi, tv in cd['t_render_vis_per_branch'].items():
            vis.append(tv); img.append(cd['t_image_per_branch'][str(bi)])
t_render_vis = statistics.mean(vis); t_hid = statistics.mean(hid); t_image = statistics.mean(img)
t_render_per_branch = t_render_vis + t_hid / NB          # render pose-app (42 upd) already inside render_vis

# FROZEN geometry EVAL costs (from geom_timing_all.py), EXCLUDING pose-application:
geo_eval = {'frozen': 3.329, 'opt': 1.095, 'raytest': 0.493}   # capsuleO + usd_read + (py|np) xform + mesh_S
t_IK_per_branch = (1.625 + 0.0286) / NB                   # IK+cluster amortized per branch
t_filter_per_branch = 0.000922                            # PhysX collision eligibility

def recon(tier):
    tgeo = geo_eval[tier] + sb                            # geometry EVAL + geometry pose-application (20 upd)
    A_opt = (t_render_per_branch + t_image) / tgeo
    A_tot = (t_IK_per_branch + t_filter_per_branch + t_render_per_branch + t_image) / (t_IK_per_branch + t_filter_per_branch + tgeo)
    return {'t_geometry_incl_geom_pose_s': round(tgeo, 4), 'A_optical': round(A_opt, 2), 'A_total': round(A_tot, 2)}

out = {'scope': 'T20/T21 geometry-side pose-application cost + reconstructed A (no double-count); GUI running concurrently (CPU articulation ops)',
       'host': C.host_info(), 'n_configs': len(rows_total), 'gui_concurrent': True,
       'geometry_pose_application_set_branch_20update': sb_geom, 'joint_readback': readback,
       'note_229ms': 'the earlier 229 ms was the RENDER pipeline set_q (42 kit.update), already inside render_vis; it is NOT added to the geometry side. This script measures the GEOMETRY pipeline set_branch (20 kit.update).',
       'render_per_branch_s': round(t_render_per_branch, 4), 'render_components_s': {'render_vis': round(t_render_vis, 4), 'render_hid_shared': round(t_hid, 4), 'render_hid_per_branch_div8': round(t_hid / NB, 4), 'image': round(t_image, 6)},
       'geometry_eval_frozen_s': geo_eval, 't_IK_per_branch_s': round(t_IK_per_branch, 4), 't_filter_per_branch_s': t_filter_per_branch,
       'reconstructed_A': {tier: recon(tier) for tier in geo_eval}}
d = C.OUT_ROOT / 't20_suppl'; d.mkdir(parents=True, exist_ok=True)
C.write_json(d / 't20_geom_pose.json', out)
print(f'[t20g] geometry set_branch(20upd) mean={sb_geom["mean_ms"]:.1f}ms  readback={readback["mean_ms"]:.3f}ms', flush=True)
print(f'[t20g] render_per_branch={t_render_per_branch:.3f}s (vis {t_render_vis:.3f} + hid/8 {t_hid/NB:.3f})', flush=True)
for tier in geo_eval:
    r = recon(tier); print(f'[t20g] {tier}: t_geo(+pose)={r["t_geometry_incl_geom_pose_s"]}s  A_opt={r["A_optical"]}  A_tot={r["A_total"]}', flush=True)
kit.close(); print('[t20g] DONE', flush=True)
