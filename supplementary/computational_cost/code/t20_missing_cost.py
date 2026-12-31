# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t20_missing_cost.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T20/T21 supplementary: measure the per-branch pose-application costs that the earlier
PERF-MATCHED run folded inside render_vis (set_branch) and excluded from t_geometry:
  t_set_joints     : robot.set_joint_positions + apply_action
  t_sim_update     : sim.update_articulations_kinematic  (one call)
  t_kit_update     : one kit.update()
  t_joint_readback : robot.get_joint_positions + max-abs joint error
  t_set_branch_full: the frozen set_q = set+apply+update+settle30+update+settle6 (as in c5_render / finalval2_fkgeom)
No render. Over the frozen finalval2 200 configs. Reports FROZEN A unchanged + this decomposition and
where set_branch sits (COMMON to render AND geometry pipelines -> does not inflate speedup).
Run: $ISAAC_SIM/python.sh t20_missing_cost.py
"""
import json, sys, time, statistics
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c5common as C
from isaacsim import SimulationApp
kit = SimulationApp({'headless': True})
import isaac_c5_session as S
from isaacsim.core.utils.types import ArticulationAction

cases = json.loads((C.E4_CASES).read_text())['cases']
STAGE = str(C.EXP4 / 'scene' / 'c5_target_override.usda')
sess = S.Session(kit, STAGE, render=False)
ns = lambda t0: (time.perf_counter_ns() - t0) / 1e6  # ms

def time_atomic(qJ):
    q = np.asarray(qJ, np.float32)[sess.reorder]
    t0 = time.perf_counter_ns(); sess.robot.set_joint_positions(q); sess.robot.apply_action(ArticulationAction(joint_positions=q)); t_set = ns(t0)
    t0 = time.perf_counter_ns(); sess.sim.update_articulations_kinematic(); t_simupd = ns(t0)
    t0 = time.perf_counter_ns(); kit.update(); t_kit = ns(t0)
    t0 = time.perf_counter_ns(); meas = np.asarray(sess.robot.get_joint_positions()).reshape(-1); _ = float(np.max(np.abs(meas))); t_read = ns(t0)
    return t_set, t_simupd, t_kit, t_read

def time_set_branch_full(qJ):
    t0 = time.perf_counter_ns(); sess.set_q(np.asarray(qJ, float)); sess.settle(6); return ns(t0)  # == render_vis pose stage

rows = {'t_set_joints': [], 't_sim_update': [], 't_kit_update': [], 't_joint_readback': [], 't_set_branch_full': []}
# warm up
for c in cases[:1]:
    sess.move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg']); sess.settle(8)
    for b in c['branches'][:2]:
        time_atomic(b['q_rad']); time_set_branch_full(b['q_rad'])
# measure over all 200
n_cfg = 0
for c in cases:
    sess.move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg']); sess.settle(6)
    for b in c['branches']:
        ts, tu, tk, tr = time_atomic(b['q_rad'])
        rows['t_set_joints'].append(ts); rows['t_sim_update'].append(tu); rows['t_kit_update'].append(tk); rows['t_joint_readback'].append(tr)
        rows['t_set_branch_full'].append(time_set_branch_full(b['q_rad']))
        n_cfg += 1
    print(f'[t20d] {c["case_id"]} done ({n_cfg})', flush=True)

def summ(v):
    return {'mean_ms': round(statistics.mean(v), 4), 'median_ms': round(statistics.median(v), 4), 'sd_ms': round(statistics.pstdev(v), 4),
            'min_ms': round(min(v), 4), 'max_ms': round(max(v), 4), 'n': len(v)}
agg = {k: summ(v) for k, v in rows.items()}

# FROZEN A (from prior PERF-MATCHED report) for reconciliation
FROZEN = {'t_render_per_branch_s': 15.76, 't_image_per_branch_s': 0.00114,
          't_geometry_frozen_s': 3.329, 't_geometry_opt_s': 1.095, 't_geometry_raytest_s': 0.493,
          't_IK_per_branch_s': 0.207, 't_filter_per_branch_s': 0.00092}
sb = agg['t_set_branch_full']['mean_ms'] / 1000.0   # s, the common pose-application cost
# set_branch is INSIDE t_render_per_branch (render_vis) and ALSO paid by the geometry pass (finalval2_fkgeom
# set_branch per branch). The earlier t_geometry EXCLUDED it. Common-cost-inclusive view: add sb to geometry side.
def A_opt(geo): return (FROZEN['t_render_per_branch_s'] + FROZEN['t_image_per_branch_s']) / geo
def A_opt_common(geo): return (FROZEN['t_render_per_branch_s'] + FROZEN['t_image_per_branch_s']) / (geo + sb)
recon = {
    'set_branch_full_s': round(sb, 4),
    'note': 'set_branch (set joints + kinematic update + settle42) is COMMON: already inside t_render_vis, and the geometry pass (finalval2_fkgeom) pays it per branch too. The earlier t_geometry EXCLUDED it; adding it to the geometry side (common-inclusive) lowers A_optical slightly. It does NOT increase speedup.',
    'A_optical_frozen_as_before': {k: round(A_opt(FROZEN[f't_geometry_{k}_s']), 2) for k in ('frozen', 'opt', 'raytest')},
    'A_optical_common_inclusive_geometry+set_branch': {k: round(A_opt_common(FROZEN[f't_geometry_{k}_s']), 2) for k in ('frozen', 'opt', 'raytest')},
}
host = C.host_info()
out = {'scope': 'T20/T21 supplementary pose-application cost decomposition over frozen 200 configs; no render',
       'host': host, 'gpu_note': 'a separate isaacsim.exp.full.kit process held ~3.6GB VRAM during this run (not spawned by this script); these are CPU articulation ops, GPU-util low',
       'n_configs': n_cfg, 'per_branch_costs_ms': agg, 'reconciliation_with_frozen_A': recon,
       'kit_running_during_timing': True}
d = C.OUT_ROOT / 't20_suppl'; d.mkdir(parents=True, exist_ok=True)
C.write_json(d / 't20_missing_cost.json', out)
print('\n[t20d] per-branch pose-application costs (ms):')
for k, v in agg.items():
    print(f'  {k:18s} mean={v["mean_ms"]:.4f} median={v["median_ms"]:.4f} sd={v["sd_ms"]:.4f} (n={v["n"]})')
print('[t20d] set_branch_full =', round(sb, 4), 's (common; inside render_vis AND geometry pass)')
print('[t20d] A_optical frozen-as-before:', recon['A_optical_frozen_as_before'])
print('[t20d] A_optical common-inclusive (geometry+set_branch):', recon['A_optical_common_inclusive_geometry+set_branch'])
kit.close()
print('[t20d] DONE', flush=True)
