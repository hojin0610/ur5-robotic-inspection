# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: todo29_e2e_ik_physx.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""End-to-end timing of the geometric selection INCLUDING IK and the PhysX eligibility checks.
Reproduces gen_finalval2.py (seed 5050, same draw order, same duplicate set, same hard filter) with
generate_exp2_cases.enumerate_case (181-start least_squares IK + geometry clustering + refinement), and, for every kept
placement, immediately runs in the same process:
  target placement in Isaac -> oriented top corners (BBoxCache, as finalval2_fkgeom_mesh.py)
  -> per branch: real joint application in PhysX (set_joint_positions + apply_action + update_articulations_kinematic,
     16 + 4 kit updates = the original finalval2_fkgeom_mesh.py sequence), joint read-back, pose check, PhysX overlap
     collision/target-contact check (collision_detail copied verbatim)
  -> cached-mesh optical evaluation (ur5_cached_geom: FK, cached transform + AABB, O 4 rays, S 81 rays) for G1 and S1
  -> eligibility filter + index tie-break + Full / Shadow / Occ selection.
One contiguous perf_counter_ns interval per kept placement (from the start of its draw to the end of both selections);
stage intervals inside it. Rejected draws (duplicate / <2 branches / not hard) are timed and reported separately
(sampling-design overhead, not method cost). The capsule proxies of the hard filter are timed separately as well.
No rendering, no render products. Outputs only to UR5_TODO_<run>/results/timing_e2e.
Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python.sh todo29_e2e_ik_physx.py <n_timed_passes>
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json, sys, time, statistics, hashlib, traceback
from pathlib import Path
sys.dont_write_bytecode = True
WD = Path(ARCHIVE + '/UR5_TODO_20261212T231022'); OUT = WD / 'results/timing_e2e'; OUT.mkdir(parents=True, exist_ok=True)
NPASS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
E2 = Path(ARCHIVE + '/inspection_exp2_selfocclusion_20261031'); E3 = Path(ARCHIVE + '/inspection_exp3_shadow_20261031')
E4 = Path(ARCHIVE + '/inspection_exp4_ablation_20261102'); E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
STAGE = Path(ARCHIVE + '/inspection_exp4_ablation_20261102/scene/0521_1.usda')   # = finalval2_fkgeom_mesh.py STAGE
TARGET = '/ur5/Cube'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
ADJ = {('base_link', 'shoulder_link'), ('shoulder_link', 'upper_arm_link'), ('upper_arm_link', 'forearm_link'), ('forearm_link', 'wrist_1_link'), ('wrist_1_link', 'wrist_2_link'), ('wrist_2_link', 'wrist_3_link')}
POS_TOL = 0.001; ROT_TOL = 0.1; JOINT_TOL = 0.002
SEED = 5050; HARD_TARGET = 25; FEASIBLE_CAP = 40; CAND_CAP = 600; S1_SEED_BASE = 505000   # gen_finalval2.py constants
sys.path.insert(0, str(E2 / 'code')); sys.path.insert(0, str(WD / 'code'))
import numpy as np
import generate_exp2_cases as G
import ur5_cached_geom as UG
pc = time.perf_counter_ns
stored = json.loads((E4G / 'results/finalval2_cases.json').read_text())['cases']
sgeo = json.loads((E4G / 'results/finalval2_geom.json').read_text())


def plc(c):
    return (round(c['target_xy'][0], 6), round(c['target_xy'][1], 6), round(c['working_distance_m'], 6), round(c['target_yaw_deg'], 6))


existing = set()
for p, key in [(E3 / 'results/exp3_cases.json', 'cases'), (E4 / 'results/exp4_newcases.json', 'cases'),
               (E4G / 'results/newcases20.json', 'cases'), (E4G / 'results/finalval_cases.json', 'cases')]:
    for c in json.loads(p.read_text())[key]:
        existing.add(plc(c))

from isaacsim import SimulationApp
kit = SimulationApp({'headless': True})
import carb.settings, omni.timeline, omni.usd
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.types import ArticulationAction
from omni.physx import get_physx_scene_query_interface
from pxr import Gf, PhysicsSchemaTools, Sdf, Usd, UsdGeom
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
robot = SingleArticulation(prim_path='/ur5', name='e2e'); robot.initialize(); dof = list(robot.dof_names); reorder = [JOINTS.index(x) for x in dof]
sim = SimulationManager.get_physics_sim_view()


# ---- copied verbatim from finalval2_fkgeom_mesh.py ----
def move(tx, ty, tz, yaw):
    cube = stage.GetPrimAtPath(TARGET); mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
    tn = Gf.Transform(); tn.SetScale(OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
    xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())


def top_corners():
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]); bb = cache.ComputeWorldBound(stage.GetPrimAtPath(TARGET)); m = bb.GetMatrix(); rng = bb.GetRange(); mn, mx = rng.GetMin(), rng.GetMax(); zt = mx[2]
    return [[float(p[0]), float(p[1]), float(p[2])] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for p in [m.Transform(Gf.Vec3d(x, y, zt))]]


def collision_detail():
    shapes = []
    for link in LINKS:
        root = stage.GetPrimAtPath('/ur5/' + link + '/collisions')
        if root.IsValid():
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Gprim):
                    shapes.append((link, prim.GetPath().pathString))
    iface = get_physx_scene_query_interface(); sh, eh, tgt, er = [], [], 0, 0
    for link, sp in shapes:
        hits = []

        def on_hit(h):
            hits.append((str(getattr(h, 'rigid_body', '')), str(getattr(h, 'collision', '')))); return True
        try:
            enc = PhysicsSchemaTools.encodeSdfPath(Sdf.Path(sp)); iface.overlap_shape(enc[0], enc[1], on_hit, False)
        except Exception:
            er += 1; continue
        for rb, col in hits:
            other = rb or col
            if TARGET in other or '/Cube' in other:
                tgt += 1; continue
            ol = next((l for l in LINKS if f'/ur5/{l}' in other), None)
            if ol:
                if ol != link and (link, ol) not in ADJ and (ol, link) not in ADJ:
                    sh.append([link, ol])
            elif '/ur5' not in other and not (link == 'base_link' and 'table' in other.lower()):
                eh.append([link, other])
    return sh, eh, tgt, er


def set_branch_orig(intended):  # finalval2_fkgeom_mesh.py per-branch pose application (verbatim sequence)
    robot.set_joint_positions(intended[reorder]); robot.apply_action(ArticulationAction(joint_positions=intended[reorder])); sim.update_articulations_kinematic()
    for _ in range(16):
        kit.update()
    sim.update_articulations_kinematic()
    for _ in range(4):
        kit.update()


# ---- one-time cache
t = pc(); cache = UG.build_cache(STAGE); ev = UG.Evaluator(cache); t_cache = pc() - t
Rp = cache['R_parent']


def one_pass(tag):
    rng = np.random.default_rng(SEED)
    kept, cand, hard, rej = [], 0, 0, 0; draws = []; recs = []
    while hard < HARD_TARGET and len(kept) < FEASIBLE_CAP and cand < CAND_CAP:
        d0 = pc(); cand += 1
        tx = float(rng.uniform(*G.TX_RANGE)); ty = float(rng.uniform(*G.TY_RANGE)); h = float(rng.uniform(*G.H_RANGE)); yaw = float(rng.uniform(*G.YAW_RANGE))
        q_start = rng.uniform(-np.pi, np.pi, 6)
        if plc({'target_xy': [tx, ty], 'working_distance_m': h, 'target_yaw_deg': yaw}) in existing:
            rej += 1; draws.append({'draw': cand, 'kept': False, 'reason': 'duplicate', 'total_s': (pc() - d0) / 1e9}); continue
        T = G.T_case(tx, ty, h)
        i0 = pc(); br = G.enumerate_case(T, q_start, rng); t_ik = pc() - i0
        if not br or len(br) < 2:
            draws.append({'draw': cand, 'kept': False, 'reason': '<2 branches', 'ik_s': t_ik / 1e9, 'total_s': (pc() - d0) / 1e9}); continue
        h0 = pc()
        corners_np = G.top_corners(tx, ty, yaw)
        for b in br:
            b['occ_proxy'], b['coll_proxy'] = G.proxies(b['q'], corners_np); b['dist_start'] = float(np.linalg.norm(b['q'] - q_start))
        occ = [b for b in br if b['occ_proxy'] > 1e-9]; clr = [b for b in br if b['occ_proxy'] <= 1e-9]
        t_hf = pc() - h0
        if not (occ and clr):
            draws.append({'draw': cand, 'kept': False, 'reason': 'not hard (capsule filter)', 'ik_s': t_ik / 1e9, 'hard_filter_s': t_hf / 1e9, 'total_s': (pc() - d0) / 1e9}); continue
        hard += 1; ci = len(kept); cid = f'h{ci:03d}'
        r1 = np.random.default_rng(S1_SEED_BASE + ci)
        lights = {'G1': {'type': 'distant', 'az': 285.0, 'el': 30.0, 'intensity': 5000.0},
                  'S1': {'type': 'distant', 'az': float(r1.uniform(265, 305)), 'el': float(r1.uniform(20, 40)), 'intensity': 5000.0}}
        # ---------------- method part (Isaac + cached geometry), still inside the contiguous interval
        m0 = pc(); move(tx, ty, G.TARGET_Z, yaw)
        for _ in range(6):
            kit.update()
        corners = top_corners(); t_target = pc() - m0
        nb = len(br); elig = []; jerrs = []; t_pose = []; t_col = []; coll = []
        for b in br:
            intended = np.asarray(b['q'], np.float32)
            a = pc(); set_branch_orig(intended)
            meas = np.asarray(robot.get_joint_positions()).reshape(-1); mj = np.zeros(6)
            for j, nm in enumerate(dof):
                mj[JOINTS.index(nm)] = meas[j]
            jerr = float(np.max(np.abs(mj - intended)))
            b1 = pc(); sh, eh, tgt, er = collision_detail(); b2 = pc()
            cf = bool(not sh and not eh); pose_ok = bool(b['dp'] <= POS_TOL and b['dr'] <= ROT_TOL and jerr <= JOINT_TOL)
            elig.append(bool(cf and pose_ok and tgt == 0)); jerrs.append(jerr); t_pose.append(b1 - a); t_col.append(b2 - b1)
            coll.append({'collision_free': cf, 'pose_ok': pose_ok, 'target_overlap_shapes': tgt, 'query_errors': er})
        g0 = pc(); grid = UG.grid_pts(corners); sel = {}; OS = {}; t_geom = {}
        for cond in ('G1', 'S1'):
            gs = pc(); em = UG.emission(lights[cond]['az'], lights[cond]['el'], Rp); O = []; S = []
            for b in br:
                Wl, camW = ev.fk(np.asarray(b['q'], float)); Tm = ev.transform(Wl)
                O.append(ev.O(camW[:3, 3], corners, Tm)[0]); S.append(ev.S(grid, em, Tm)[0])
            sel[cond] = UG.select(elig, O, S, nb); OS[cond] = {'O': O, 'S': S}; t_geom[cond] = pc() - gs
        m1 = pc()
        # ---------------- (not timed) reproduction check vs stored finalval2 case
        sc = stored[ci] if ci < len(stored) else None; chk = {}
        if sc is not None:
            chk = {'case_id_match': sc['case_id'] == cid, 'target_xy_maxdiff': float(np.max(np.abs(np.array(sc['target_xy']) - [tx, ty]))),
                   'yaw_diff': abs(sc['target_yaw_deg'] - yaw), 'h_diff': abs(sc['working_distance_m'] - h),
                   'q_start_maxdiff': float(np.max(np.abs(np.array(sc['q_start_rad']) - q_start))), 'n_branches_stored': sc['n_branches'], 'n_branches_new': nb,
                   'branch_q_maxdiff': float(max(np.max(np.abs(np.array(sb['q_rad']) - b['q'])) for sb, b in zip(sc['branches'], br))) if sc['n_branches'] == nb else None,
                   'S1_light_match': abs(sc['conditions']['S1']['lights'][0]['az'] - lights['S1']['az']) < 1e-9 and abs(sc['conditions']['S1']['lights'][0]['el'] - lights['S1']['el']) < 1e-9,
                   'corners_maxdiff_vs_stored': float(np.max(np.abs(np.array(corners) - np.array(sgeo[cid]['oriented_top_corners_world'])))),
                   'eligibility_match_stored': [bool(cg['collision_free'] == bool(sgeo[cid]['branches'][str(k)]['collision_free']) and cg['pose_ok'] == bool(sgeo[cid]['branches'][str(k)]['pose_ok'])
                                                     and (cg['target_overlap_shapes'] == 0) == (sgeo[cid]['branches'][str(k)]['target_overlap_shapes'] == 0)) for k, cg in enumerate(coll)] if sc['n_branches'] == nb else None}
        rec = {'pass': tag, 'draw': cand, 'case_id': cid, 'n_branches': nb, 'n_eligible': int(sum(elig)), 'selection': sel, 'O_S': OS, 'max_joint_err_rad': max(jerrs),
               'eligibility': coll, 'check_vs_stored': chk,
               't_contiguous_placement_s': (m1 - d0) / 1e9, 't_sampling_s': (i0 - d0) / 1e9, 't_ik_cluster_refine_s': t_ik / 1e9, 't_hard_filter_capsule_s': t_hf / 1e9,
               't_gap_before_method_s': (m0 - h0 - t_hf) / 1e9, 't_target_place_corners_s': t_target / 1e9,
               't_pose_apply_s_sum': sum(t_pose) / 1e9, 't_collision_check_s_sum': sum(t_col) / 1e9, 't_pose_apply_s_per_branch': [x / 1e9 for x in t_pose],
               't_collision_s_per_branch': [x / 1e9 for x in t_col], 't_eligibility_total_s': (g0 - m0 - t_target) / 1e9,
               't_geom_select_G1_s': t_geom['G1'] / 1e9, 't_geom_select_S1_s': t_geom['S1'] / 1e9, 't_method_part_s': (m1 - m0) / 1e9}
        recs.append(rec); kept.append(cid)
        draws.append({'draw': cand, 'kept': True, 'case_id': cid, 'total_s': (m1 - d0) / 1e9})
        print(f'[e2e:{tag}] {cid} draw {cand} nb={nb} elig={sum(elig)} total={rec["t_contiguous_placement_s"]:.3f}s ik={t_ik/1e9:.3f} elig={rec["t_eligibility_total_s"]:.3f} '
              f'geomG1={t_geom["G1"]/1e9:.3f} geomS1={t_geom["S1"]/1e9:.3f} Full G1/S1={sel["G1"]["Full"]}/{sel["S1"]["Full"]} chk_q={chk.get("branch_q_maxdiff")}', flush=True)
    return recs, draws


def st(v):
    v = [float(x) for x in v]
    return {'n': len(v), 'mean_s': statistics.fmean(v), 'median_s': statistics.median(v), 'std_s': statistics.stdev(v) if len(v) > 1 else 0.0, 'min_s': min(v), 'max_s': max(v)}


res = {'what': 'end-to-end geometric selection incl. IK (181-start + clustering + refinement), PhysX joint application + eligibility, cached-mesh O/S, selection',
       'one_time_cache_build_s': t_cache / 1e9, 'stage': str(STAGE), 'stage_sha256': hashlib.sha256(STAGE.read_bytes()).hexdigest(),
       'env_threads': {v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
       'gpu_note': 'Isaac Sim headless, no render product; no other render process running', 'passes': {}}
try:
    for p in range(NPASS + 1):
        tag = 'warmup' if p == 0 else f'rep{p}'
        tp = pc(); recs, draws = one_pass(tag)
        res['passes'][tag] = {'wall_s': (pc() - tp) / 1e9, 'records': recs, 'draws': draws}
        (OUT / 'e2e_raw.json').write_text(json.dumps(res, indent=1, default=str) + '\n')
    timed = [r for k, v in res['passes'].items() if k != 'warmup' for r in v['records']]
    rejd = [d for k, v in res['passes'].items() if k != 'warmup' for d in v['draws'] if not d['kept']]
    keys = ['t_contiguous_placement_s', 't_sampling_s', 't_ik_cluster_refine_s', 't_hard_filter_capsule_s', 't_target_place_corners_s', 't_pose_apply_s_sum',
            't_collision_check_s_sum', 't_eligibility_total_s', 't_geom_select_G1_s', 't_geom_select_S1_s', 't_method_part_s']
    res['summary'] = {'n_timed_passes': NPASS, 'per_placement': {k: st([r[k] for r in timed]) for k in keys},
                      'per_branch_pose_apply': st([x for r in timed for x in r['t_pose_apply_s_per_branch']]),
                      'per_branch_collision': st([x for r in timed for x in r['t_collision_s_per_branch']]),
                      'rejected_draws_per_pass': {k: [d for d in v['draws'] if not d['kept']] for k, v in res['passes'].items()},
                      'rejected_draw_time_per_pass_s': {k: sum(d['total_s'] for d in v['draws'] if not d['kept']) for k, v in res['passes'].items()},
                      'reproduction': {'all_25_case_ids': all(len(v['records']) == 25 for v in res['passes'].values()),
                                       'draws_per_pass': {k: len(v['draws']) for k, v in res['passes'].items()},
                                       'max_branch_q_diff': max((r['check_vs_stored'].get('branch_q_maxdiff') or 0) for r in timed),
                                       'n_branch_count_mismatch': sum(1 for r in timed if r['check_vs_stored'].get('n_branches_stored') != r['n_branches']),
                                       'eligibility_mismatch': [(r['pass'], r['case_id'], i) for r in timed for i, ok in enumerate(r['check_vs_stored'].get('eligibility_match_stored') or []) if not ok],
                                       'max_corner_diff_m': max(r['check_vs_stored'].get('corners_maxdiff_vs_stored', 0) for r in timed),
                                       'max_q_start_diff': max(r['check_vs_stored'].get('q_start_maxdiff', 0) for r in timed)}}
    (OUT / 'e2e_raw.json').write_text(json.dumps(res, indent=1, default=str) + '\n')
    print('[e2e] SUMMARY', json.dumps(res['summary']['per_placement'], indent=1), json.dumps(res['summary']['reproduction'], indent=1), flush=True)
except Exception:
    res['error'] = traceback.format_exc(); (OUT / 'e2e_raw.json').write_text(json.dumps(res, indent=1, default=str) + '\n'); print('[e2e] FATAL', res['error'], flush=True)
print('[e2e] DONE written', flush=True)
try:
    kit.close()
except Exception:
    pass
