# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: todo29_cached_benchmark.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""Cached-mesh geometric selection timing (stored candidates + stored eligibility; optical evaluation only).
No benchmark.py / br5_geometry.npz was supplied on this machine, so this implements the specification of the timing study:
  * cache prepared ONCE per run (USD read of the 7 visual link meshes -> link-frame arrays + joint constants), timed separately
  * for each of the 25 placements x {G1, S1} = 50 combinations, the 8 branches are evaluated independently:
        FK -> transform of cached link meshes + per-link AABB -> O (4 corner rays, wrist_2/3 excluded) -> S (81 rays)
    followed by eligibility filter (stored collision_free & pose_ok & no target contact) + index tie-break + Full
    selection (Occ/Shadow selections are computed in the same stage). The whole per-combination region is one
    contiguous perf_counter_ns interval; stage times are perf_counter_ns intervals inside it.
  * input reading (JSON), initial cache construction and result saving are timed separately
  * one untimed-for-statistics warm-up pass (recorded separately), then --repeat timed passes
  * original 95,694 triangles, the stored parent rotation of the light, the original segment definitions and the original
    Moller-Trumbore routine (tri_dist.seg_tris_intersect); NumPy single-threaded (BLAS/OMP thread env = 1, checked)
Run (no GPU, no Kit; must not overlap with rendering):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=<omni.usd.libs>:<pip_prebundle> LD_LIBRARY_PATH=<omni.usd.libs>/bin \
  kit/python/bin/python3 todo29_cached_benchmark.py --cases finalval2_cases.json --geometry finalval2_geom.json --repeat 3 --output timing
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_v] = '1'
import argparse, csv, json, platform, statistics, sys, time, hashlib
from pathlib import Path
sys.dont_write_bytecode = True

ap = argparse.ArgumentParser()
ap.add_argument('--cases', required=True); ap.add_argument('--geometry', required=True)
ap.add_argument('--repeat', type=int, default=3); ap.add_argument('--output', required=True)
ap.add_argument('--stage', default=ARCHIVE + '/inspection_exp4_ablation_20261102/scene/0521_1.usda')
ap.add_argument('--mesh', default=None, help='exported link-frame mesh cache (.npz from ur5_cached_geom.build_cache); if given, pxr is never imported')
ap.add_argument('--t4', default=ARCHIVE + '/remaining_experiments_20261203/T4_GEOMETRY_VALIDATION/t4_scores.json')
ap.add_argument('--orig-eval', default=ARCHIVE + '/inspection_exp4geom_20261105/results/c5_finalval2_eval.json')
args = ap.parse_args()
OUT = Path(args.output); OUT.mkdir(parents=True, exist_ok=True)


def threads():
    return int([l for l in open('/proc/self/status') if l.startswith('Threads:')][0].split()[1])


def cpu_now():
    return int(open('/proc/self/stat').read().rsplit(')', 1)[1].split()[36])


thr_before_numpy = threads()
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import ur5_cached_geom as UG
thr_after_numpy = threads()
pc = time.perf_counter_ns

# ------------------------------------------------------------------------------------------ input reading (timed)
t = pc()
cases = json.loads(Path(args.cases).read_text())['cases']
geo = json.loads(Path(args.geometry).read_text())
t_input = pc() - t
# ------------------------------------------------------------------------------------------ initial cache (timed)
t = pc()
cache = UG.load_cache(args.mesh) if args.mesh else UG.build_cache(args.stage)
ev = UG.Evaluator(cache)
t_cache = pc() - t
CACHE_MODE = ('npz:' + args.mesh) if args.mesh else ('usd:' + args.stage)
NT = ev.n_tris(); assert NT == 95694, NT
Rp = cache['R_parent']
COMBOS = [(c, cond) for c in cases for cond in ('G1', 'S1')]
STAGES = ['fk', 'xform_aabb', 'O4', 'S81']


def run_pass():
    """one pass over the 50 combinations; returns per-combination records with ns timings."""
    out = []
    for c, cond in COMBOS:
        cid = c['case_id']; g = geo[cid]; nb = len(c['branches'])
        lt = c['conditions'][cond]['lights'][0]
        cpu0 = cpu_now()
        t0 = pc()
        # --- per-combination set-up: stored corners -> 9x9 grid, light label -> world emission (R_parent)
        corners = g['oriented_top_corners_world']; grid = UG.grid_pts(corners); em = UG.emission(lt['az'], lt['el'], Rp)
        t_setup = pc() - t0
        O = [0] * nb; S = [0] * nb; bt = []
        for b in range(nb):
            q = np.asarray(c['branches'][b]['q_rad'], float)
            a = pc(); Wl, camW = ev.fk(q)
            b1 = pc(); T = ev.transform(Wl)
            b2 = pc(); O[b] = ev.O(camW[:3, 3], corners, T)[0]
            b3 = pc(); S[b] = ev.S(grid, em, T)[0]
            b4 = pc()
            bt.append({'fk': b1 - a, 'xform_aabb': b2 - b1, 'O4': b3 - b2, 'S81': b4 - b3})
        s0 = pc()
        br = g['branches']
        elig = [bool(br[str(b)]['collision_free'] and br[str(b)]['pose_ok'] and br[str(b)]['target_overlap_shapes'] == 0) for b in range(nb)]
        sel = UG.select(elig, O, S, nb)
        t1 = pc()
        out.append({'case_id': cid, 'condition': cond, 'n_branches': nb, 'n_eligible': int(sum(elig)), 'O': O, 'S': S, 'eligible': elig,
                    'sel': sel, 'setup_ns': t_setup, 'select_ns': t1 - s0, 'total_ns': t1 - t0, 'branch_ns': bt, 'cpu_start': cpu0, 'cpu_end': cpu_now()})
    return out


tw = pc(); warm = run_pass(); t_warm = pc() - tw
reps = []
for r in range(args.repeat):
    tr = pc(); res = run_pass(); reps.append({'rep': r + 1, 'wall_ns': pc() - tr, 'combos': res})
thr_during = threads()

# ------------------------------------------------------------------------------------------ result saving (timed)
ts = pc()
with open(OUT / 'timing_per_combination.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['pass', 'case_id', 'condition', 'n_branches', 'n_eligible', 'total_s', 'setup_s', 'fk_s', 'xform_aabb_s', 'O4_s', 'S81_s', 'select_s', 'cpu_start', 'cpu_end', 'Full', 'Shadow', 'Occ'])
    for tag, res in [('warmup', warm)] + [(f'rep{x["rep"]}', x['combos']) for x in reps]:
        for x in res:
            w.writerow([tag, x['case_id'], x['condition'], x['n_branches'], x['n_eligible'], x['total_ns'] / 1e9, x['setup_ns'] / 1e9,
                        *[sum(b[s] for b in x['branch_ns']) / 1e9 for s in STAGES], x['select_ns'] / 1e9, x['cpu_start'], x['cpu_end'],
                        x['sel']['Full'], x['sel']['Shadow'], x['sel']['Occ']])
with open(OUT / 'timing_per_branch.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['pass', 'case_id', 'condition', 'branch_index', 'fk_s', 'xform_aabb_s', 'O4_s', 'S81_s', 'O_hits', 'S_hits'])
    for tag, res in [('warmup', warm)] + [(f'rep{x["rep"]}', x['combos']) for x in reps]:
        for x in res:
            for b, bt in enumerate(x['branch_ns']):
                w.writerow([tag, x['case_id'], x['condition'], b, *[bt[s] / 1e9 for s in STAGES], x['O'][b], x['S'][b]])
t_save_csv = pc() - ts


# ------------------------------------------------------------------------------------------ statistics (not timed)
def st(v):
    v = [float(x) for x in v]
    return {'n': len(v), 'mean_s': statistics.fmean(v), 'median_s': statistics.median(v), 'std_s': statistics.stdev(v) if len(v) > 1 else 0.0,
            'min_s': min(v), 'max_s': max(v)}


timed = [x for r in reps for x in r['combos']]
per_branch = {s: st([b[s] / 1e9 for x in timed for b in x['branch_ns']]) for s in STAGES}
per_combo = {'total_contiguous': st([x['total_ns'] / 1e9 for x in timed]), 'setup': st([x['setup_ns'] / 1e9 for x in timed]),
             'selection_eligibility_tie_full': st([x['select_ns'] / 1e9 for x in timed]),
             **{f'{s}_sum_8br': st([sum(b[s] for b in x['branch_ns']) / 1e9 for x in timed]) for s in STAGES}}
per_combo_by_rep = {f'rep{r["rep"]}': {'total_contiguous_mean_s': statistics.fmean([x['total_ns'] / 1e9 for x in r['combos']]),
                                       'pass_wall_s': r['wall_ns'] / 1e9} for r in reps}
per_branch_total = st([(x['total_ns'] - x['setup_ns'] - x['select_ns']) / 1e9 / x['n_branches'] for x in timed])

# ------------------------------------------------------------------------------------------ comparison with originals
t4 = {(r['case'], r['branch']): r['sight']['mesh_4_hits'] for r in json.loads(Path(args.t4).read_text())['records']}
oe = {(r['case'], r['cond']): r for r in json.loads(Path(args.orig_eval).read_text())['records']}
cmp = []; s_diff = []; o_diff = []
for x in reps[0]['combos']:
    cid, cond = x['case_id'], x['condition']
    for b in range(x['n_branches']):
        stored = geo[cid]['branches'][str(b)]['shadow_mesh_ratio'][cond]
        if round(x['S'][b] / 81, 4) != stored:
            s_diff.append({'case_id': cid, 'condition': cond, 'branch': b, 'S_hits': x['S'][b], 'S_stored': stored, 'stored_hits_equiv': int(round(stored * 81))})
        if cond == 'G1' and (cid, b) in t4 and t4[(cid, b)] != x['O'][b]:
            o_diff.append({'case_id': cid, 'branch': b, 'O_hits': x['O'][b], 'T4_mesh_4_hits': t4[(cid, b)]})
    stored_S = [int(round(geo[cid]['branches'][str(b)]['shadow_mesh_ratio'][cond] * 81)) for b in range(x['n_branches'])]
    sel_stored = UG.select(x['eligible'], x['O'], stored_S, x['n_branches'])
    o = oe.get((cid, cond), {}).get('picks', {})
    cmp.append({'case_id': cid, 'condition': cond, 'Full_new': x['sel']['Full'], 'Shadow_new': x['sel']['Shadow'], 'Occ_new': x['sel']['Occ'],
                'Full_with_stored_S': sel_stored['Full'], 'Shadow_with_stored_S': sel_stored['Shadow'],
                'orig_eval_full_capsuleO': o.get('full', {}).get('branch'), 'orig_eval_shadow': o.get('shadow', {}).get('branch'), 'orig_eval_occ_capsuleO': o.get('occ', {}).get('branch'),
                'Full_eq_Shadow_new': x['sel']['Full'] == x['sel']['Shadow'], 'n_eligible': x['n_eligible'],
                'n_tied_Full_key': sum(1 for b in range(x['n_branches']) if x['eligible'][b] and x['O'][b] == 0 and x['S'][b] == x['S'][x['sel']['Full']]) if x['sel']['Full'] is not None else None})
same_sel_reps = all([(y['sel']) for y in r['combos']] == [y['sel'] for y in reps[0]['combos']] for r in reps) and [y['sel'] for y in warm] == [y['sel'] for y in reps[0]['combos']]
summary = {
    'what': 'cached-mesh geometric selection timing, stored candidates + stored eligibility (optical evaluation only; IK and PhysX eligibility NOT included)',
    'machine': {'cpu': [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0], 'hostname': platform.node(),
                'os': platform.platform(), 'python': sys.version.split()[0], 'numpy': np.__version__,
                'gpu_note': 'GPU not used by this benchmark; no render process running (checked before launch)',
                'affinity_cpus': sorted(os.sched_getaffinity(0)), 'governor': open('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor').read().strip()},
    'single_thread': {'env': {v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                      'process_threads_before_numpy': thr_before_numpy, 'after_numpy_import': thr_after_numpy, 'after_timed_passes': thr_during},
    'inputs': {'cases': args.cases, 'cases_sha256': hashlib.sha256(Path(args.cases).read_bytes()).hexdigest(), 'geometry': args.geometry,
               'geometry_sha256': hashlib.sha256(Path(args.geometry).read_bytes()).hexdigest(), 'stage': args.stage,
               'stage_sha256': hashlib.sha256(Path(args.stage).read_bytes()).hexdigest(), 'n_tris': NT, 'n_combinations': len(COMBOS),
               'branches_per_combination': sorted({x['n_branches'] for x in timed})},
    'cache_mode': CACHE_MODE, 'mesh_npz_sha256': hashlib.sha256(Path(args.mesh).read_bytes()).hexdigest() if args.mesh else None,
    'one_time_s': {'input_reading_json': t_input / 1e9, 'initial_cache_load_or_build': t_cache / 1e9, 'warmup_pass_total': t_warm / 1e9,
                   'result_saving_csv': t_save_csv / 1e9},
    'repeats': args.repeat, 'per_branch_stage': per_branch, 'per_branch_all_four_stages': per_branch_total, 'per_combination': per_combo,
    'per_combination_by_repeat': per_combo_by_rep,
    'warmup_per_combination_total': st([x['total_ns'] / 1e9 for x in warm]),
    'selection_identical_across_warmup_and_repeats': same_sel_reps,
    'comparison': {'S_vs_stored_finalval2_geom_n': sum(x['n_branches'] for x in reps[0]['combos']), 'S_mismatch': s_diff,
                   'O_vs_T4_mesh4_n': 200, 'O_mismatch': o_diff,
                   'Full_eq_Shadow_new_count': sum(c_['Full_eq_Shadow_new'] for c_ in cmp),
                   'Full_new_vs_Full_with_stored_S_diff': [c_ for c_ in cmp if c_['Full_new'] != c_['Full_with_stored_S']],
                   'Shadow_new_vs_orig_eval_shadow_diff': [c_ for c_ in cmp if c_['Shadow_new'] != c_['orig_eval_shadow']],
                   'Full_new_vs_orig_eval_full_capsuleO_diff': [c_ for c_ in cmp if c_['Full_new'] != c_['orig_eval_full_capsuleO']],
                   'Full_tied_combinations': sum(1 for c_ in cmp if (c_['n_tied_Full_key'] or 0) > 1),
                   'per_combination': cmp}}
t = pc()
(OUT / 'timing_summary.json').write_text(json.dumps(summary, indent=1, default=str) + '\n')
(OUT / 'timing_raw_ns.json').write_text(json.dumps({'warmup': warm, 'repeats': reps}, default=str) + '\n')
summary['one_time_s']['result_saving_json'] = (pc() - t) / 1e9
(OUT / 'timing_summary.json').write_text(json.dumps(summary, indent=1, default=str) + '\n')
print(json.dumps({k: summary[k] for k in ('one_time_s', 'per_branch_stage', 'per_combination', 'single_thread')}, indent=1))
print('S mismatch', len(s_diff), 'O mismatch', len(o_diff), 'Full==Shadow', summary['comparison']['Full_eq_Shadow_new_count'], '/50',
      'Full vs stored-S', len(summary['comparison']['Full_new_vs_Full_with_stored_S_diff']), 'tied', summary['comparison']['Full_tied_combinations'])
