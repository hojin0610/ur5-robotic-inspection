# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: todo29_ik_standalone.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""Section timing (supplement to the in-Kit end-to-end run): the seed-5050 generation loop of gen_finalval2.py run
STANDALONE (plain kit python3 + numpy/scipy, no SimulationApp), timing generate_exp2_cases.enumerate_case
(181-start IK + clustering + refinement) and the capsule hard filter per draw. 1 warm-up + N timed passes.
Reproduction of the 25 stored placements / branches is checked. Output: results/timing_e2e/ik_standalone.json"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, json, time, statistics
from pathlib import Path
sys.dont_write_bytecode = True
E2 = Path(ARCHIVE + '/inspection_exp2_selfocclusion_20261031'); E3 = Path(ARCHIVE + '/inspection_exp3_shadow_20261031')
E4 = Path(ARCHIVE + '/inspection_exp4_ablation_20261102'); E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
sys.path.insert(0, str(E2 / 'code'))
import numpy as np
import generate_exp2_cases as G
OUT = Path(sys.argv[1]); NP = int(sys.argv[2]) if len(sys.argv) > 2 else 3
stored = json.loads((E4G / 'results/finalval2_cases.json').read_text())['cases']
pc = time.perf_counter_ns


def plc(c):
    return (round(c['target_xy'][0], 6), round(c['target_xy'][1], 6), round(c['working_distance_m'], 6), round(c['target_yaw_deg'], 6))


existing = set()
for p, key in [(E3 / 'results/exp3_cases.json', 'cases'), (E4 / 'results/exp4_newcases.json', 'cases'), (E4G / 'results/newcases20.json', 'cases'), (E4G / 'results/finalval_cases.json', 'cases')]:
    for c in json.loads(p.read_text())[key]:
        existing.add(plc(c))


def one_pass():
    rng = np.random.default_rng(5050); kept = []; cand = 0; hard = 0; rec = []
    while hard < 25 and len(kept) < 40 and cand < 600:
        cand += 1
        tx = float(rng.uniform(*G.TX_RANGE)); ty = float(rng.uniform(*G.TY_RANGE)); h = float(rng.uniform(*G.H_RANGE)); yaw = float(rng.uniform(*G.YAW_RANGE))
        q_start = rng.uniform(-np.pi, np.pi, 6)
        if plc({'target_xy': [tx, ty], 'working_distance_m': h, 'target_yaw_deg': yaw}) in existing:
            rec.append({'draw': cand, 'kept': False, 'reason': 'duplicate'}); continue
        T = G.T_case(tx, ty, h); a = pc(); br = G.enumerate_case(T, q_start, rng); t_ik = (pc() - a) / 1e9
        if not br or len(br) < 2:
            rec.append({'draw': cand, 'kept': False, 'reason': '<2 branches', 'ik_s': t_ik}); continue
        a = pc(); corners = G.top_corners(tx, ty, yaw)
        for b in br:
            b['occ_proxy'], b['coll_proxy'] = G.proxies(b['q'], corners)
        occ = [b for b in br if b['occ_proxy'] > 1e-9]; clr = [b for b in br if b['occ_proxy'] <= 1e-9]; t_hf = (pc() - a) / 1e9
        if not (occ and clr):
            rec.append({'draw': cand, 'kept': False, 'reason': 'not hard', 'ik_s': t_ik, 'hard_filter_s': t_hf}); continue
        hard += 1; ci = len(kept); kept.append(ci); sc = stored[ci]
        qd = float(max(np.max(np.abs(np.array(s['q_rad']) - b['q'])) for s, b in zip(sc['branches'], br))) if sc['n_branches'] == len(br) else None
        rec.append({'draw': cand, 'kept': True, 'case_id': f'h{ci:03d}', 'ik_s': t_ik, 'hard_filter_s': t_hf, 'n_branches': len(br), 'branch_q_maxdiff_vs_stored': qd})
    return rec


res = {'env': {v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}, 'numpy': np.__version__, 'passes': {}}
for p in range(NP + 1):
    tag = 'warmup' if p == 0 else f'rep{p}'; res['passes'][tag] = one_pass(); print(tag, 'done', flush=True)
kept = [r for k, v in res['passes'].items() if k != 'warmup' for r in v if r['kept']]
v = [r['ik_s'] for r in kept]
res['summary'] = {'n': len(v), 'mean_s': statistics.fmean(v), 'median_s': statistics.median(v), 'std_s': statistics.stdev(v), 'min_s': min(v), 'max_s': max(v),
                  'hard_filter_mean_s': statistics.fmean(r['hard_filter_s'] for r in kept), 'max_branch_q_diff': max(r['branch_q_maxdiff_vs_stored'] or 0 for r in kept),
                  'n_kept_per_pass': {k: sum(1 for r in v_ if r['kept']) for k, v_ in res['passes'].items()}}
(OUT / 'ik_standalone.json').write_text(json.dumps(res, indent=1) + '\n'); print(json.dumps(res['summary'], indent=1))
