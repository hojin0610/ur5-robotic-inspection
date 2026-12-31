"""Experiments 2 and 3 - selection rules with the mesh-based sight measure and their evaluation (paper Sec. 4.2,
Fig. 4(a-c), Tables A5 and A6, Appendix A.2/A.3/A.5).

Selection (geometry only, no rendered values):
  E           = eligible candidates of a placement: pose_ok, collision_free, no target overlap, no query error
                (data/exp2/exp23_geom_checks.json, experiments/exp2/exp23_geometry_checks.py); 960 of 980
  O           = mesh sight measure, 4 corner rays, base..wrist_1 (cached meshes, stored joint vectors,
                oriented target corners of exp23_geom_checks.json)
  Pose        = min ||q - q_start||_2 over E
  Collision   = min capsule collision measure (coll_proxy of exp3_cases.json) over E
  Occ         = min O over E
  Occ+Collision = min collision measure among the candidates attaining min O
  ties        -> lowest stored branch index

Evaluation (rendered values, never used for selection):
  observations of the selected (placement, light, configuration) combinations are taken from the original C5
  rendering (data/exp3/exp3_results_c5.json, keyed by placement, light and branch) and, for combinations it does
  not contain, from data/exp3/exp3_additional_observations.csv (same engine and settings, separate sessions).
  Experiment 2: visibility V >= 0.99 under G1 (identical under all six lights).
  Experiment 3: darkening D (measurable observations), paired Pose-Occ contrasts per light (mean Delta D with a
  5,000-sample placement bootstrap, seed 0), binary D <= 0.05 gains/losses with exact McNemar tests and Holm
  correction over 18 tests (Collision, Occ, Occ+Collision vs Pose; six lights).
  Sensitivity: repeat noise eta > 0.02 (and the three-repeat re-measurement, data/exp3/exp3_remeasure_c5.json);
  common co-visible region (tau = 0.05; 'common_region' of exp3_results_c5.json, available where the selected
  Pose and Occ configurations coincide with a stored Pose/aware pair).

Writes outputs/exp2/results/{exp23_mesh_candidates.csv, exp23_selections.csv, exp23_observations.csv,
exp23_mesh_selection.json}.
Run: python experiments/exp2/exp23_mesh_selection.py [--no-recompute] [--selection-only]   (numpy + scipy)
"""
import argparse
import csv
import json
import sys
from math import comb
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--no-recompute', action='store_true', help='use the archived exp23_mesh_candidates.csv (no ray tests)')
ap.add_argument('--selection-only', action='store_true', help='write candidates and selections only')
ap.add_argument('--boot', type=int, default=5000)
args = ap.parse_args()

LIGHTS = ['G1', 'G2', 'G3', 'G4', 'S1', 'S2']
RULES = ['Pose', 'Collision', 'Occ', 'Occ+Collision']
OLD = {'Pose': 'pose_only', 'Collision': 'pose_collision', 'Occ': 'pose_occlusion', 'Occ+Collision': 'pose_occ_collision'}
V_MIN, D_MAX, ETA_FLAG = 0.99, 0.05, 0.02
out_dir = P.workdir('exp2') / 'results'
cases = json.loads(P.data('exp3', 'exp3_cases.json').read_text())['cases']
geom = json.loads(P.upstream('exp2', 'results/exp23_geom_checks.json', P.data('exp2', 'exp23_geom_checks.json')).read_text())

# ------------------------------------------------------------------ 1. candidates and mesh sight measure
cand_csv = out_dir / 'exp23_mesh_candidates.csv'
if args.no_recompute:
    old = {(r['case'], int(r['b'])): int(r['O_mesh_hits']) for r in csv.DictReader(open(P.upstream(
        'exp2', 'results/exp23_mesh_candidates.csv', P.results('exp2', 'exp23_mesh_candidates.csv'))))}
else:
    import cached_geometry as UG
    ev = UG.Evaluator(UG.load_cache(P.MESH_CACHE))
rows = []
for c in cases:
    cid = c['case_id']; g = geom[cid]; corners = np.array(g['oriented_top_corners_world'], float)
    for bi, b in enumerate(c['branches']):
        gb = g['branches'][str(bi)]
        if args.no_recompute:
            o = old[(cid, bi)]
        else:
            W, Wc = ev.fk(b['q_rad']); o, _ = ev.O(Wc[:3, 3], corners, ev.transform(W))
        rows.append(dict(case=cid, b=bi, category=c['category'],
                         eligible=bool(gb['pose_ok'] and gb['collision_free'] and gb['target_overlap_shapes'] == 0 and gb['query_errors'] == 0),
                         pose_ok=bool(gb['pose_ok']), collision_free=bool(gb['collision_free']), target_overlap=int(gb['target_overlap_shapes']),
                         O_mesh_hits=int(o), O_capsule=float(b['occ_proxy']), collision_measure=float(b['coll_proxy']),
                         dist_start=float(b['dist_start_rad'])))
with cand_csv.open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------------ 2. selection
byc = {}
for r in rows:
    byc.setdefault(r['case'], []).append(r)
pick = lambda E, key: min(E, key=lambda r: (key(r), r['b']))['b']  # noqa: E731
sel = {}
for cid, g in byc.items():
    E = [r for r in g if r['eligible']]; mo = min(r['O_mesh_hits'] for r in E)
    sel[cid] = {'Pose': pick(E, lambda r: r['dist_start']), 'Collision': pick(E, lambda r: r['collision_measure']),
                'Occ': pick(E, lambda r: r['O_mesh_hits']),
                'Occ+Collision': pick([r for r in E if r['O_mesh_hits'] == mo], lambda r: r['collision_measure'])}
cat = {cid: g[0]['category'] for cid, g in byc.items()}
capsule = {c['case_id']: {k: int(c['method_selection'][v]) for k, v in OLD.items()} for c in cases}
with (out_dir / 'exp23_selections.csv').open('w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['case', 'category', 'n_candidates', 'n_eligible'] + [f'pick_{k}' for k in RULES])
    for cid in byc:
        w.writerow([cid, cat[cid], len(byc[cid]), sum(r['eligible'] for r in byc[cid])] + [sel[cid][k] for k in RULES])
n_el = sum(r['eligible'] for r in rows)
print(f'candidates {len(rows)}, eligible {n_el}; selections written')
if args.selection_only:
    sys.exit(0)

# ------------------------------------------------------------------ 3. observations
E3 = json.loads(P.data('exp3', 'exp3_results_c5.json').read_text())
obs = {}
for r in E3['results']:
    obs[(r['case_id'], r['condition'], int(r['branch_index']))] = dict(
        V=float(r['V']), D=float(r['darkening']) if r['measurable'] else None, eta=r.get('noise_p99'), source='original C5 rendering')
extra = list(csv.DictReader(open(P.data('exp3', 'exp3_additional_observations.csv'))))
for r in extra:
    k = (r['case_id'], r['condition'], int(r['branch_index']))
    assert k not in obs, k
    obs[k] = dict(V=float(r['V']), D=float(r['darkening']) if r['measurable'] == 'True' else None,
                  eta=float(r['noise_p99']), source=r['source'])
need = {(cid, L, sel[cid][m]) for cid in byc for L in LIGHTS for m in RULES}
missing = sorted(k for k in need if k not in obs)
assert not missing, f'no observation for {missing[:5]}'
n_extra_used = sum(1 for r in extra if (r['case_id'], r['condition'], int(r['branch_index'])) in need)
with (out_dir / 'exp23_observations.csv').open('w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['case', 'category', 'light', 'rule', 'branch', 'V', 'D', 'measurable', 'source'])
    for cid in byc:
        for L in LIGHTS:
            for m in RULES:
                o = obs[(cid, L, sel[cid][m])]
                w.writerow([cid, cat[cid], L, m, sel[cid][m], o['V'], '' if o['D'] is None else o['D'], o['D'] is not None, o['source']])


# ------------------------------------------------------------------ 4. statistics
def mcnemar(a, b):
    g = sum(x and not y for x, y in zip(a, b)); l = sum(y and not x for x, y in zip(a, b)); n = g + l  # noqa: E741
    return g, l, (min(1.0, 2 * sum(comb(n, k) for k in range(min(g, l) + 1)) / 2 ** n) if n else 1.0)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj


vis = lambda cid, m, L='G1': obs[(cid, L, sel[cid][m])]['V'] >= V_MIN  # noqa: E731
hard = [c for c in byc if cat[c] == 'hard']
exp2 = {m: dict(all=sum(vis(c, m) for c in byc), hard=sum(vis(c, m) for c in hard),
                identical_under_all_lights=all(sum(vis(c, m, L) for c in byc) == sum(vis(c, m) for c in byc) for L in LIGHTS))
        for m in RULES}
d = np.array([float(vis(c, 'Occ+Collision')) - float(vis(c, 'Pose')) for c in hard])
rng = np.random.default_rng(0)
bs = [d[rng.choice(len(d), len(d), True)].mean() for _ in range(args.boot)]
exp2_paired = dict(n=len(hard), delta_pp=round(100 * d.mean(), 1), ci95_pp=[round(100 * float(x), 1) for x in np.percentile(bs, [2.5, 97.5])])

per_light, tests = {}, []
for L in LIGHTS:
    Dm = {m: {c: obs[(c, L, sel[c][m])]['D'] for c in byc} for m in RULES}
    pairs = [c for c in byc if Dm['Pose'][c] is not None and Dm['Occ'][c] is not None]
    dd = np.array([Dm['Pose'][c] - Dm['Occ'][c] for c in pairs])
    rng = np.random.default_rng(0)
    bsd = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(args.boot)]
    occD = [v for v in Dm['Occ'].values() if v is not None]
    per_light[L] = dict(n_pairs=len(pairs), mean_delta_D=round(float(dd.mean()), 4),
                        ci95=[round(float(x), 4) for x in np.percentile(bsd, [2.5, 97.5])],
                        mean_D_measurable={m: round(float(np.mean([v for v in Dm[m].values() if v is not None])), 4) for m in RULES},
                        n_measurable={m: sum(v is not None for v in Dm[m].values()) for m in RULES})
    for m in ('Collision', 'Occ', 'Occ+Collision'):
        g, l, p = mcnemar([Dm[m][c] <= D_MAX for c in pairs], [Dm['Pose'][c] <= D_MAX for c in pairs])
        tests.append(dict(light=L, contrast=f'{m} vs Pose', gains=g, losses=l, p_exact=p))
for t, a in zip(tests, holm([t['p_exact'] for t in tests])):
    t['p_holm'] = a
n_obs = len(byc) * len(LIGHTS) * len(RULES)
n_meas = sum(obs[(c, L, sel[c][m])]['D'] is not None for c in byc for L in LIGHTS for m in RULES)

# sensitivity: elevated repeat noise and common co-visible region
noisy = sorted(k for k in need if obs[k]['eta'] is not None and obs[k]['eta'] > ETA_FLAG)
rem = {(r['case_id'], r['condition'], int(r['branch_index'])): r for r in json.loads(P.data('exp3', 'exp3_remeasure_c5.json').read_text())['results']}
noisy_rows = [dict(key=f'{k[0]}/{k[1]}/br{k[2]}', D=round(obs[k]['D'], 4), D_three_repeats=round(rem[k]['darkening'], 4),
                   class_retained=(obs[k]['D'] <= D_MAX) == (rem[k]['darkening'] <= D_MAX)) for k in noisy if k in rem]
excl = []
for L in LIGHTS:
    Dm = {m: {c: obs[(c, L, sel[c][m])]['D'] for c in byc} for m in RULES}
    for m in ('Collision', 'Occ', 'Occ+Collision'):
        pairs = [c for c in byc if Dm['Pose'][c] is not None and Dm[m][c] is not None and Dm['Occ'][c] is not None and Dm['Pose'][c] is not None
                 and not any((c, L, sel[c][r]) in noisy for r in ('Pose', m))]
        g, l, p = mcnemar([Dm[m][c] <= D_MAX for c in pairs], [Dm['Pose'][c] <= D_MAX for c in pairs])
        excl.append(dict(light=L, contrast=f'{m} vs Pose', gains=g, losses=l, p_exact=p))
for t, a in zip(excl, holm([t['p_exact'] for t in excl])):
    t['p_holm'] = a
cr = {(x['case_id'], x['condition'], x['aware']): x for x in E3['common_region']}
common = {}
for L in LIGHTS:
    vals = []
    for c in byc:
        if capsule[c]['Pose'] != sel[c]['Pose']:
            continue
        aw = [OLD[a] for a in ('Occ', 'Occ+Collision', 'Collision') if capsule[c][a] == sel[c]['Occ'] and (c, L, OLD[a]) in cr]
        if aw and cr[(c, L, aw[0])].get('delta_D_common') is not None:
            vals.append(cr[(c, L, aw[0])]['delta_D_common'])
    common[L] = dict(n_pairs=len(vals), mean_delta_D=round(float(np.mean(vals)), 4))

summary = dict(
    candidates=len(rows), eligible=n_el, placements=len(byc), hard=len(hard),
    selections_changed_vs_capsule_rules={m: sum(sel[c][m] != capsule[c][m] for c in byc) for m in RULES},
    observations=dict(placement_light_rule=n_obs, measurable_D=n_meas, distinct_combinations=len(need),
                      from_original_rendering=sum(obs[k]['source'] == 'original C5 rendering' for k in need),
                      from_additional_sessions=n_extra_used, additional_rows_unused=len(extra) - n_extra_used),
    table_A5=exp2, exp2_hard_paired_occ_collision_vs_pose=exp2_paired,
    table_A6={L: dict(**per_light[L], **{k: v for t in tests if t['light'] == L and t['contrast'] == 'Occ vs Pose'
                                         for k, v in (('gains', t['gains']), ('losses', t['losses']), ('p_holm', t['p_holm']))})
              for L in LIGHTS},
    binary_tests_holm18=tests,
    sensitivity=dict(eta_above_0p02=noisy_rows, n_eta_above_0p02=len(noisy), holm18_excluding_noisy=excl,
                     common_region_tau0p05=common),
)
(out_dir / 'exp23_mesh_selection.json').write_text(json.dumps(summary, indent=1) + '\n')

print(f"observations {n_obs}, measurable D {n_meas}; distinct combinations {len(need)} "
      f"({summary['observations']['from_original_rendering']} original + {n_extra_used} additional)")
print('Table A5  visibility V >= 0.99 (G1)       all 123        hard 120')
for m in RULES:
    print(f"  {m:14} {exp2[m]['all']:>5} ({100 * exp2[m]['all'] / len(byc):5.1f}%)   {exp2[m]['hard']:>4} ({100 * exp2[m]['hard'] / len(hard):5.1f}%)")
print(f"  Occ+Collision vs Pose on the hard subset: {exp2_paired['delta_pp']} pp, 95% CI {exp2_paired['ci95_pp']}")
print('Table A6  Pose-Occ on paired placements')
for L in LIGHTS:
    t = summary['table_A6'][L]
    print(f"  {L}: n={t['n_pairs']} dD={t['mean_delta_D']:.4f} CI={t['ci95']} gains/losses {t['gains']}/{t['losses']} "
          f"p_Holm={t['p_holm']:.4f} | mean D Occ {t['mean_D_measurable']['Occ']:.3f}")
print('significant after Holm (18 tests):', [f"{t['light']} {t['contrast']}" for t in tests if t['p_holm'] < 0.05])
print(f'eta > 0.02: {len(noisy)} combinations; classes retained in three-repeat renders: {all(r["class_retained"] for r in noisy_rows)}; '
      'significant after Holm without them:', [f"{t['light']} {t['contrast']}" for t in excl if t['p_holm'] < 0.05])
print('common region (tau 0.05):', {L: (v['n_pairs'], v['mean_delta_D']) for L, v in common.items()})
print('wrote', P.rel(out_dir))
