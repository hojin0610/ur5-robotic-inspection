"""Compare the numbered results of the manuscript with the result files of this package.

Covers Experiments 1-4 and Sec. 4.3 (Figs. 1(c), 2, 3, 4, 5, 6, 7; Tables A4-A8; Appendices A.1, A.3, A.5).
Tables 4, 5 and A9-A12 are checked by their own scripts under supplementary/.
Reads results/ (or, when UR5I_OUTPUT_DIR is set, the regenerated files there).

Every value is printed with its manuscript value and one of
  match   equal at the precision printed in the manuscript
  approx  bootstrap percentile interval: the end points depend on the resampling implementation and seed;
          accepted when each end point is within 0.01 of the manuscript, or within one grid step for statistics
          on a coarse grid (1/50 for the ranking fractions, 1/120 = 0.83 pp for the Exp. 2 interval; tolerance 1 pp)
  DIFFERS anything else (exit status 1)

Run: python scripts/check_manuscript_values.py   (standard library only)
"""
import csv
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ['UR5I_OUTPUT_DIR']) if os.environ.get('UR5I_OUTPUT_DIR') else None


def res(exp, name):
    """regenerated result if present, else the archived one."""
    if OUT is not None and (OUT / exp / 'results' / name).exists():
        return OUT / exp / 'results' / name
    return REPO / 'results' / exp / name


rows, bad, approx = [], 0, 0


def chk(item, got, want, nd=None, tol=None):
    """nd: compare after rounding to nd decimals; tol: approximate interval end points."""
    global bad, approx
    if tol is not None:
        ok = all(abs(g - w) <= tol for g, w in zip(got, want)); exact = all(round(g, nd) == w for g, w in zip(got, want))
        status = 'match' if exact else ('approx' if ok else 'DIFFERS')
    elif nd is not None:
        status = 'match' if round(got, nd) == want else 'DIFFERS'
    else:
        status = 'match' if got == want else 'DIFFERS'
    bad += status == 'DIFFERS'; approx += status == 'approx'
    rows.append((item, want, got if nd is None or tol is not None else round(got, nd), status))


def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


# ------------------------------------------------------------------ Experiment 1
A4 = {'br0': (0, 0, 1.0000, 0.0002), 'br1': (2, 81, 0.7108, 0.9903), 'br2': (0, 54, 1.0000, 0.7020), 'br3': (0, 0, 1.0000, 0.0003),
      'br4': (0, 54, 1.0000, 0.6900), 'br5': (2, 81, 0.7291, 0.9906), 'br6': (2, 81, 0.7078, 0.9902), 'br7': (2, 81, 0.6915, 0.9900)}
mm = {r['branch']: r for r in csv.DictReader(open(res('exp1', 'exp1_mesh_measures.csv')))}
for b, (o, s, v, d) in A4.items():
    chk(f'Table A4 {b} O, S (of 4, 81)', (int(mm[b]['O_blocked']), int(mm[b]['S_blocked'])), (o, s))
    chk(f'Table A4 {b} V', float(mm[b]['V']), v, 4); chk(f'Table A4 {b} D', float(mm[b]['D']), d, 4)
chk('Fig. 3 feasible (V >= 0.99, D <= 0.01)', sorted(b for b, r in mm.items() if r['feasible'] == 'True'), ['br0', 'br3'])
chk('Fig. 1(c) br5 first link from the target: upper arm / forearm', mm['br5']['S_first_hit_from_target'],
    'upper_arm_link:52|forearm_link:29')
ap = json.loads(res('exp1', 'exp1_appendix_checks.json').read_text())
chk('A.1 max camera position deviation (mm)', ap['max_camera_deviation']['position_mm'], 0.0273, 4)
chk('A.1 max camera rotation deviation (deg)', ap['max_camera_deviation']['rotation_deg'], 0.00325, 5)
chk('A.3 light azimuth label / elevation (deg)', ap['light_az_label_el_deg'], [270.0, 30.0])
f2 = ap['fig2']
chk('Fig. 2 reference / occluded / co-visible / darkened px', [f2[k] for k in ('reference_px', 'occluded_px', 'covisible_px', 'darkened_px')],
    [23570, 6385, 17185, 17022])
chk('Fig. 2 original run darkened px', f2['original_darkened_px'], 17024)
a3 = ap['appendix_A3']
chk('A.3 four- and eight-branch intersections (px)', [a3['C4_px'], a3['C8_px']], [23570, 15397])
chk('A.3 branches passing fixed tau 0.03 and 0.05 (R, C4, C8)', a3['pass_both_fixed_tau'], {k: ['br0', 'br3'] for k in ('R', 'C4', 'C8')})
chk('A.3 adaptive darkened px on C4, br0 / br3', [a3['adaptive_darkened_px_in_C4'][b] for b in ('br0', 'br3')], [4, 7])
nb = a3['repeat_noise_bound']
chk('A.3 lower bound on darkened px, br2 / br4', [nb[b]['darkened_lower_bound_on_C4'] for b in ('br2', 'br4')], [16327, 16040])
chk('A.3 4/3 noise bound: tau = 0.03 for br0, br3', [nb[b]['tau_upper_bound'] for b in ('br0', 'br3')], [0.03, 0.03])
chk('A.3 4/3 noise bound: tau < 0.08 for br2, br4', all(nb[b]['tau_upper_bound'] < 0.08 for b in ('br2', 'br4')), True)

# ------------------------------------------------------------------ Experiments 2 and 3
e = json.loads(res('exp2', 'exp23_mesh_selection.json').read_text())
chk('Sec. 4.2 candidates / eligible', [e['candidates'], e['eligible']], [980, 960])
for m, (a, h) in {'Pose': (86, 83), 'Collision': (120, 117), 'Occ': (123, 120), 'Occ+Collision': (123, 120)}.items():
    chk(f'Table A5 {m} all / hard', [e['table_A5'][m]['all'], e['table_A5'][m]['hard']], [a, h])
chk('Table A5 visibility identical under the six lights', all(e['table_A5'][m]['identical_under_all_lights'] for m in e['table_A5']), True)
chk('A.6 Occ+Collision vs Pose, hard subset (pp)', e['exp2_hard_paired_occ_collision_vs_pose']['delta_pp'], 30.8, 1)
chk('A.6 Occ+Collision vs Pose, 95% interval (pp)', e['exp2_hard_paired_occ_collision_vs_pose']['ci95_pp'], [23.3, 39.2], 1, tol=1.0)
o = e['observations']
chk('A.6 observations / measurable D', [o['placement_light_rule'], o['measurable_D']], [2952, 2880])
chk('A.3 distinct combinations / original / additional', [o['distinct_combinations'], o['from_original_rendering'],
                                                          o['from_additional_sessions']], [1698, 1650, 48])
A6 = {'G1': (0.1265, [0.0293, 0.2211], 26, 16, 1.0), 'G2': (0.0598, [0.0173, 0.1066], 17, 4, 0.1080),
      'G3': (0.0276, [-0.0155, 0.0746], 6, 5, 1.0), 'G4': (0.1353, [0.0375, 0.2297], 27, 16, 1.0),
      'S1': (0.1101, [0.0216, 0.1981], 16, 15, 1.0), 'S2': (0.0991, [0.0513, 0.1527], 18, 3, 0.0238)}
for L, (dd, ci, g, l, p) in A6.items():
    t = e['table_A6'][L]
    chk(f'Table A6 {L} paired placements', t['n_pairs'], 111)
    chk(f'Table A6 {L} mean Delta D', t['mean_delta_D'], dd, 4)
    chk(f'Table A6 {L} 95% interval', t['ci95'], ci, 4, tol=0.01)
    chk(f'Table A6 {L} gains / losses', [t['gains'], t['losses']], [g, l])
    chk(f'Table A6 {L} p_Holm', t['p_holm'], p, 4)
chk('Sec. 4.2 Holm-significant binary tests (of 18)', sorted(f"{t['light']} {t['contrast']}" for t in e['binary_tests_holm18'] if t['p_holm'] < 0.05),
    ['S2 Collision vs Pose', 'S2 Occ vs Pose', 'S2 Occ+Collision vs Pose'])
for L, v in {'G1': 35.1, 'G4': 33.8, 'S1': 34.7}.items():
    chk(f'Sec. 4.2 mean D of Occ under {L} (%)', 100 * e['table_A6'][L]['mean_D_measurable']['Occ'], v, 1)
sn = e['sensitivity']
chk('A.5 combinations with eta > 0.02', sn['n_eta_above_0p02'], 7)
chk('A.5 three-repeat renders keep the classes', all(r['class_retained'] for r in sn['eta_above_0p02']), True)
chk('A.5 S2 tests stay significant without them', sorted(f"{t['light']} {t['contrast']}" for t in sn['holm18_excluding_noisy'] if t['p_holm'] < 0.05),
    ['S2 Collision vs Pose', 'S2 Occ vs Pose', 'S2 Occ+Collision vs Pose'])
chk('A.5 common region: pairs per light', sorted({v['n_pairs'] for v in sn['common_region_tau0p05'].values()}), [99])
chk('A.5 common region: mean reduction positive (six lights)', all(v['mean_delta_D'] > 0 for v in sn['common_region_tau0p05'].values()), True)

# ------------------------------------------------------------------ Experiment 4
x = json.loads(res('exp4', 'exp4_mesh_selection.json').read_text())
chk('Sec. 4.5 observations / measurable', [x['n_observations'], x['n_measurable']], [400, 368])
A7 = {'Pose': ((9, 0.4749), (9, 0.4231)), 'Occ': ((15, 0.3222), (12, 0.3505)), 'Shadow': ((25, 0.0042), (24, 0.0341)),
      'Full': ((25, 0.0042), (24, 0.0341)), 'Oracle': ((25, 0.0041), (24, 0.0315))}
for m, per in A7.items():
    for L, (s, d) in zip(('G1', 'S1'), per):
        chk(f'Table A7 {m} {L} success', x['per_light'][L]['success'][m], s)
        chk(f'Table A7 {m} {L} mean D', x['per_light'][L]['mean_D_measurable'][m][0], d, 4)
for L in ('G1', 'S1'):
    chk(f'Table A7 random branch {L} (expected)', x['per_light'][L]['random_branch_expected_success'], 7.8, 1)
chk('A.5 Wilson interval Full G1 / S1 (%)', [wilson(25, 25), wilson(24, 25)], [[86.7, 100.0], [80.5, 99.3]])
ph = {(c['contrast'], c['light']): c for c in x['mcnemar_holm']}
for (c, L), (g, l, p) in {('Full_vs_Pose', 'G1'): (16, 0, 0.000183), ('Full_vs_Pose', 'S1'): (15, 0, 0.000305),
                          ('Full_vs_Occ', 'G1'): (10, 0, 0.003906), ('Full_vs_Occ', 'S1'): (12, 0, 0.001953)}.items():
    chk(f'A.5 {c} {L} gains / losses', [ph[(c, L)]['gains'], ph[(c, L)]['losses']], [g, l])
    chk(f'A.5 {c} {L} p_Holm', ph[(c, L)]['p_holm'], p, 6)
chk('A.5 sight-obstructed observations', x['sight_obstructed_observations'], 136)
chk('A.5 rho(O, S)', x['spearman_O_S'], 0.622, 3)
chk('A.5 Occ differs from Shadow (of 50)', sum(x['per_light'][L]['occ_differs_from_shadow'] for L in ('G1', 'S1')), 26)
chk('Sec. 4.5 Full equals Shadow (of 50)', sum(x['per_light'][L]['full_equals_shadow'] for L in ('G1', 'S1')), 50)
for k, w in {'generated': (226, 33, 3, 106, .987, .873, .943, .919, [[.967, 1.0], [.760, .963], [.887, .996], [.848, .961]]),
             'eligible': (219, 33, 3, 105, .986, .869, .944, .918, [[.965, 1.0], [.751, .961], [.886, .998], [.847, .959]])}.items():
    p = x[f'prediction_{k}']
    chk(f'Table A8 {k} TP / FP / FN / TN', [p['TP'], p['FP'], p['FN'], p['TN']], list(w[:4]))
    for i, s in enumerate(('recall', 'precision', 'roc_auc', 'spearman_S_D')):
        chk(f'Table A8 {k} {s}', p[s], w[4 + i], 3)
        chk(f'Table A8 {k} {s} 95% interval', p['ci95'][s], w[8][i], 3, tol=0.01)
rk = x['ranking']
chk('Table A8 minimum D, fixed order / any tied minimum S (of 50)', [rk['min_D_fixed_order'], rk['min_D_any_tied_min_S']], [23, 47])
chk('Table A8 minimum D, fixed order 95% interval', rk['ci95']['min_D_fixed_order_fraction'], [.32, .60], 2, tol=0.02 + 1e-9)
chk('Table A8 minimum D, any tied 95% interval', rk['ci95']['min_D_any_tied_min_S_fraction'], [.88, 1.00], 2, tol=0.02 + 1e-9)
chk('Table A8 mean Kendall tau_b generated / eligible', [round(rk['mean_kendall_tau_b_generated'], 3), round(rk['mean_kendall_tau_b_eligible'], 3)],
    [.841, .840])
chk('Table A8 Kendall tau_b 95% interval (generated)', rk['ci95']['mean_kendall_tau_b_generated'], [.765, .899], 3, tol=0.01)
chk('Table A8 Kendall tau_b 95% interval (eligible)', rk['ci95']['mean_kendall_tau_b_eligible'], [.765, .899], 3, tol=0.01)
chk('Table A8 undefined tau_b', rk['undefined_tau'], 1)
chk('Sec. 4.5 mean regret Full vs Oracle', rk['mean_regret_full_vs_oracle'], 0.00133, 5)
chk('Table A8 regret 95% interval', rk['ci95']['mean_regret_full_vs_oracle'], [0.00014, 0.00323], 5, tol=0.0001)
chk('A.5 Full optical keys tied (of 50)', rk['full_key_ties'], 48)
fe = x['feasibility']
chk('Fig. 4(d) eligible / both / G1 only / S1 only / neither',
    [fe['eligible_configurations'], fe['both'], fe['G1_only'], fe['S1_only'], fe['neither']], [196, 49, 12, 12, 123])
chk('Fig. 4(d) placements whose feasible set changes', fe['placements_feasible_set_changes'], 13)
chk('A.5 median feasible fraction G1 / S1', [fe['median_feasible_fraction']['G1'], fe['median_feasible_fraction']['S1']], [0.25, 0.25])
chk('A.5 combination without a feasible configuration', fe['combos_without_feasible'], ['h023/S1'])
sm = x['sight_mesh_4rays']
chk('A.2 mesh sight test vs V < 0.99 (TP, FP, FN, TN)', [sm['TP'], sm['FP'], sm['FN'], sm['TN']], [68, 0, 0, 132])

cand = list(csv.DictReader(open(res('exp4', 'exp4_mesh_candidates.csv'))))
g1 = [r for r in cand if r['light'] == 'G1']
cnt = [sum(int(r['O_mesh_hits']) == k for r in g1) for k in range(5)]
chk('Fig. 6(a) configurations with O = 0/4 .. 4/4', cnt, [132, 6, 30, 27, 5])
chk('Fig. 6(b) measurable observations G1 / S1', [sum(r['measurable'] == 'True' for r in cand if r['light'] == L) for L in ('G1', 'S1')], [184, 184])
chk('A.5 O > 0 exactly when V < 0.99 (of 400)', sum((int(r['O_mesh_hits']) > 0) == (float(r['V']) < 0.99) for r in cand), 400)
cd = {(r['case'], r['light'], int(r['b'])): r for r in cand}
pl = list(csv.DictReader(open(res('exp4', 'exp4_mesh_placement_light.csv'))))
D = lambda r, m: cd[(r['case'], r['light'], int(r[f'pick_{m}']))]  # noqa: E731
for L, med, n01 in (('G1', 0.0010, 23), ('S1', 0.0006, 22)):
    fd = [float(D(r, 'Full')['D']) for r in pl if r['light'] == L]
    chk(f'Sec. 4.5 Full median D {L}', st.median(fd), med, 4)
    chk(f'Sec. 4.5 Full D <= 0.01 {L} (of 25)', sum(v <= 0.01 for v in fd), n01)
h23 = next(r for r in pl if r['case'] == 'h023' and r['light'] == 'S1')
chk('Sec. 4.5 h023 S1 Full D', float(D(h23, 'Full')['D']), 0.7423, 4)
chk('Sec. 4.5 S1 mean D of Full without h023', st.mean(float(D(r, 'Full')['D']) for r in pl if r['light'] == 'S1' and r['case'] != 'h023'), 0.0046, 4)
chk('A.5 h023 S1 smallest S among sight-clear configurations (of 81)', round(81 * float(h23['min_S_clear'])), 51)
chk('A.5 smallest S among sight-clear configurations is zero elsewhere', sum(float(r['min_S_clear']) == 0 for r in pl), 49)
h20 = next(r for r in pl if r['case'] == 'h020' and r['light'] == 'G1')
chk('Sec. 4.5 h020 G1 Full = Oracle, D', (h20['pick_Full'] == h20['pick_Oracle'], round(float(D(h20, 'Full')['D']), 4)), (True, 0.0499))
chk('A.5 tie-break by joint distance: changed selections (of 50)', sum(r['pick_Full'] != r['pick_Full_qtie'] for r in pl), 20)
chk('A.5 tie-break by joint distance: success G1 / S1', [sum(r['ok_Full_qtie'] == 'True' for r in pl if r['light'] == L) for L in ('G1', 'S1')], [24, 24])
h0 = next(r for r in pl if r['case'] == 'h000' and r['light'] == 'G1')
chk('Fig. 7(b) h000 G1 Pose V, D (original evaluation)', [round(float(D(h0, 'Pose')[k]), 4) for k in ('V', 'D')], [0.5232, 0.9843])
chk('Fig. 7(b) h000 G1 Full V (original evaluation)', round(float(D(h0, 'Full')['V']), 4), 0.9999)
fig7 = json.loads((REPO / 'data/exp4/fig7_h023_s1_capture/fig8_metrics.json').read_text())['branches']
chk('Fig. 7(b) h023 S1 capture: Full (br2) V, D', [round(fig7['b2']['V_remeasure'], 4), round(fig7['b2']['D_remeasure'], 4)], [1.0, 0.7486])
chk('Fig. 7(b) h023 S1 capture: Oracle (br4) V, D', [round(fig7['b4']['V_remeasure'], 4), round(fig7['b4']['D_remeasure'], 4)], [1.0, 0.7439])

# ------------------------------------------------------------------ Sec. 4.3, Fig. 5 (R_vis)
rv = json.loads(res('exp4', 'exp4_rvis_summary.json').read_text())
chk('Sec. 4.3 directions / combinations', [rv['n_directions'], rv['n_combinations']], [324, 8100])
chk('Sec. 4.3 mean R_vis min / max', [round(rv['mean_R_vis_by_direction']['min'], 3), rv['mean_R_vis_by_direction']['max']], [0.907, 1.0])
chk('Sec. 4.3 overall mean R_vis', rv['mean_R_vis_by_direction']['overall_mean'], 0.977, 3)
chk('Sec. 4.3 combinations with R_vis < 1', rv['combinations_R_vis_below_1']['n'], 580)
chk('Sec. 4.3 ... fraction (%)', 100 * rv['combinations_R_vis_below_1']['frac'], 7.2, 1)
chk('Sec. 4.3 share of the four leading placements (%)', 100 * rv['combinations_R_vis_below_1']['top4_share'], 94, 0)
chk('Sec. 4.3 mean R_vis at 5 / 30 / 40 deg', [round(rv['mean_R_vis_by_elevation'][k], 3) for k in ('5', '30', '40')], [0.934, 0.988, 0.998])
az = rv['az_labels_with_mean_R_vis_below_1']
chk('Sec. 4.3 below unity for every azimuth at 5 deg', len(az['5']), 36)
chk('Sec. 4.3 at 20-30 deg only between labels 25 and 215', [min(min(az[k]) for k in ('20', '25', '30')), max(max(az[k]) for k in ('20', '25', '30'))], [25, 215])
chk('Sec. 4.3 G1 / S1: minimum-S sets all sight-clear', rv['rendered_lights_min_S_set_with_obstructed_member'], {'G1': 0, 'S1': 0})
chk('Sec. 4.3 h014: single obstructed minimiser (az, el, min S, clear min S)',
    [(r['case'], r['az_label'], r['el'], r['min_S'], r['min_S_clear']) for r in rv['single_minimiser_obstructed']],
    [('h014', 265, 50, 12, 17), ('h014', 275, 50, 21, 34), ('h014', 275, 60, 21, 38)])
chk('A.5 Shadow differs from Full (fixed order)', rv['shadow_vs_full_fixed_order_differ'], 12)
chk('A.5 Shadow with joint-distance tie-break obstructed', rv['shadow_joint_distance_tiebreak_obstructed'], 55)
t4 = rv['table4_example']
chk('Sec. 4.3 h004 325/5: configurations with S = 0 / obstructed', [t4['n_min'], t4['n_min_obstructed']], [4, 2])
chk('A.5 h004 325/5 picks Pose / Occ / Shadow / Full', [t4['Pose'], t4['Occ'], t4['Shadow'], t4['Full']], [2, 0, 2, 3])

w = max(len(r[0]) for r in rows)
for item, want, got, status in rows:
    print(f'{item:{w}}  {status:7}  paper {want}' + ('' if status == 'match' else f'  | package {got}'))
n = len(rows)
print(f'\n{n} values: {n - bad - approx} match, {approx} approx (bootstrap interval end points), {bad} differ')
print('matches the manuscript' + (f' ({approx} bootstrap intervals approximate)' if approx else '') if not bad else 'DIFFERENCES FOUND')
sys.exit(1 if bad else 0)
