"""Rebuild the rendering / threshold / region sensitivity table of Experiment 4 (paper Table A9).

Selections are the mesh-based picks of the primary analysis (Pose, Occ, Shadow, Full, Oracle per placement and
light), read from exp4_mesh_placement_light.csv (experiments/exp4/exp4_mesh_selection.py; the archived copy in
results/exp4/ is used when that script has not been re-run). They are held fixed across the columns.

Column "Original": success (V >= 0.99 and D <= 0.05, measurable) in the original rendering
(results/exp4/exp4_mesh_candidates.csv).
Columns "Repeat rendering, region R": the same picks re-scored with one repeat rendering
(data/t9_observations.csv: adaptive tau, tau = 0.03, tau = 0.05; R = M0 n M1). Oracle = best eligible branch
under the same scoring.
Column "Region C": common region C of the eligible, measurable branches with V >= 0.99 (K_pass, |C| >= 500 px).
The per-branch D on C needs the pixel arrays of the repeat rendering (not distributed); data/t9_covis_corrected.json
records that all 258 K_pass observations have the same classification on C as on R (no flips) and gives the C
success counts of the frozen picks. A pick outside K_pass has V < 0.99 or no measurable D and fails on both regions,
so the C count of any pick equals its R-adaptive count; the script checks this against the frozen-pick counts.

Also checked: the repeat rendering reproduces all 400 visibility classes and measurability statuses, and the G1/S1
configurations whose class changes at D = 0.05 between the renders.

Run: python supplementary/threshold_sensitivity/table_A9.py   (standard library only)
"""
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTROOT = Path(os.environ.get('UR5I_OUTPUT_DIR', str(REPO / 'outputs')))
V_PASS, D_MAX, FLOOR = 0.99, 0.05, 500


def upstream(name):
    p = OUTROOT / 'exp4' / 'results' / name
    return p if p.exists() else REPO / 'results' / 'exp4' / name


cand = {(r['case'], r['light'], int(r['b'])): r for r in csv.DictReader(open(upstream('exp4_mesh_candidates.csv')))}
picks = {(r['case'], r['light']): r for r in csv.DictReader(open(upstream('exp4_mesh_placement_light.csv')))}
obs = {(r['case'], r['light'], int(r['b'])): r for r in csv.DictReader(open(HERE / 'data/t9_observations.csv'))}
cov = json.loads((HERE / 'data/t9_covis_corrected.json').read_text())
inv = cov['kpass_reference_invariants']
frozen_C = cov['table9_frozen_picks']['C_strict']


def ok_orig(k):
    r = cand[k]
    return r['measurable'] == 'True' and float(r['V']) >= V_PASS and float(r['D']) <= D_MAX


def ok_rep(k, col):
    r = obs[k]
    if r['status'] != 'ok' or int(r['overlap_px']) < FLOOR or r[col] in ('', 'None'):
        return False
    return float(r['V']) >= V_PASS and float(r[col]) <= D_MAX


rules = ['Pose', 'Occ', 'Shadow', 'Full', 'Oracle']
cols = ['original', 'R_adaptive', 'R_tau_0.03', 'R_tau_0.05', 'C_adaptive']
table = {}
for L in ('G1', 'S1'):
    keys = sorted(k for k in picks if k[1] == L)
    col = {'original': {m: sum(ok_orig((c, L, int(picks[(c, L)][f'pick_{m}']))) for c, _ in keys) for m in rules}}
    for name, key in (('R_adaptive', 'D_adapt_R'), ('R_tau_0.03', 'D_fix03_R'), ('R_tau_0.05', 'D_fix05_R')):
        col[name] = {m: sum(ok_rep((c, L, int(picks[(c, L)][f'pick_{m}'])), key) for c, _ in keys) for m in rules if m != 'Oracle'}
        col[name]['Oracle'] = sum(any(ok_rep((c, L, b), key) for b in range(8) if cand[(c, L, b)]['eligible'] == 'True')
                                  for c, _ in keys)
    col['C_adaptive'] = dict(col['R_adaptive'])           # K_pass invariance (see docstring)
    table[L] = col

# consistency of the C column with the archived frozen-pick C counts (capsule Occ picks of the archived evaluation)
assert inv['flips'] == 0 and inv['succ_R'] == inv['succ_C'], inv
for L in ('G1', 'S1'):
    for m in ('pose', 'shadow', 'full'):
        assert frozen_C[L][m]['success'] == table[L]['C_adaptive'][m.capitalize()], (L, m)

print(f"{'rule':8}" + ''.join(f'{c:>14}' for c in cols))
for m in rules:
    print(f'{m:8}' + ''.join(f"{str(table['G1'][c][m]) + '/' + str(table['S1'][c][m]):>14}" for c in cols))

# repeat-render agreement and threshold crossings
status_diff = sum((obs[k]['status'] == 'ok') != (cand[k]['measurable'] == 'True') for k in obs)
vis_diff = sum((float(obs[k]['V']) >= V_PASS) != (float(cand[k]['V']) >= V_PASS) for k in obs)
cross = sorted(f'{k[0]}/{k[1]}/br{k[2]}: {float(cand[k]["D"]):.4f} -> {float(obs[k]["D_adapt_R"]):.4f}' for k in obs
               if obs[k]['status'] == 'ok' and cand[k]['measurable'] == 'True' and float(obs[k]['V']) >= V_PASS
               and (float(obs[k]['D_adapt_R']) <= D_MAX) != (float(cand[k]['D']) <= D_MAX))
print(f'repeat render: measurability differs {status_diff}/400, visibility class differs {vis_diff}/400')
print('class changes at D = 0.05 between renders (V >= 0.99):', cross)
print(f"K_pass reference observations on C: {inv['n_obs']}, passing on R {inv['succ_R']}, on C {inv['succ_C']}, flips {inv['flips']}")

paper = {  # Table A9 of the final manuscript (G1/S1); the Shadow, Full and Oracle rows are given as one row
    'Pose': ['9/9'] * 5, 'Occ': ['15/12', '14/12', '14/12', '15/12', '14/12'],
    'Shadow': ['25/24', '24/24', '24/24', '25/24', '24/24'], 'Full': ['25/24', '24/24', '24/24', '25/24', '24/24'],
    'Oracle': ['25/24', '24/24', '24/24', '25/24', '24/24']}
bad = 0
for m, row in paper.items():
    for c, want in zip(cols, row):
        got = f"{table['G1'][c][m]}/{table['S1'][c][m]}"
        if got != want:
            bad += 1; print('MISMATCH', m, c, got, 'paper', want)
bad += status_diff + vis_diff + (len(cross) != 2)
out = OUTROOT / 'supplementary' / 'table_A9.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dict(table=table, repeat_status_diff=status_diff, repeat_visibility_diff=vis_diff,
                               threshold_crossings=cross, kpass_invariants=inv), indent=1) + '\n')
print('matches the manuscript table' if not bad else f'{bad} mismatches', '| wrote', out)
sys.exit(1 if bad else 0)
