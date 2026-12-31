"""Rebuild Table 4 of the paper: three configurations at Experiment 4 placement h004 for a distant light with azimuth
label 325 deg and elevation 5 deg (a direction of the illumination sweep of Sec. 4.3, not one of the 50 G1/S1
placement-light combinations).

  data/h004_geometry.csv     O (4 sight rays) and S (81 light rays) of the eight branches (code/geometry_h004.py;
                             also reproduced by experiments/exp4/exp4_rvis_light_sweep.py)
  data/h004_rendered_ABC.csv V and D of the three rendered configurations (code/c5_render_h004.py: Experiment 4
                             engine and settings, two captures of 256 subframes per state, tau = max(0.03, 3 eta))
Selections use the Experiment 4 eligibility and q_start (results/exp4/exp4_mesh_candidates.csv).

Run: python supplementary/additional_renders/h004_light_direction/table_4.py   (standard library only)
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
geo = {int(r['branch_index']): r for r in csv.DictReader(open(HERE / 'data/h004_geometry.csv'))}
ren = {r['role']: r for r in csv.DictReader(open(HERE / 'data/h004_rendered_ABC.csv'))}
cand = {int(r['b']): r for r in csv.DictReader(open(REPO / 'results/exp4/exp4_mesh_candidates.csv'))
        if r['case'] == 'h004' and r['light'] == 'G1'}
E = [b for b in range(8) if cand[b]['eligible'] == 'True']
O = {b: int(geo[b]['O_hits']) for b in E}; S = {b: int(geo[b]['S_hits']) for b in E}
dist = {b: float(cand[b]['dist_start']) for b in E}
picks = {'Pose': min(E, key=lambda b: (dist[b], b)), 'Occ': min(E, key=lambda b: (O[b], b)),
         'Shadow': min(E, key=lambda b: (S[b], b)), 'Full': min([b for b in E if O[b] == 0], key=lambda b: (S[b], b))}
minS = [b for b in E if S[b] == min(S.values())]

print('Table 4  h004, azimuth label 325 deg, elevation 5 deg')
print(f"  {'Config.':8}{'Branch':>7}{'O':>7}{'S':>8}{'V':>9}{'D':>9}")
rows = []
for role in ('A', 'B', 'C'):
    r = ren[role]; b = int(r['branch_index'])
    rows.append((role, f'br{b}', f'{O[b]}/4', f'{S[b]}/81', f"{float(r['V']):.4f}", f"{float(r['D']):.4f}"))
    print(f'  {role:8}{rows[-1][1]:>7}{rows[-1][2]:>7}{rows[-1][3]:>8}{rows[-1][4]:>9}{rows[-1][5]:>9}')
role_of = {int(ren[k]['branch_index']): k for k in ren}
print('  selections:', {k: f'br{v} ({role_of.get(v, "-")})' for k, v in picks.items()})
print(f'  configurations with minimum S ({min(S.values())}/81): {["br%d" % b for b in minS]}, '
      f'{sum(O[b] > 0 for b in minS)} with obstructed sight paths')
c = ren['C']
print(f"  reference mask {c['m0_px']} px; fraction with mean reference luminance <= tau: {float(c['frac_overlap_Y0_le_tau']):.3f}")

paper = [('A', 'br2', '3/4', '0/81', '0.2072', '0.0016'), ('B', 'br0', '0/4', '44/81', '0.9999', '0.4574'),
         ('C', 'br3', '0/4', '0/81', '1.0000', '0.0001')]
want_picks = {'Pose': 'A', 'Shadow': 'A', 'Occ': 'B', 'Full': 'C'}
bad = [x for x, y in zip(rows, paper) if x != y] + [k for k, v in want_picks.items() if role_of.get(picks[k]) != v]
bad += [] if (len(minS) == 4 and sum(O[b] > 0 for b in minS) == 2 and c['m0_px'] == '17738'
              and round(float(c['frac_overlap_Y0_le_tau']), 3) == 0.117) else ['min-S set / reference mask']
print('matches the manuscript (Table 4, Sec. 4.3, App. A.3, A.5)' if not bad else f'MISMATCH {bad}')
sys.exit(1 if bad else 0)
