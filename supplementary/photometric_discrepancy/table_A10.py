"""Collect the checks of the configurations with V >= 0.99, S = 0 and D > 0.05 (paper Table A10 and Appendix A.6).

Dense light-ray grids and segment-mesh clearance: data/points_<case>_<N>x<N>.csv (code/t15g_dense_grids.py).
Pixel attribution of the darkened pixels (top face vs side, inside the predicted shadow):
data/pilot_rerun_h020_G1/T15_pilot_analysis.json (code/t15p_analyze.py; h020 G1 only). The same capture gives the
positive control br3 (darkened top-face pixels inside the predicted shadow) and the threshold dependence of the
br6 darkened fraction quoted in Appendix A.6.

Run: python supplementary/photometric_discrepancy/table_A10.py   (standard library only)
"""
import csv
import json
import sys
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTROOT = Path(os.environ.get('UR5I_OUTPUT_DIR', str(REPO / 'outputs')))
out = {}
for case in ('h020_G1_b6', 'h022_S1_b3', 'h022_S1_b4'):
    rows = list(csv.DictReader(open(HERE / f'data/points_{case}_65x65.csv')))
    s = sorted({float(r['s_m_along_c00_c10']) for r in rows}); t = sorted({float(r['t_m_along_c00_c01']) for r in rows})
    half_diag = 0.5 * ((s[1] - s[0]) ** 2 + (t[1] - t[0]) ** 2) ** 0.5
    out[case] = dict(rays=len(rows), blocked=sum(int(r['blocked']) for r in rows),
                     min_clearance_mm=round(1000 * min(float(r['clearance_m']) for r in rows), 1),
                     nearest_link=min(rows, key=lambda r: float(r['clearance_m']))['clearance_link'],
                     half_cell_diagonal_mm=round(1000 * half_diag, 2))
pilot = json.loads((HERE / 'data/pilot_rerun_h020_G1/T15_pilot_analysis.json').read_text())['A']
d6 = pilot['dark_location']['6']; reg6 = pilot['registration']['6']
out['h020_G1_b6'].update(dark_px=d6['dark_px'], dark_top_px=d6['dark_top_px'],
                         dark_side_px=d6['dark_side_px'], dark_in_predicted_shadow_px=d6['dark_in_geom_shadow_px'],
                         projected_mask_iou=reg6['iou'])
d3 = pilot['dark_location']['3']; m6 = pilot['image_metrics']['6']
out['h020_G1_b3_positive_control'] = dict(dark_top_px=d3['dark_top_px'], dark_top_in_predicted_shadow_px=d3['dark_in_geom_shadow_px'])
out['h020_G1_b6_threshold_dependence'] = dict(D_tau_first2reps=round(m6['D_first2reps'], 3), tau_first2reps=m6['tau_first2reps'],
                                              D_tau_4reps=round(m6['darkening'], 3), tau_4reps=round(m6['tau'], 4))
for k, v in out.items():
    print(k, v)
dst = OUTROOT / 'supplementary/table_A10.json'
dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text(json.dumps(out, indent=1) + '\n')
print('wrote', dst)
paper = {('h020_G1_b6', 'blocked'): 0, ('h022_S1_b3', 'blocked'): 0, ('h022_S1_b4', 'blocked'): 0,
         ('h020_G1_b6', 'min_clearance_mm'): 75.3, ('h022_S1_b3', 'min_clearance_mm'): 22.2, ('h022_S1_b4', 'min_clearance_mm'): 41.4,
         ('h020_G1_b6', 'half_cell_diagonal_mm'): 1.13, ('h020_G1_b6', 'dark_top_px'): 5255, ('h020_G1_b6', 'dark_px'): 5570,
         ('h020_G1_b6', 'dark_side_px'): 315, ('h020_G1_b6', 'dark_in_predicted_shadow_px'): 0,
         ('h020_G1_b3_positive_control', 'dark_top_px'): 29766, ('h020_G1_b3_positive_control', 'dark_top_in_predicted_shadow_px'): 29766,
         ('h020_G1_b6_threshold_dependence', 'D_tau_first2reps'): 0.274, ('h020_G1_b6_threshold_dependence', 'D_tau_4reps'): 0.18,
         ('h020_G1_b6_threshold_dependence', 'tau_4reps'): 0.0355}
bad = [(k, out[k[0]][k[1]], v) for k, v in paper.items() if out[k[0]][k[1]] != v]
for b in bad:
    print('MISMATCH', b)
print('matches the manuscript values available in this archive (Table A10, App. A.6)' if not bad else f'{len(bad)} mismatches')
print('NOTE: the h022 br3/br4 pixel counts (13,079/13,122; 10,404/10,432) and the projected-mask IoU 0.99969 of the manuscript\n'
      '      are not in this archive; the h020 capture distributed here registers with IoU 1.0 (see README).')
sys.exit(1 if bad else 0)
