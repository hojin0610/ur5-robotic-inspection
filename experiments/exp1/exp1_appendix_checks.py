"""Experiment 1 - numbers of Sec. 4.1, Fig. 2, Table A4 and Appendix A.3 recomputed from the archived run.

Inputs (all in the package):
  data/exp1/runs/<run>/results/result.json      original three-repeat run (per-branch pose errors, noise
                                                 percentiles, darkening counts, fixed-threshold sensitivity)
  data/exp1/runs/<run>/images/                   archived repeat-0 RGB images and masks (hidden / visible)
  results/exp1/exp1_darkening_corrected_c5.json  V and D on R = M0 n M1 (Table A4)
  data/exp1/fig2_br5_capture/.../fig4e_metrics.json   separate br5 capture used for Fig. 2

Checks:
  1. pose deviation of the eight branches (Sec. 4.1), light direction;
  2. Table A4 V and D and the feasibility verdict (V >= 0.99, D <= 0.01);
  3. Fig. 2 pixel counts (occluded / darkened) of the separate capture and of the original run;
  4. App. A.3: (a) fixed tau 0.03 / 0.05 on the four-branch (V >= 0.99) and eight-branch intersections of the
     co-visible regions, from the single archived RGB repeat; (b) darkened pixels of the original adaptive-threshold
     masks inside the four-branch intersection; (c) the 4/3 bound on the repeat-noise percentile and the
     resulting tau bounds; (d) lower bounds of the darkened counts of br2 and br4 on the intersection.

Writes outputs/exp1/results/exp1_appendix_checks.json.
Run: python experiments/exp1/exp1_appendix_checks.py   (numpy + pillow)
"""
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

RUN = next(P.data('exp1', 'runs').iterdir())
IMG = RUN / 'images'
res = json.loads((RUN / 'results' / 'result.json').read_text())
corr = {b['branch_id']: b for b in json.loads(P.results('exp1', 'exp1_darkening_corrected_c5.json').read_text())['branches']}
fig2 = json.loads(next(P.data('exp1', 'fig2_br5_capture').glob('newrun_*/fig4e_metrics.json')).read_text())
LUMW = np.array([0.2126, 0.7152, 0.0722], np.float32)
V_MIN, D_MAX_EXP1 = 0.99, 0.01


def lum(p):
    x = np.asarray(Image.open(p).convert('RGB'), np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) @ LUMW


def mask(p):
    return np.asarray(Image.open(p).convert('L')) > 127


out = {}
# 1. pose deviation and light
br = res['branches']
out['max_camera_deviation'] = dict(position_mm=round(1e3 * max(b['camera_err_to_reference']['position_m'] for b in br), 4),
                                   rotation_deg=round(max(b['camera_err_to_reference']['rotation_deg'] for b in br), 5))
out['light_az_label_el_deg'] = res['light_az_el_deg']

# 2. Table A4
out['table_A4'] = {k: dict(V=v['V'], D=v['D_R_eq6'], feasible=bool(v['V'] >= V_MIN and v['D_R_eq6'] <= D_MAX_EXP1))
                   for k, v in corr.items()}

# 3. Fig. 2
out['fig2'] = dict(reference_px=fig2['m0_px'], occluded_px=fig2['m0_px'] - fig2['overlap_px'], covisible_px=fig2['overlap_px'],
                   darkened_px=fig2['darkened_px'], D=round(fig2['visible_region_darkening_newrun'], 4),
                   original_darkened_px=fig2['ORIGINAL_darkened_px'],
                   original_D=round(corr['br5']['darkening_pixels'] / corr['br5']['common_pixels_R'], 4))

# 4. Appendix A.3 (single archived repeat; adaptive tau cannot be recomputed from one repeat)
B = {}
for i in range(8):
    M0 = mask(IMG / f'br{i}_hidden_mask_0.png'); M1 = mask(IMG / f'br{i}_visible_mask_0.png')
    B[i] = dict(R=M0 & M1, y0=lum(IMG / f'br{i}_hidden_0.png'), y1=lum(IMG / f'br{i}_visible_0.png'),
                V=float((M0 & M1).sum() / M0.sum()), dark=mask(IMG / f'br{i}_darkening_mask.png'))
K = [i for i in range(8) if B[i]['V'] >= V_MIN]
C8 = np.logical_and.reduce([B[i]['R'] for i in range(8)]); CK = np.logical_and.reduce([B[i]['R'] for i in K])


def D_on(region, i, tau):
    reg = region & B[i]['R']
    return float((reg & ((B[i]['y0'] - B[i]['y1']) > tau)).sum() / reg.sum())


fixed = {}
for i in range(8):
    fixed[f'br{i}'] = {f'{name}_tau{t}': round(D_on(reg, i, t), 5) for name, reg in (('R', B[i]['R']), ('C4', CK), ('C8', C8))
                       for t in (0.03, 0.05)}
pass_fixed = {name: sorted(k for k, v in fixed.items() if all(v[f'{name}_tau{t}'] <= D_MAX_EXP1 for t in (0.03, 0.05))
                           and B[int(k[2:])]['V'] >= V_MIN) for name in ('R', 'C4', 'C8')}
by = {b['branch_id']: b for b in br}
adaptive_dark_in_C4 = {f'br{i}': int((B[i]['dark'] & CK).sum()) for i in K}
bounds = {}
for i in K:
    b = by[f'br{i}']; eta = max(b['hidden_noise_p99'], b['visible_noise_p99'])
    n08 = round(b['darkening_threshold_sensitivity']['0.080'] * b['common_pixels'])
    bounds[f'br{i}'] = dict(eta_archived=round(eta, 5), tau_archived=round(b['darkening_threshold_adaptive'], 4),
                            tau_upper_bound=round(max(0.03, 3 * eta * 4 / 3), 4),
                            darkened_at_0p08_on_R=n08, R_px=b['common_pixels'],
                            darkened_lower_bound_on_C4=max(0, n08 - (b["common_pixels"] - int(CK.sum()))))
out['appendix_A3'] = dict(K_pass=[f'br{i}' for i in K], C4_px=int(CK.sum()), C8_px=int(C8.sum()),
                          V_from_masks_max_absdiff=round(max(abs(B[i]['V'] - corr[f'br{i}']['V']) for i in range(8)), 5),
                          fixed_tau=fixed, pass_both_fixed_tau=pass_fixed, adaptive_darkened_px_in_C4=adaptive_dark_in_C4,
                          repeat_noise_bound=bounds)

dst = P.workdir('exp1') / 'results' / 'exp1_appendix_checks.json'
dst.write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps({k: v for k, v in out.items() if k != 'appendix_A3'}, indent=1))
a = out['appendix_A3']
print('A.3: K_pass', a['K_pass'], '| C4', a['C4_px'], 'px, C8', a['C8_px'], 'px | pass at fixed 0.03 and 0.05:', a['pass_both_fixed_tau'])
print('     adaptive darkened px in C4:', a['adaptive_darkened_px_in_C4'])
for k, v in a['repeat_noise_bound'].items():
    print(f'     {k}: tau <= {v["tau_upper_bound"]}, darkened on C4 >= {v["darkened_lower_bound_on_C4"]}')
print('wrote', dst)
