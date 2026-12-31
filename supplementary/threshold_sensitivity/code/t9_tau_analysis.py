# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t9_tau_analysis.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T9: separate the effect of the adaptive threshold tau on D for Exp4 (Table 9).

Variants of D for each observation (placement, light, branch):
  D_adapt_R    : stored definition. R = M0 & M1, tau = max(0.03, 3 * p99 noise over R)  (c5_render.combine)
  D_fix03_R    : R, fixed tau = 0.03
  D_fix05_R    : R, fixed tau = 0.05
  D_adapt_C    : common region C = intersection of R over the reference branch set of the
                 same placement-light, tau recomputed over C (noise p99 over C)
  D_tauR_C     : common region C, the branch's own adaptive tau from R (Exp1 exp1_sensitivity.csv style)
Reference branch set for C (--common): 'measurable' (status ok) [default] or 'eligible_measurable'.
Then the rule outcomes of Table 9 (Pose / Occ / Shadow / Full picks from c5_finalval2_eval.json,
Oracle recomputed per variant) are re-scored with each D variant: combined = V>=0.99 and D<=0.05.

Input: a folder of per placement-light archives written by t9_render_exp4_pixels.py
  <case>_<light>.npz with keys
    hid_rgb (2,H,W,3) uint8, m0 (H,W) bool, ext_hid int, hid_seg_ok bool,
    b<i>_rgb (2,H,W,3) uint8, b<i>_m1 (H,W) bool, b<i>_ext int, b<i>_seg_ok bool   (i = 0..7)
--fig8-smoke reads instead the PNG/mask set in
  v4/paper/evidence/fig_assets_c5_20261202/E4-H023-S1-B4 (h023 S1 b2, b4 only) and compares with
  the D_remeasure values stored in its fig8_metrics.json. This validates the D code path only.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c5common as C  # noqa: E402

DARKEN_FLOOR, MIN_OVERLAP_PX, MIN_ROBOT_PX, V_PASS, DELTA = 0.03, 500, 200, 0.99, 0.05
LUMW = np.array([0.2126, 0.7152, 0.0722], np.float32)


def lum(rgb):
    """c5_render.lum: sRGB uint8 -> linear luminance, float32."""
    x = np.asarray(rgb, np.float32)[..., :3] / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) @ LUMW


def status(m0, m1, ext_hid, hid_ok, ext_vis, vis_ok):
    """c5_render.combine status logic, unchanged."""
    ov = m0 & m1; opx = int(ov.sum())
    if not (hid_ok and vis_ok):
        return 'bad_seg', ov
    if ext_vis is None or ext_vis < MIN_ROBOT_PX:
        return 'robot_not_in_ext', ov
    if ext_hid != 0:
        return 'stale_toggle', ov
    if opx < MIN_OVERLAP_PX:
        return 'insufficient_overlap', ov
    if int(m1.sum()) > MIN_OVERLAP_PX and opx < 0.8 * int(m1.sum()):
        return 'stale_target_mismatch', ov
    return 'ok', ov


def noise_map(y0s, y1s):
    y0, y1 = y0s.mean(0), y1s.mean(0)
    return np.maximum(np.max(np.abs(y0s - y0), 0), np.max(np.abs(y1s - y1), 0)), y0, y1


def d_on(region, y0, y1, tau):
    n = int(region.sum())
    return float((region & ((y0 - y1) > tau)).sum() / n) if n else None


def observation(m0, y0s, y1s, m1, st_ov):
    st, ov = st_ov
    V = float(ov.sum() / m0.sum()) if m0.any() else None
    out = {'status': st, 'V': V, 'overlap_px': int(ov.sum())}
    if st == 'ok':
        nz, y0, y1 = noise_map(y0s, y1s)
        tau = max(DARKEN_FLOOR, 3 * float(np.percentile(nz[ov], 99)))
        out.update(tau=tau, D_adapt_R=d_on(ov, y0, y1, tau), D_fix03_R=d_on(ov, y0, y1, 0.03), D_fix05_R=d_on(ov, y0, y1, 0.05))
    return out


def fig8_smoke():
    from PIL import Image
    d = C.V4 / 'paper' / 'evidence' / 'fig_assets_c5_20261202' / 'E4-H023-S1-B4'
    met = C.read_json(d / 'fig8_metrics.json')
    def png(n): return np.asarray(Image.open(d / n).convert('RGB'))
    def msk(n): return np.asarray(Image.open(d / n).convert('L')) > 0
    m0 = msk('h023_S1_M0_mask.png'); y0s = np.stack([lum(png(f'h023_S1_norobot_rep{k}.png')) for k in (0, 1)])
    out = {}
    for b, role in (('b2', 'full_b2'), ('b4', 'oracle_b4')):
        y1s = np.stack([lum(png(f'h023_S1_{b}_{role}_wrist_rep{k}.png')) for k in (0, 1)])
        m1 = msk(f'h023_S1_{b}_M1_mask.png')
        ov = m0 & m1
        r = observation(m0, y0s, y1s, m1, ('ok', ov))
        ref = met['branches'][b]
        r.update(ref_D_remeasure=ref['D_remeasure'], ref_V_remeasure=ref['V_remeasure'], ref_tau=ref['tau'], ref_overlap=ref['overlap_px'],
                 abs_diff_D=abs(r['D_adapt_R'] - ref['D_remeasure']), abs_diff_V=abs(r['V'] - ref['V_remeasure']))
        npy = d / f'h023_S1_{b}_mean_Y0_minus_Y1.npy'
        if npy.is_file():
            nz, y0, y1 = noise_map(y0s, y1s)
            r['max_abs_diff_vs_stored_dY_npy'] = float(np.max(np.abs((y0 - y1) - np.load(npy))))
        out[b] = r
    # common region of the two branches (illustration of the D_adapt_C code path only)
    return out


def analyse(npz_dir: Path, common: str):
    ev = C.read_json(C.EXP4 / 'results' / 'c5_finalval2_eval.json')
    cand = {(r['case'], r['light'], int(r['b'])): r for r in csv.DictReader(open(C.E4_CAND, encoding='utf8'))}
    stored = {(r['case_id'], r['condition'], r['branch_index']): r for r in C.read_json(C.E4_RENDER)['results']}
    import t9_store as ST
    rows = []
    for cid, L, _meta in ST.completed_units(npz_dir):   # only units whose npz hash matches their json
        z = np.load(ST.unit_paths(npz_dir, cid, L)[0])
        m0 = z['m0']; y0s = np.stack([lum(x) for x in z['hid_rgb']])
        per = {}
        for i in range(8):
            if f'b{i}_rgb' not in z:
                continue
            m1 = z[f'b{i}_m1']; y1s = np.stack([lum(x) for x in z[f'b{i}_rgb']])
            st = status(m0, m1, int(z['ext_hid']), bool(z['hid_seg_ok']), int(z[f'b{i}_ext']), bool(z[f'b{i}_seg_ok']))
            per[i] = (observation(m0, y0s, y1s, m1, st), st[1], y1s)
        ref = [i for i, (o, _, _) in per.items() if o['status'] == 'ok' and (common == 'measurable' or cand[(cid, L, i)]['eligible'] == 'True')]
        Creg = np.logical_and.reduce([per[i][1] for i in ref]) if ref else np.zeros_like(m0)
        for i, (o, ov, y1s) in per.items():
            r = {'case': cid, 'light': L, 'b': i, **o, 'common_px': int(Creg.sum()), 'n_ref_branches': len(ref)}
            if o['status'] == 'ok' and Creg.any():
                nz, y0, y1 = noise_map(y0s, y1s)
                tauC = max(DARKEN_FLOOR, 3 * float(np.percentile(nz[Creg], 99)))
                r.update(tau_C=tauC, D_adapt_C=d_on(Creg, y0, y1, tauC), D_tauR_C=d_on(Creg, y0, y1, o['tau']))
            s = stored[(cid, L, i)]
            r.update(stored_status=s['status'], stored_V=s['V'], stored_D=s['darkening'], stored_tau=s['tau'])
            rows.append(r)
    # rule outcomes per variant
    variants = ['D_adapt_R', 'D_fix03_R', 'D_fix05_R', 'D_adapt_C', 'D_tauR_C']
    idx = {(r['case'], r['light'], r['b']): r for r in rows}
    outcome = {}
    for v in variants:
        for L in ('G1', 'S1'):
            recs = [r for r in ev['records'] if r.get('cond') == L and 'picks' in r]
            res = {}
            for m in ('pose', 'occ', 'shadow', 'full'):
                ok = 0
                for rec in recs:
                    o = idx.get((rec['case'], L, rec['picks'][m]['branch']))
                    ok += bool(o and o['status'] == 'ok' and o.get(v) is not None and o['V'] >= V_PASS and o[v] <= DELTA)
                res[m] = f'{ok}/{len(recs)}'
            orc = 0
            for rec in recs:
                pool = [idx[(rec['case'], L, i)] for i in range(8) if (rec['case'], L, i) in idx and cand[(rec['case'], L, i)]['eligible'] == 'True'
                        and idx[(rec['case'], L, i)]['status'] == 'ok' and idx[(rec['case'], L, i)].get(v) is not None and idx[(rec['case'], L, i)]['V'] >= V_PASS]
                orc += bool(pool and min(p[v] for p in pool) <= DELTA)
            res['oracle'] = f'{orc}/{len(recs)}'
            outcome[f'{v}:{L}'] = res
    return rows, outcome


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz-dir', type=Path)
    ap.add_argument('--common', choices=['measurable', 'eligible_measurable'], default='measurable')
    ap.add_argument('--fig8-smoke', action='store_true')
    a = ap.parse_args()
    out = C.OUT_ROOT / 't9'
    if a.fig8_smoke:
        r = fig8_smoke(); C.write_json(out / 't9_fig8_smoke.json', {'host': C.host_info(), 'result': r}); print(r); return
    rows, outcome = analyse(a.npz_dir, a.common)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out / 't9_observations.csv', 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if r['status'] == 'ok' and r['stored_D'] is not None]
    C.write_json(out / 't9_summary.json', {
        'host': C.host_info(), 'npz_dir': str(a.npz_dir), 'common': a.common, 'n_obs': len(rows),
        'status_agreement_with_stored': sum(r['status'] == r['stored_status'] for r in rows),
        'rerender_vs_stored_absdiff_D': C.summarise([abs(r['D_adapt_R'] - r['stored_D']) for r in ok]) if ok else None,
        'outcomes': outcome})
    print(outcome)


if __name__ == '__main__':
    main()
