# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t9_covis_corrected.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T9 co-visibility CORRECTION (review §1). Common-region D is measurable for a candidate
ONLY IF it truly sees ALL of C: |R_i ∩ C| == |C| (R_i ⊇ C) AND |C|>=500 AND status ok. Occluded
pixels (C \\ R_i) are NEVER counted in darkening. K_pass reference set + original-R primary results
unchanged. Reuses stored NPZ (no re-render). Also auxiliary 0.95/0.99 co-visibility thresholds
(still never counting occluded pixels; per-candidate region differs -> reported separately).
Run: $ISAAC_SIM/python.sh t9_covis_corrected.py --npz-dir $C5_OUT/isaac/t9_full
"""
import argparse, csv, json, statistics, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c5common as C
import t9_tau_analysis as TA
import t9_store as ST
FLOOR, V_PASS, DELTA, FLOOR_TAU = 500, 0.99, 0.05, 0.03
CONDS, METHODS = ['G1', 'S1'], ['pose', 'occ', 'shadow', 'full']
ap = argparse.ArgumentParser(); ap.add_argument('--npz-dir', type=Path, required=True); a = ap.parse_args()
cand = {(r['case'], r['light'], int(r['b'])): r for r in csv.DictReader(open(C.E4_CAND, encoding='utf8'))}
ev = C.read_json(C.EXP4 / 'results' / 'c5_finalval2_eval.json')

def dC(region, y0, y1, tau):
    n = int(region.sum()); return (float((region & ((y0 - y1) > tau)).sum() / n) if n else None)

units = {}
for cid, L, _m in ST.completed_units(a.npz_dir):
    z = np.load(ST.unit_paths(a.npz_dir, cid, L)[0])
    m0 = z['m0']; y0s = np.stack([TA.lum(x) for x in z['hid_rgb']]); m0px = int(m0.sum())
    br = {}
    for i in range(8):
        if f'b{i}_rgb' not in z: continue
        m1 = z[f'b{i}_m1']; y1s = np.stack([TA.lum(x) for x in z[f'b{i}_rgb']])
        st, ov = TA.status(m0, m1, int(z['ext_hid']), bool(z['hid_seg_ok']), int(z[f'b{i}_ext']), bool(z[f'b{i}_seg_ok']))
        rec = {'status': st, 'R': ov, 'Rpx': int(ov.sum()), 'V': (float(ov.sum()/m0px) if m0px else None)}
        if st == 'ok':
            nz, y0, y1 = TA.noise_map(y0s, y1s); rec.update(y0=y0, y1=y1, nz=nz,
                tau=max(FLOOR_TAU, 3*float(np.percentile(nz[ov], 99))),
                D_adapt_R=dC(ov, y0, y1, max(FLOOR_TAU, 3*float(np.percentile(nz[ov], 99)))))
        el = cand.get((cid, L, i), {}).get('eligible') == 'True'
        rec['eligible'] = el
        rec['K_pass'] = el and st == 'ok' and rec['V'] is not None and rec['V'] >= V_PASS
        br[i] = rec
    # K_pass common region
    ref = [i for i, r in br.items() if r.get('K_pass')]
    Creg = np.logical_and.reduce([br[i]['R'] for i in ref]) if ref else np.zeros_like(m0)
    units[(cid, L)] = {'m0px': m0px, 'br': br, 'ref': ref, 'C': Creg, 'Cpx': int(Creg.sum())}

def covis(r, C_):
    cp = int(C_.sum())
    return (float((r['R'] & C_).sum()/cp) if cp else 0.0)

def strict_measurable(r, u):
    if r['status'] != 'ok' or u['Cpx'] < FLOOR: return False
    return int((r['R'] & u['C']).sum()) == u['Cpx']   # R_i superset of C

def D_on_C(r, u, tau_mode):
    # darkening over C, but only pixels the candidate sees (strict => whole C). never count occluded px.
    reg = (r['R'] & u['C'])
    if reg.sum() == 0: return None
    if tau_mode == 'adapt_C':
        tau = max(FLOOR_TAU, 3*float(np.percentile(r['nz'][reg], 99)))
    else:  # keep branch R tau
        tau = r['tau']
    return dC(reg, r['y0'], r['y1'], tau)

# ---- Table 9 frozen picks: strict co-visibility gate ----
def table9(variant):  # variant in {'R','C_strict','C_aux095','C_aux099'}
    out = {}
    for L in CONDS:
        recs = [rc for rc in ev['records'] if rc.get('cond') == L and 'picks' in rc]
        res = {}
        for m in METHODS:
            succ = meas = 0
            for rc in recs:
                u = units.get((rc['case'], L)); bi = rc['picks'][m]['branch']
                r = u['br'].get(bi) if u else None
                if not r: continue
                if variant == 'R':
                    ok = r['status'] == 'ok' and r.get('D_adapt_R') is not None and r['Rpx'] >= FLOOR
                    D = r.get('D_adapt_R')
                elif variant == 'C_strict':
                    ok = strict_measurable(r, u); D = (D_on_C(r, u, 'adapt_C') if ok else None)
                else:  # auxiliary co-visibility thresholds (occluded px still excluded)
                    thr = 0.95 if variant == 'C_aux095' else 0.99
                    cv = covis(r, u['C'])
                    ok = r['status'] == 'ok' and u['Cpx'] >= FLOOR and cv >= thr
                    D = (D_on_C(r, u, 'adapt_C') if ok else None)
                if ok and D is not None:
                    meas += 1; succ += bool(r['V'] >= V_PASS and D <= DELTA)
            res[m] = {'success': succ, 'measurable': meas, 'n_total': len(recs)}
        out[L] = res
    return out

# ---- K_pass reference-set invariants (258 obs, R vs C strict, success 120->120, flip 0) ----
kp_rows = []
for (cid, L), u in units.items():
    for i in u['ref']:   # K_pass branches: R_i ⊇ C by construction
        r = u['br'][i]
        DR = r.get('D_adapt_R'); DC = D_on_C(r, u, 'adapt_C')
        kp_rows.append({'case': cid, 'light': L, 'b': i, 'V': r['V'], 'D_R': DR, 'D_C': DC,
                        'succ_R': bool(r['V'] >= V_PASS and DR is not None and DR <= DELTA),
                        'succ_C': bool(r['V'] >= V_PASS and DC is not None and DC <= DELTA),
                        'covis': round(covis(r, u['C']), 4)})
kp = {'n_obs': len(kp_rows), 'succ_R': sum(x['succ_R'] for x in kp_rows), 'succ_C': sum(x['succ_C'] for x in kp_rows),
      'flips': sum(1 for x in kp_rows if x['succ_R'] != x['succ_C']),
      'all_covis_eq_1': all(abs(x['covis'] - 1.0) < 1e-6 for x in kp_rows)}

t9 = {'R': table9('R'), 'C_strict': table9('C_strict'), 'C_aux095': table9('C_aux095'), 'C_aux099': table9('C_aux099')}
# per-unit C and ref for transparency
unit_rows = [{'case': cid, 'light': L, 'm0px': u['m0px'], 'Cpx': u['Cpx'], 'ref_Kpass': '|'.join(map(str, u['ref'])),
              'C_ge_500': u['Cpx'] >= FLOOR} for (cid, L), u in units.items()]

out = {'scope': 'T9 co-visibility corrected: common-region D measurable iff R_i superset of C (|R_i∩C|=|C|) and |C|>=500; occluded px never counted; K_pass primary; no re-render',
       'host': C.host_info(), 'floor_px': FLOOR,
       'measurable_definition': '|R_i ∩ C| == |C| AND |C|>=500 AND status ok',
       'kpass_reference_invariants': kp,
       'table9_frozen_picks': t9,
       'stored_reference_combined': {L: {m: ev['summary'][m][L]['combined'] for m in METHODS} for L in CONDS},
       'note': 'auxiliary C_aux095/099 use per-candidate visible region (R_i∩C) with covis>=thr; occluded px excluded; distinct from strict same-region comparison'}
d = C.OUT_ROOT / 't9'; C.write_json(d / 't9_covis_corrected.json', out)
with open(d / 't9_covis_per_unit.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(unit_rows[0])); w.writeheader(); w.writerows(unit_rows)
print('K_pass ref invariants:', kp)
for v in ('R', 'C_strict', 'C_aux095', 'C_aux099'):
    print(f'--- {v}')
    for L in CONDS:
        print('   ', L, {m: f"{t9[v][L][m]['success']}/{t9[v][L][m]['n_total']}(meas {t9[v][L][m]['measurable']})" for m in METHODS})
print('wrote t9_covis_corrected.json')
