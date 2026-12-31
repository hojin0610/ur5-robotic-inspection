# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t9_kpass_matched.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T9 FINAL: K_pass-primary common-region sensitivity with MATCHED-SAMPLE (paired) region analysis.
Reads the 50 preserved NPZ (no re-render). Does NOT overwrite existing T9 outputs.

Groups (reference branch set for the common co-visible region C = intersection of R=M0&M1 over the set):
  K_pass  = eligible AND V>=0.99 AND D measurable on original R   (PRIMARY, user-approved)
  K_elig  = eligible AND status ok                                (auxiliary)
  K_meas  = status ok                                             (auxiliary)
Common-region 500px floor applied. Effects separated on IDENTICAL observations (paired):
  (1) threshold change (same R), (2) sample-exclusion by common-region definition,
  (3) real region change on the same matched sample, (4) measurement-range reduction (D not measurable),
  (5) actual success-classification changes. not-measurable != shadow failure.
Frozen selection picks + branch-index tie-break preserved (from c5_finalval2_eval.json).
Run: $ISAAC_SIM/python.sh t9_kpass_matched.py --npz-dir $C5_OUT/isaac/t9_full
"""
import argparse, csv, json, statistics, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c5common as C
import t9_tau_analysis as TA
import t9_store as ST

FLOOR, V_PASS, DELTA, DARKEN_FLOOR = 500, 0.99, 0.05, 0.03
CONDS, METHODS = ['G1', 'S1'], ['pose', 'occ', 'shadow', 'full']
EXPECTED_UNITS, EXPECTED_BRANCHES = 50, 400

ap = argparse.ArgumentParser(); ap.add_argument('--npz-dir', type=Path, required=True); a = ap.parse_args()
cand = {(r['case'], r['light'], int(r['b'])): r for r in csv.DictReader(open(C.E4_CAND, encoding='utf8'))}
ev = C.read_json(C.EXP4 / 'results' / 'c5_finalval2_eval.json')
stored = {(r['case_id'], r['condition'], r['branch_index']): r for r in C.read_json(C.E4_RENDER)['results']}

def dC(region, y0, y1, tau):
    n = int(region.sum()); return float((region & ((y0 - y1) > tau)).sum() / n) if n else None

# ---- load every unit, compute per-branch R observation + masks ----
units = {}                 # (cid,L) -> dict(branch -> {...}, m0px)
branch_ids = set()
for cid, L, _m in ST.completed_units(a.npz_dir):
    z = np.load(ST.unit_paths(a.npz_dir, cid, L)[0])
    m0 = z['m0']; y0s = np.stack([TA.lum(x) for x in z['hid_rgb']]); m0px = int(m0.sum())
    br = {}
    for i in range(8):
        if f'b{i}_rgb' not in z:
            continue
        branch_ids.add((cid, L, i))
        m1 = z[f'b{i}_m1']; y1s = np.stack([TA.lum(x) for x in z[f'b{i}_rgb']])
        st, ov = TA.status(m0, m1, int(z['ext_hid']), bool(z['hid_seg_ok']), int(z[f'b{i}_ext']), bool(z[f'b{i}_seg_ok']))
        rec = {'status': st, 'R': ov, 'Rpx': int(ov.sum()), 'V': (float(ov.sum() / m0px) if m0px else None)}
        if st == 'ok':
            nz, y0, y1 = TA.noise_map(y0s, y1s)
            tau = max(DARKEN_FLOOR, 3 * float(np.percentile(nz[ov], 99)))
            rec.update(tau=tau, y0=y0, y1=y1, nz=nz,
                       D_adapt_R=dC(ov, y0, y1, tau), D_fix03_R=dC(ov, y0, y1, 0.03), D_fix05_R=dC(ov, y0, y1, 0.05))
        el = cand.get((cid, L, i), {}).get('eligible') == 'True'
        rec['eligible'] = el
        rec['K_meas'] = st == 'ok'
        rec['K_elig'] = el and st == 'ok'
        rec['K_pass'] = el and st == 'ok' and rec['V'] is not None and rec['V'] >= V_PASS
        br[i] = rec
    units[(cid, L)] = {'m0px': m0px, 'br': br}

# ---- per group: common region C over reference set, 500 floor; per-branch D on C ----
GROUPS = ['K_pass', 'K_elig', 'K_meas']
for (cid, L), u in units.items():
    br = u['br']
    for g in GROUPS:
        ref = [i for i, r in br.items() if r.get(g)]
        Creg = np.logical_and.reduce([br[i]['R'] for i in ref]) if ref else np.zeros((1,), bool)
        cpx = int(Creg.sum()); meas = cpx >= FLOOR
        u.setdefault('groups', {})[g] = {'ref': ref, 'Cpx': cpx, 'C_measurable': meas, 'C_over_M0': (cpx / u['m0px'] if u['m0px'] else None)}
        for i, r in br.items():
            if r['status'] != 'ok':
                continue
            covis = float((r['R'] & Creg).sum() / cpx) if cpx else 0.0
            key = {}
            if meas:
                nzc = r['nz']; tauC = max(DARKEN_FLOOR, 3 * float(np.percentile(nzc[Creg], 99)))
                key = {'D_adapt_C': dC(Creg, r['y0'], r['y1'], tauC), 'D_tauR_C': dC(Creg, r['y0'], r['y1'], r['tau']),
                       'tauC': tauC, 'co_visibility': round(covis, 4), 'C_measurable': True}
            else:
                key = {'D_adapt_C': None, 'D_tauR_C': None, 'co_visibility': round(covis, 4), 'C_measurable': False}
            r.setdefault('byC', {})[g] = key

# ---- set verification ----
have_units = set(units); exp_units = {(c['case_id'], L) for c in C.read_json(C.E4_CASES)['cases'] for L in CONDS}
dup = len(branch_ids) != sum(len(u['br']) for u in units.values())  # false if no dup
setcheck = {'n_units': len(have_units), 'expected_units': EXPECTED_UNITS, 'units_match': have_units == exp_units,
            'missing_units': sorted(map(list, exp_units - have_units)),
            'n_branch_ids': len(branch_ids), 'expected_branches': EXPECTED_BRANCHES, 'branches_match': len(branch_ids) == EXPECTED_BRANCHES,
            'n_status_ok': sum(1 for u in units.values() for r in u['br'].values() if r['status'] == 'ok'),
            'n_not_measurable_R': sum(1 for u in units.values() for r in u['br'].values() if r['status'] != 'ok')}

# ---- matched-sample effects per group ----
def succ(V, D): return V is not None and V >= V_PASS and D is not None and D <= DELTA
def grp_rows(g):
    rows = []
    for (cid, L), u in units.items():
        gm = u['groups'][g]
        for i, r in u['br'].items():
            if not r.get(g):      # only branches IN the group
                continue
            c = r.get('byC', {}).get(g, {})
            rows.append({'case': cid, 'light': L, 'b': i, 'V': r['V'], 'Rpx': r['Rpx'],
                         'D_adapt_R': r.get('D_adapt_R'), 'D_fix03_R': r.get('D_fix03_R'), 'D_fix05_R': r.get('D_fix05_R'),
                         'C_measurable': c.get('C_measurable', False), 'co_visibility': c.get('co_visibility'),
                         'D_adapt_C': c.get('D_adapt_C'), 'D_tauR_C': c.get('D_tauR_C'), 'Cpx': gm['Cpx']})
    return rows

effects = {}
for g in GROUPS:
    rows = grp_rows(g)
    R_meas = [r for r in rows if r['D_adapt_R'] is not None]                       # measurable on R (all, since in-group ok)
    C_meas = [r for r in rows if r['C_measurable'] and r['D_adapt_C'] is not None]  # measurable on common C
    matched = [r for r in rows if r['D_adapt_R'] is not None and r['C_measurable'] and r['D_adapt_C'] is not None]
    excluded = [r for r in R_meas if not (r['C_measurable'] and r['D_adapt_C'] is not None)]  # R-meas but not C-meas
    def mean(xs): return round(statistics.mean(xs), 5) if xs else None
    # (1) threshold on R
    thr = {k: {'n': len(R_meas), 'success': sum(1 for r in R_meas if succ(r['V'], r[k])), 'mean_D': mean([r[k] for r in R_meas])}
           for k in ('D_adapt_R', 'D_fix03_R', 'D_fix05_R')}
    # (3) region on MATCHED sample (same branches, R vs C)
    reg_matched = {'n_matched': len(matched),
                   'R_adapt': {'success': sum(1 for r in matched if succ(r['V'], r['D_adapt_R'])), 'mean_D': mean([r['D_adapt_R'] for r in matched])},
                   'C_adapt': {'success': sum(1 for r in matched if succ(r['V'], r['D_adapt_C'])), 'mean_D': mean([r['D_adapt_C'] for r in matched])},
                   'mean_abs_delta_D': mean([abs(r['D_adapt_C'] - r['D_adapt_R']) for r in matched])}
    # (5) classification flips on matched
    flips = [{'case': r['case'], 'light': r['light'], 'b': r['b'], 'V': round(r['V'], 4), 'D_R': round(r['D_adapt_R'], 4), 'D_C': round(r['D_adapt_C'], 4)}
             for r in matched if succ(r['V'], r['D_adapt_R']) != succ(r['V'], r['D_adapt_C'])]
    # D_tauR_C vs D_adapt_C numeric diff on matched
    tau_diff = [abs(r['D_tauR_C'] - r['D_adapt_C']) for r in matched if r['D_tauR_C'] is not None and r['D_adapt_C'] is not None]
    tau_cmp = {'max_abs_numeric_diff': (round(max(tau_diff), 6) if tau_diff else None),
               'n_classification_differs': sum(1 for r in matched if succ(r['V'], r['D_tauR_C']) != succ(r['V'], r['D_adapt_C']))}
    effects[g] = {
        'n_in_group': len(rows),
        'measurement_range': {'n_R_measurable': len(R_meas), 'n_C_measurable': len(C_meas), 'n_matched': len(matched),
                              'n_excluded_by_common_def': len(excluded)},                                    # (4)+(2)
        'effect1_threshold_on_R': thr,
        'effect2_sample_exclusion': {'n_excluded': len(excluded),
                                     'excluded_mean_D_adapt_R': mean([r['D_adapt_R'] for r in excluded]),
                                     'excluded_success_on_R': sum(1 for r in excluded if succ(r['V'], r['D_adapt_R'])),
                                     'reasons_note': 'excluded because unit common<500px or branch not co-visible with C; NOT a shadow failure'},
        'effect3_region_matched': reg_matched,
        'effect5_classification_flips_matched': flips,
        'D_tauR_C_vs_D_adapt_C': tau_cmp,
    }

# ---- Table 9 frozen-pick success: total placement counts + group-measurable rates ----
def meas_variant(r, variant, g):
    if variant.endswith('_R'):
        return r.get(variant) is not None and r['status'] == 'ok' and r['Rpx'] >= FLOOR
    c = r.get('byC', {}).get(g, {})
    return c.get(variant) is not None and c.get('C_measurable') and r['status'] == 'ok'
def val_variant(r, variant, g):
    return r.get(variant) if variant.endswith('_R') else r.get('byC', {}).get(g, {}).get(variant)
def table9(variant, g):
    out = {}
    for L in CONDS:
        recs = [rc for rc in ev['records'] if rc.get('cond') == L and 'picks' in rc]
        res = {}
        for m in METHODS:
            tot = 0; meas = 0
            for rc in recs:
                bi = rc['picks'][m]['branch']; r = units.get((rc['case'], L), {}).get('br', {}).get(bi)
                if r and meas_variant(r, variant, g):
                    meas += 1
                    tot += bool(r['V'] is not None and r['V'] >= V_PASS and val_variant(r, variant, g) <= DELTA)
            res[m] = {'success': tot, 'n_total': len(recs), 'n_measurable': meas}
        out[L] = res
    return out
PRIMARY = 'K_pass'
table9_out = {
    'D_adapt_R (R)': table9('D_adapt_R', PRIMARY), 'D_fix03_R (R)': table9('D_fix03_R', PRIMARY), 'D_fix05_R (R)': table9('D_fix05_R', PRIMARY),
    'D_adapt_C (C, K_pass)': table9('D_adapt_C', 'K_pass'), 'D_tauR_C (C, K_pass)': table9('D_tauR_C', 'K_pass'),
    'D_adapt_C (C, K_elig)': table9('D_adapt_C', 'K_elig'), 'D_adapt_C (C, K_meas)': table9('D_adapt_C', 'K_meas'),
}
stored_t9 = {L: {m: ev['summary'][m][L]['combined'] for m in METHODS} for L in CONDS}

# per-unit group common-region table (M0, Cpx, C/M0, ref list)
unit_rows = []
for (cid, L), u in units.items():
    row = {'case': cid, 'light': L, 'M0px': u['m0px']}
    for g in GROUPS:
        gm = u['groups'][g]
        row[f'{g}_ref'] = '|'.join(map(str, gm['ref'])); row[f'{g}_Cpx'] = gm['Cpx']
        row[f'{g}_C_over_M0'] = round(gm['C_over_M0'], 4) if gm['C_over_M0'] is not None else None
        row[f'{g}_C_meas'] = gm['C_measurable']
    unit_rows.append(row)

report = {'scope': 'T9 K_pass-primary matched-sample common-region sensitivity (no re-render); does not replace frozen full-candidate evaluation',
          'host': C.host_info(), 'npz_dir': str(a.npz_dir), 'floor_px': FLOOR,
          'group_definitions': {'K_pass': 'eligible AND V>=0.99 AND D measurable on R (PRIMARY)',
                                'K_elig': 'eligible AND status ok', 'K_meas': 'status ok'},
          'set_verification': setcheck, 'per_group_matched_effects': effects,
          'table9_frozen_picks': {'variants': table9_out, 'stored_reference_combined': stored_t9,
                                  'note': 'success counts over 25 placements per cond; n_measurable shows evaluation scope; not-measurable is NOT a shadow failure'},
          }
out = C.OUT_ROOT / 't9'
C.write_json(out / 't9_kpass_matched.json', report)
with open(out / 't9_group_common_region.csv', 'w', newline='', encoding='utf8') as f:
    w = csv.DictWriter(f, fieldnames=list(unit_rows[0])); w.writeheader(); w.writerows(unit_rows)
for g in GROUPS:
    rows = grp_rows(g)
    with open(out / f't9_matched_{g}.csv', 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('wrote t9_kpass_matched.json + CSVs')
print('setcheck:', {k: setcheck[k] for k in ('units_match', 'branches_match', 'n_status_ok', 'n_not_measurable_R')})
for g in GROUPS:
    e = effects[g]; mr = e['measurement_range']; rm = e['effect3_region_matched']
    print(f"[{g}] in_group={e['n_in_group']} Rmeas={mr['n_R_measurable']} Cmeas={mr['n_C_measurable']} matched={mr['n_matched']} excluded={mr['n_excluded_by_common_def']}")
    print(f"      threshold(R): adaptR succ={e['effect1_threshold_on_R']['D_adapt_R']['success']} fix05 succ={e['effect1_threshold_on_R']['D_fix05_R']['success']}")
    print(f"      region(matched n={rm['n_matched']}): R_adapt succ={rm['R_adapt']['success']} meanD={rm['R_adapt']['mean_D']} -> C_adapt succ={rm['C_adapt']['success']} meanD={rm['C_adapt']['mean_D']} |ΔD|={rm['mean_abs_delta_D']}")
    print(f"      flips matched={len(e['effect5_classification_flips_matched'])}  tauR_C vs adapt_C max|diff|={e['D_tauR_C_vs_D_adapt_C']['max_abs_numeric_diff']} class_differs={e['D_tauR_C_vs_D_adapt_C']['n_classification_differs']}")
