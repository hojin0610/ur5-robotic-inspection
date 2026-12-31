# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: renamed for this package; see the internal provenance list).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T9 post-processing per independent-review criteria (applied on top of the verified
t9_tau_analysis pipeline; does NOT re-render). Enforces the 500 px floor on the common
co-visible region, records common_px per placement-light, names the candidate set, and keeps
the threshold effect and the region effect separate. Only emits FINAL outcomes when all 50
placement-light units are present.

Reads the per-observation rows from t9_tau_analysis.analyse() for BOTH candidate sets
('measurable' and 'eligible_measurable'), the frozen Table-9 picks (c5_finalval2_eval.json),
the eligibility flags (candidates.csv), and stored V/D (c5_finalval2_render.json).

Run (no GPU, but needs numpy via isaac python):
  $ISAAC_SIM/python.sh t9_criteria_analysis.py --npz-dir $C5_OUT/isaac/t9_full
Writes $C5_OUT/t9/t9_criteria_analysis_report.{json,md} and per-unit common-region CSV.
"""
import argparse, csv, json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c5common as C
import t9_tau_analysis as TA

FLOOR = 500          # pixels; R and common-R measurability floor (c5_render MIN_OVERLAP_PX)
V_PASS, DELTA = 0.99, 0.05
CONDS = ['G1', 'S1']
METHODS = ['pose', 'occ', 'shadow', 'full']
EXPECTED_UNITS = 50  # 25 placements x {G1,S1}

ap = argparse.ArgumentParser()
ap.add_argument('--npz-dir', type=Path, required=True)
a = ap.parse_args()

# per-observation rows for both candidate sets (point 3)
rows_meas, _ = TA.analyse(a.npz_dir, 'measurable')
rows_elig, _ = TA.analyse(a.npz_dir, 'eligible_measurable')
def index(rows): return {(r['case'], r['light'], r['b']): r for r in rows}
IM, IE = index(rows_meas), index(rows_elig)
units = sorted({(r['case'], r['light']) for r in rows_meas})
n_units = len(units)
complete = n_units >= EXPECTED_UNITS

ev = C.read_json(C.EXP4 / 'results' / 'c5_finalval2_eval.json')
cand = {(r['case'], r['light'], int(r['b'])): r for r in csv.DictReader(open(C.E4_CAND, encoding='utf8'))}

# ---------- point 1: 500 px floor on R ----------
onR = [r for r in rows_meas]
r_ok = [r for r in onR if r['status'] == 'ok']
r_under500 = [r for r in onR if r['status'] == 'insufficient_overlap']
point1 = {'floor_px': FLOOR, 'n_obs': len(onR), 'n_status_ok': len(r_ok),
          'n_insufficient_overlap_on_R': len(r_under500),
          'min_overlap_px_among_ok': min((int(r['overlap_px']) for r in r_ok), default=None)}

# ---------- point 2 & 3: common_px per placement-light, candidate set ----------
def unit_common(rows_idx, candset_name):
    out = []
    for (c, l) in units:
        row = next((rows_idx[(c, l, b)] for b in range(8) if (c, l, b) in rows_idx), None)
        if row is None:
            continue
        cpx = int(row.get('common_px') or 0); nref = int(row.get('n_ref_branches') or 0)
        out.append({'case': c, 'light': l, 'candidate_set': candset_name, 'common_px': cpx,
                    'n_ref_branches': nref, 'common_ge_500': cpx >= FLOOR})
    return out
common_meas = unit_common(IM, 'measurable (status ok)')
common_elig = unit_common(IE, 'eligible_measurable (eligible AND status ok)')
point4 = {'measurable_set': {'n_units': len(common_meas), 'n_common_lt_500': sum(1 for u in common_meas if not u['common_ge_500']),
                             'common_px': C.summarise([u['common_px'] for u in common_meas])},
          'eligible_set': {'n_units': len(common_elig), 'n_common_lt_500': sum(1 for u in common_elig if not u['common_ge_500']),
                           'common_px': C.summarise([u['common_px'] for u in common_elig])}}

# ---------- measurability helpers with FLOOR ----------
def meas_R(r, key):
    return r['status'] == 'ok' and r.get(key) is not None and int(r['overlap_px']) >= FLOOR
def meas_C(r, key):
    return r['status'] == 'ok' and r.get(key) is not None and int(r.get('common_px') or 0) >= FLOOR  # point 4

# ---------- point 5: threshold effect (same R) vs region effect (R->C) ----------
def combined_rate(rows, key, region='R'):
    good = [r for r in rows if (meas_R(r, key) if region == 'R' else meas_C(r, key))]
    succ = sum(1 for r in good if float(r['V']) >= V_PASS and float(r[key]) <= DELTA)
    Ds = [float(r[key]) for r in good]
    return {'n_measurable': len(good), 'n_combined_success': succ,
            'mean_D': round(statistics.mean(Ds), 5) if Ds else None,
            'median_D': round(statistics.median(Ds), 5) if Ds else None}
threshold_effect = {k: combined_rate(rows_meas, k, 'R') for k in ('D_adapt_R', 'D_fix03_R', 'D_fix05_R')}
region_effect = {'R_adapt': combined_rate(rows_meas, 'D_adapt_R', 'R'),
                 'C_adapt_floored': combined_rate(rows_meas, 'D_adapt_C', 'C')}
# point 6: on floored C, keep branch's R-tau vs recompute adaptive tau on C
point6 = {'C_keep_branch_R_tau (D_tauR_C)': combined_rate(rows_meas, 'D_tauR_C', 'C'),
          'C_recompute_adaptive_tau (D_adapt_C)': combined_rate(rows_meas, 'D_adapt_C', 'C')}

# ---------- Table-9 rule outcomes per variant, with FLOOR, frozen picks ----------
def rescore(variant, region, rows_idx):
    out = {}
    for L in CONDS:
        recs = [r for r in ev['records'] if r.get('cond') == L and 'picks' in r]
        res = {}
        for m in METHODS:
            ok = 0
            for rec in recs:
                o = rows_idx.get((rec['case'], L, rec['picks'][m]['branch']))
                mz = (meas_R(o, variant) if region == 'R' else meas_C(o, variant)) if o else False
                ok += bool(mz and float(o['V']) >= V_PASS and float(o[variant]) <= DELTA)
            res[m] = f'{ok}/{len(recs)}'
        # oracle = min D over eligible+measurable(+floor) branches with V>=pass
        orc = 0
        for rec in recs:
            pool = []
            for i in range(8):
                o = rows_idx.get((rec['case'], L, i))
                elig = cand.get((rec['case'], L, i), {}).get('eligible') == 'True'
                mz = (meas_R(o, variant) if region == 'R' else meas_C(o, variant)) if o else False
                if o and elig and mz and float(o['V']) >= V_PASS:
                    pool.append(float(o[variant]))
            orc += bool(pool and min(pool) <= DELTA)
        res['oracle'] = f'{orc}/{len(recs)}'
        out[L] = res
    return out
outcomes = {
    'D_adapt_R (stored def, R)': rescore('D_adapt_R', 'R', IM),
    'D_fix03_R (fixed .03, R)': rescore('D_fix03_R', 'R', IM),
    'D_fix05_R (fixed .05, R)': rescore('D_fix05_R', 'R', IM),
    'D_adapt_C (adaptive, common-R>=500, measurable-set)': rescore('D_adapt_C', 'C', IM),
    'D_tauR_C (branch R-tau, common-R>=500, measurable-set)': rescore('D_tauR_C', 'C', IM),
    'D_adapt_C (adaptive, common-R>=500, eligible-set)': rescore('D_adapt_C', 'C', IE),
}

# stored Table-9 comparison baseline (from eval.json summary)
stored_table9 = {L: {m: ev['summary'][m][L]['combined'] for m in METHODS} for L in CONDS}

report = {
    'scope': 'T9 threshold/region sensitivity with review criteria (500px floor on common region); frozen picks; no re-render',
    'host': C.host_info(), 'npz_dir': str(a.npz_dir),
    'completeness': {'n_units_present': n_units, 'expected_units': EXPECTED_UNITS, 'all_25_placements_complete': complete,
                     'note': 'partial success rates are NOT the final result until all 50 units present (review point 7)'},
    'point1_R_500_floor': point1,
    'point2_3_common_region_per_unit_candidate_set': {'measurable': common_meas, 'eligible_measurable': common_elig},
    'point4_common_lt_500_not_measurable': point4,
    'point5_threshold_effect_sameR': threshold_effect,
    'point5_region_effect_R_vs_C': region_effect,
    'point6_C_tau_choice': point6,
    'table9_rule_outcomes_by_variant_floored': outcomes,
    'stored_table9_combined_for_reference': stored_table9,
}
outdir = C.OUT_ROOT / 't9'; outdir.mkdir(parents=True, exist_ok=True)
C.write_json(outdir / 't9_criteria_analysis_report.json', report)
# per-unit common CSV
with open(outdir / 't9_common_region_per_unit.csv', 'w', newline='', encoding='utf8') as f:
    w = csv.DictWriter(f, fieldnames=['case', 'light', 'candidate_set', 'common_px', 'n_ref_branches', 'common_ge_500'])
    w.writeheader(); w.writerows(common_meas + common_elig)

# markdown
md = outdir / 't9_criteria_analysis_report.md'
with open(md, 'w') as f:
    f.write('# T9 — Threshold/Region Sensitivity (review criteria applied)\n\n')
    f.write(f"Units present: {n_units}/{EXPECTED_UNITS}. **Complete: {complete}.** " +
            ('' if complete else 'PARTIAL — rates below are NOT final (review point 7).') + '\n\n')
    f.write(f"**Point 1 — R measurability floor {FLOOR}px**: {point1['n_status_ok']} obs status-ok; "
            f"{point1['n_insufficient_overlap_on_R']} obs below floor on R (insufficient_overlap); min overlap among ok = {point1['min_overlap_px_among_ok']}.\n\n")
    f.write(f"**Point 2–3 — common co-visible region**: candidate set = reference branch set. "
            f"measurable-set: {point4['measurable_set']['n_units']} units, {point4['measurable_set']['n_common_lt_500']} with common<{FLOOR}px. "
            f"eligible-set: {point4['eligible_set']['n_units']} units, {point4['eligible_set']['n_common_lt_500']} with common<{FLOOR}px. "
            f"Per-unit common_px in t9_common_region_per_unit.csv.\n\n")
    f.write(f"**Point 4 — common<{FLOOR}px treated as NOT measurable in main comparison.** common_px summary (measurable-set): "
            f"min {point4['measurable_set']['common_px'].get('min_ms')}, median {point4['measurable_set']['common_px'].get('median_ms')}, max {point4['measurable_set']['common_px'].get('max_ms')}.\n\n")
    f.write('**Point 5 — threshold effect (same R, vary tau):**\n\n| variant | n_meas | combined success | mean D |\n|---|---|---|---|\n')
    for k, v in threshold_effect.items():
        f.write(f"| {k} | {v['n_measurable']} | {v['n_combined_success']} | {v['mean_D']} |\n")
    f.write('\n**Point 5 — region effect (R vs common-R>=500):**\n\n| region | n_meas | combined success | mean D |\n|---|---|---|---|\n')
    for k, v in region_effect.items():
        f.write(f"| {k} | {v['n_measurable']} | {v['n_combined_success']} | {v['mean_D']} |\n")
    f.write('\n**Point 6 — common-R>=500 tau choice:**\n\n| variant | n_meas | combined success | mean D |\n|---|---|---|---|\n')
    for k, v in point6.items():
        f.write(f"| {k} | {v['n_measurable']} | {v['n_combined_success']} | {v['mean_D']} |\n")
    f.write('\n## Table-9 rule outcomes per variant (combined = V>=.99 AND D<=.05; floor applied)\n\n')
    for name, oc in outcomes.items():
        f.write(f"**{name}**\n\n| cond | pose | occ | shadow | full | oracle |\n|---|---|---|---|---|---|\n")
        for L in CONDS:
            r = oc[L]; f.write(f"| {L} | {r['pose']} | {r['occ']} | {r['shadow']} | {r['full']} | {r['oracle']} |\n")
        f.write('\n')
    f.write('Stored Table-9 combined (reference, from c5_finalval2_eval.json): ' + json.dumps(stored_table9) + '\n')
print('wrote', md)
print('complete:', complete, '| units:', n_units)
print('point1:', point1)
print('point4:', point4)
print('threshold_effect:', threshold_effect)
print('region_effect:', region_effect)
