# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `c5_eval.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
#   * selection here uses the archived CAPSULE sight score (occ_proxy) for Occ/Full; the paper's mesh-based
#   * Occ/Full selection is recomputed by experiments/exp4/exp4_mesh_selection.py
# --------------------------------------------------------------------------------------------------
"""FINAL independent eval #2 of the LIGHT-FRAME-FIXED geometric selector (frozen BEFORE this eval).
FROZEN SELECTOR: shadow score = MESH blocking-ratio over 9x9 oriented-top grid with CORRECTED light dir
(az_el_to_dir @ R_parent; computed in finalval2_fkgeom_mesh.py). 4-way: pose=min dist_start, occ=min occ_proxy,
shadow=min shadow_mesh_ratio, full=occ-clear-first then min shadow_mesh_ratio. tie=lowest idx. fallback: no-eligible=
no_selection; selected-not-measurable=fail. eligibility=collision-free AND pose-ok AND no target-contact. metrics:
combined=(V>=0.99 AND D<=0.05), shadow-free(meas), mean D, oracle gap, not-measurable. Selection=geometry only;
render=eval only. C5 render completed all 25 (skip=[]); geometry reused from finalval2_geom (branded pass recovered h020;
provenance only, NOT a C5-render event). Writes c5_finalval2_eval.json.
Run: $ISAAC_SIM/python.sh finalval2_eval.py
"""
import json
from pathlib import Path
from math import comb
import numpy as np
# --- repository bootstrap (added for the public package) ---
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
# --- end bootstrap ---
E4G = P.workdir('exp4')  # write target
DELTA = 0.05; V_PASS = 0.99; CONDS = ['G1', 'S1']; METHODS = ['pose', 'occ', 'shadow', 'full']
cases = {c['case_id']: c for c in json.loads(P.data('exp4', 'finalval2_cases.json').read_text())['cases']}
geom = json.loads(P.data('exp4', 'finalval2_geom.json').read_text())
rend = json.loads(P.upstream('exp4', 'results/c5_finalval2_render.json', P.data('exp4', 'c5_finalval2_render.json')).read_text())
R = {(r['case_id'], r['condition'], r['branch_index']): r for r in (rend.get('results') or [])}
skipped = geom.get('_failed_cases', [])
gcases = [cid for cid in cases if cid in geom and cid not in skipped and 'branches' in geom[cid]]


def gb(cid, bi):
    return geom[cid]['branches'].get(str(bi)) or {}


def eligible(cid, bi):
    g = gb(cid, bi); return bool(g.get('collision_free') and g.get('pose_ok') and g.get('target_overlap_shapes', 0) == 0)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n)))


def recinfo(cid, cond, bi):
    r = R.get((cid, cond, bi))
    if r is None or not r['measurable'] or r.get('darkening') is None:
        return {'branch': bi, 'measurable': False, 'V': None, 'D': None, 'combined': False, 'status': (r['status'] if r else 'no_render')}
    return {'branch': bi, 'measurable': True, 'V': round(r['V'], 4), 'D': round(r['darkening'], 4),
            'visible_ok': bool(r['V'] >= V_PASS), 'shadow_ok': bool(r['darkening'] <= DELTA), 'combined': bool(r['V'] >= V_PASS and r['darkening'] <= DELTA)}


records = []; no_elig = 0
for cid in gcases:
    nb = len(cases[cid]['branches'])
    for cond in CONDS:
        elig = [bi for bi in range(nb) if eligible(cid, bi)]
        if not elig:
            no_elig += 1; records.append({'case': cid, 'cond': cond, 'no_eligible': True}); continue
        dstart = {bi: float(gb(cid, bi).get('dist_start_rad', 9e9)) for bi in elig}
        occp = {bi: float(gb(cid, bi).get('occ_proxy', 9e9)) for bi in elig}
        shp = {bi: float(gb(cid, bi).get('shadow_mesh_ratio', {}).get(cond, 9e9)) for bi in elig}
        picks = {'pose': min(elig, key=lambda bi: (dstart[bi], bi)), 'occ': min(elig, key=lambda bi: (occp[bi], bi)),
                 'shadow': min(elig, key=lambda bi: (shp[bi], bi)), 'full': min(elig, key=lambda bi: (occp[bi] > 1e-9, shp[bi], bi))}
        opool = [bi for bi in elig if R.get((cid, cond, bi)) and R[(cid, cond, bi)]['measurable'] and R[(cid, cond, bi)].get('darkening') is not None and R[(cid, cond, bi)].get('V', 0) >= V_PASS]
        oracle = min(opool, key=lambda bi: (R[(cid, cond, bi)]['darkening'], bi)) if opool else None
        rec = {'case': cid, 'cond': cond, 'n_eligible': len(elig), 'picks': {m: recinfo(cid, cond, picks[m]) for m in METHODS},
               'oracle': (recinfo(cid, cond, oracle) if oracle is not None else None),
               'scores': {m: (round(shp[picks[m]], 4) if m in ('shadow', 'full') else None) for m in METHODS}}
        records.append(rec)


def agg(method):
    out = {}
    for cond in CONDS:
        rs = [r for r in records if r.get('cond') == cond and 'picks' in r]; n = len(rs)
        picks = [r['picks'][method] for r in rs]; meas = [p for p in picks if p['measurable']]
        Ds = [p['D'] for p in meas]; gaps = [p['D'] - r['oracle']['D'] for r, p in zip(rs, picks) if p['measurable'] and r['oracle']]
        out[cond] = {'n': n, 'combined': sum(1 for p in picks if p['combined']), 'combined_rate': round(np.mean([1 if p['combined'] else 0 for p in picks]), 4) if rs else None,
                     'visible_rate': round(np.mean([1 if (p['measurable'] and p.get('visible_ok')) else 0 for p in picks]), 4) if rs else None,
                     'shadowfree_over_meas': round(np.mean([1 if p['shadow_ok'] else 0 for p in meas]), 4) if meas else None,
                     'mean_D_over_meas': round(float(np.mean(Ds)), 4) if Ds else None, 'not_measurable': n - len(meas),
                     'mean_oracle_gap': round(float(np.mean(gaps)), 4) if gaps else None}
    return out


def paired(ma, mb):
    out = {}
    for cond in CONDS:
        rs = [r for r in records if r.get('cond') == cond and 'picks' in r]; b = c = same = 0
        for r in rs:
            pa, pb = r['picks'][ma], r['picks'][mb]
            same += (pa['branch'] == pb['branch'])
            if pa['combined'] and not pb['combined']:
                b += 1
            elif pb['combined'] and not pa['combined']:
                c += 1
        out[cond] = {'n': len(rs), 'same_branch': same, f'{ma}_only': b, f'{mb}_only': c, 'mcnemar_p': round(mcnemar(b, c), 4)}
    return out


summary = {m: agg(m) for m in METHODS}
oracle_agg = {}
for cond in CONDS:
    rs = [r for r in records if r.get('cond') == cond and 'picks' in r]; wo = [r for r in rs if r['oracle']]
    oracle_agg[cond] = {'n_with_oracle': len(wo), 'n_no_valid_oracle': len(rs) - len(wo),
                        'combined_rate': round(np.mean([1 if r['oracle']['combined'] else 0 for r in wo]), 4) if wo else None,
                        'mean_D': round(float(np.mean([r['oracle']['D'] for r in wo])), 4) if wo else None}
contrasts = {'full_vs_pose': paired('full', 'pose'), 'full_vs_occ': paired('full', 'occ'), 'shadow_vs_occ': paired('shadow', 'occ'), 'full_vs_shadow': paired('full', 'shadow')}
out = {'scope': 'C5 (unbranded painted-steel target) TARGET-CHANGE eval on the SAME finalval2 25 cases (NOT a new independent sample). Geometric selection reused from finalval2_geom (material-independent, verified); V/D/oracle recomputed from C5 render. Selection=geometry only; '
                'render=eval only. Exhaustive over the pre-specified batch; C5 render completed all 25; geometry reused (branded pass recovered h020; provenance).',
       'frozen_selector': {'shadow': 'mesh blocking-ratio 9x9 oriented-top grid, light dir=az_el_to_dir@R_parent (from finalval2_geom)',
                           'full_rule': 'occ-clear then min shadow', 'tie': 'lowest idx', 'eligibility': 'collision-free AND pose-ok AND no target-contact',
                           'combined': 'V>=0.99 AND D<=0.05'},
       'seed': 5050, 'n_cases_generated': len(cases), 'n_cases_evaluated': len(gcases), 'skipped_native_crash': skipped,
       'delta': DELTA, 'v_pass': V_PASS, 'summary': summary, 'oracle': oracle_agg, 'contrasts': contrasts, 'records': records}
(E4G / 'results/c5_finalval2_eval.json').write_text(json.dumps(out, indent=2, default=str) + '\n')
print(f'FINAL independent eval #2 — light-frame-fixed MESH selector | evaluated {len(gcases)}/{len(cases)} cases (skipped {skipped})\n')
for cond in CONDS:
    print(f'=== {cond} ===')
    for m in METHODS:
        a = summary[m][cond]
        print(f'  {m:7s} combined={a["combined"]}/{a["n"]} ({a["combined_rate"]}) visible={a["visible_rate"]} shadowfree(meas)={a["shadowfree_over_meas"]} meanD={a["mean_D_over_meas"]} gap={a["mean_oracle_gap"]} nm={a["not_measurable"]}')
    o = oracle_agg[cond]; print(f'  oracle combined={o["combined_rate"]} meanD={o["mean_D"]} (n_with_oracle={o["n_with_oracle"]}, no_valid={o["n_no_valid_oracle"]})')
print('\ncontrasts (combined McNemar):')
for k, v in contrasts.items():
    print(f'  {k}: ' + ' | '.join(f'{c} same_br={v[c]["same_branch"]}/{v[c]["n"]} p={v[c]["mcnemar_p"]}' for c in CONDS))
print('wrote', E4G / 'results/c5_finalval2_eval.json')
