"""Rebuild the comparison of geometric representations and ray sampling (paper Table 5) from archived scores.

Inputs: data/t4_scores.json (capsule and mesh ray tests with 4 or 81 rays for the 200 Experiment 4 postures
and both lights; produced by code/t4_geometry_validation.py inside Isaac Sim) and the rendered V and D of the
same postures (data/exp4/c5_finalval2_render.json).
Sight-path obstruction is scored against V < 0.99 over all 200 postures; illumination-path obstruction
(any blocked ray) against D > 0.05 over the measurable branch-light observations; rho = Spearman
correlation of the blocked-ray fraction with D.

Run: python supplementary/geometry_representation/table_5.py   (numpy + scipy)
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTROOT = Path(os.environ.get('UR5I_OUTPUT_DIR', str(REPO / 'outputs')))
scores = json.loads((HERE / 'data/t4_scores.json').read_text())['records']
rend = {(r['case_id'], r['condition'], r['branch_index']): r
        for r in json.loads((REPO / 'data/exp4/c5_finalval2_render.json').read_text())['results']}


def conf(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return dict(n=len(y), TP=int((y & p).sum()), FP=int((~y & p).sum()), FN=int((y & ~p).sum()),
                TN=int((~y & ~p).sum()), accuracy=round(float((y == p).mean()), 4))


out = {}
for variant in ('capsule_4', 'capsule_81', 'mesh_4', 'mesh_81'):
    ys, ps = [], []
    for s in scores:
        r = rend[(s['case'], 'G1', s['branch'])]            # V does not depend on the light
        ys.append(r['V'] < 0.99); ps.append(bool(s['sight'][f'{variant}_blocked']))
    sight = conf(ys, ps)
    yd, pd_, frac, D = [], [], [], []
    for s in scores:
        for L in ('G1', 'S1'):
            r = rend[(s['case'], L, s['branch'])]
            if not r.get('measurable'):
                continue
            sh = s['shadow'][L]; k = int(variant.split('_')[1])
            yd.append(r['darkening'] > 0.05); pd_.append(bool(sh[f'{variant}_blocked']))
            frac.append(sh[f'{variant}_hits'] / k); D.append(r['darkening'])
    dark = conf(yd, pd_)
    dark['spearman_rho'] = round(float(spearmanr(frac, D).statistic), 3)
    out[variant] = {'sight_vs_V': sight, 'darkening_vs_D': dark}
    print(f"{variant:11} sight acc {sight['accuracy']:.3f} FP {sight['FP']:3} FN {sight['FN']:2} (n={sight['n']})"
          f" | darkening acc {dark['accuracy']:.3f} (n={dark['n']}) rho {dark['spearman_rho']:.3f}")

paper = {'capsule_4': (0.890, 16, 6, 0.609), 'capsule_81': (0.890, 16, 6, 0.609),
         'mesh_4': (1.000, 0, 0, 0.902), 'mesh_81': (1.000, 0, 0, 0.902)}
paper_rho = {'mesh_4': 0.850, 'mesh_81': 0.919}
bad = 0
for v, (acc, fp, fn, dacc) in paper.items():
    o = out[v]
    got = (round(o['sight_vs_V']['accuracy'], 3), o['sight_vs_V']['FP'], o['sight_vs_V']['FN'], round(o['darkening_vs_D']['accuracy'], 3))
    if got != (acc, fp, fn, dacc) or (v in paper_rho and round(o['darkening_vs_D']['spearman_rho'], 3) != paper_rho[v]):
        bad += 1; print('MISMATCH', v, got, o['darkening_vs_D']['spearman_rho'], 'paper', (acc, fp, fn, dacc), paper_rho.get(v))
dst = OUTROOT / 'supplementary/table_5.json'
dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text(json.dumps(out, indent=1) + '\n')
print('matches the manuscript table' if not bad else f'{bad} rows differ', '| wrote', dst)
raise SystemExit(1 if bad else 0)
