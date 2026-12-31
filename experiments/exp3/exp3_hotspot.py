# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `exp3_hotspot.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
#   * S2 light construction; it adds the S2 light to exp3_cases.json (written to outputs/exp3/results/)
# --------------------------------------------------------------------------------------------------
"""Exp3 — S2 adversarial hot-spot light (offline, common procedure, budget recorded).

For each case, grid-search a DIRECTIONAL light (az,el) that MAXIMIZES the box-corner shadow proxy
over the UNION of the case's candidate branches (max over branches of worst-corner proxy). The SAME
light is then used for all 4 methods (method-agnostic). Writes the S2 light into exp3_cases.json.

IMPORTANT: this is a PROXY-constructed stress condition. Because the proxy only weakly predicts
rendered darkening (see exp3_proxy_validation.json), S2 maximizes PROXY shadow, not guaranteed
rendered shadow; the render remains the ground truth and is reported as-is.
Run: $ISAAC_SIM/python.sh exp3_hotspot.py   (numpy only)
"""
import json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).parent))
from exp3_proxy import shadow_proxy

# --- repository bootstrap (added for the public package) ---
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
# --- end bootstrap ---
E3 = P.workdir('exp3')  # write target
AZ = list(range(0, 360, 15))      # 24
EL = [15, 25, 35, 45, 60]         # 5
BUDGET = len(AZ) * len(EL)        # 120 directions evaluated per case
INTENSITY = 5000.0

fk = {c['case_id']: c for c in json.loads(P.upstream('exp3', 'results/exp3_fk.json', P.data('exp3', 'exp3_fk.json')).read_text())['cases']}
data = json.loads(P.upstream('exp3', 'results/exp3_cases.json', P.data('exp3', 'exp3_cases.json')).read_text())

n_set = 0
for c in data['cases']:
    cid = c['case_id']
    if cid not in fk:
        continue
    corners = fk[cid]['target_top_corners_world']
    origins_by_branch = fk[cid]['branch_link_origins']
    best = (-1.0, None)
    for az in AZ:
        for el in EL:
            light = {'type': 'distant', 'az': float(az), 'el': float(el)}
            # max over candidate branch UNION (method-agnostic)
            m = max(shadow_proxy(o, corners, light) for o in origins_by_branch.values())
            if m > best[0]:
                best = (m, (az, el))
    az, el = best[1]
    c['conditions']['S2'] = {'group': 'stress', 'type': 'proxy_adversarial_hotspot',
                             'lights': [{'type': 'distant', 'az': float(az), 'el': float(el), 'intensity': INTENSITY}],
                             'proxy_max_over_union': round(float(best[0]), 6),
                             'search': {'az_grid': AZ, 'el_grid': EL, 'budget_evals': BUDGET, 'objective': 'max over candidate branches of worst-corner shadow proxy'}}
    n_set += 1

data['meta']['S2_hotspot'] = {'procedure': 'grid-search directional (az,el) maximizing box-corner shadow proxy over candidate-branch union; same light for all 4 methods',
                              'budget_evals_per_case': BUDGET, 'intensity': INTENSITY,
                              'caveat': 'proxy-constructed; proxy weakly predicts rendered darkening -> render is ground truth'}
(E3 / 'results/exp3_cases.json').write_text(json.dumps(data, indent=2) + '\n')
# summary
proxvals = [c['conditions']['S2']['proxy_max_over_union'] for c in data['cases'] if 'proxy_max_over_union' in c['conditions'].get('S2', {})]
azs = [c['conditions']['S2']['lights'][0]['az'] for c in data['cases'] if c['conditions'].get('S2', {}).get('lights')]
print(f'S2 hotspot set for {n_set} cases; budget={BUDGET} evals/case')
print(f'proxy_max_over_union: mean={np.mean(proxvals):.4f} median={np.median(proxvals):.4f} frac>0={np.mean([p>1e-6 for p in proxvals]):.2f}')
print(f'chosen az histogram (shadow band ~270-300 expected):', dict(zip(*[x.tolist() for x in np.unique(azs, return_counts=True)])))
