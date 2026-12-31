# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: todo7_make_keys.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""Session C: build the fixed list of 34 keys (case, condition, branch); attach the stored
E3 lights (conditions[cond].lights, unmodified) and the offline expected world quantities for the light check.
Distant: expected world emission = az_el_to_dir(az_label, el) @ R_parent (R_parent from finalval2_geom.json _R_parent,
same /ur5 parent); the label is passed unmodified (no +90 deg). Sphere: position/intensity/radius as stored (prim under /World)."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
W = Path(sys.argv[1])
E2 = Path(ARCHIVE + '/inspection_exp2_selfocclusion_20261031'); E3 = Path(ARCHIVE + '/inspection_exp3_shadow_20261031')
E4 = Path(ARCHIVE + '/inspection_exp4geom_20261105')
SPEC = """c002 br0  G1 G3 G4 S1
c003 br0  G1 G3 G4 S1
c040 br3  G2 G3 G4 S2
c049 br0  G1 G2 G3 G4 S1
c074 br0  G1 G2 G3 G4 S1 S2
c079 br2  G3 G4
c107 br2  G2 G3 G4 S2
c119 br0  G1 G3 G4 S1 S2"""
def az_el_to_dir(az, el):
    az, el = np.radians(az), np.radians(el); return np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)])
Rp = np.array(json.loads((E4 / 'results/finalval2_geom.json').read_text())['_R_parent'])
c3 = {c['case_id']: c for c in json.loads((E3 / 'results/exp3_cases.json').read_text())['cases']}
c2 = {c['case_id']: c for c in json.loads((E2 / 'results/exp2_cases.json').read_text())['cases']}
keys = []
for line in SPEC.splitlines():
    t = line.split(); cid, br, conds = t[0], int(t[1][2:]), t[2:]
    c = c3[cid]
    for cond in conds:
        cc = c['conditions'][cond]; exp = []
        for lt in cc['lights']:
            if lt['type'] == 'distant':
                e = az_el_to_dir(lt['az'], lt['el']) @ Rp; exp.append({'type': 'distant', 'expected_world_emission': (e / np.linalg.norm(e)).tolist()})
            else:
                exp.append({'type': lt['type'], 'expected_world_pos': lt['pos'], 'expected_intensity': lt['intensity'], 'expected_radius': lt.get('radius', 0.05)})
        keys.append({'case_id': cid, 'condition': cond, 'branch_index': br, 'group': cc['group'], 'lights_stored': cc['lights'], 'lights_expected_offline': exp,
                     'q_rad_exp3': c['branches'][br]['q_rad'], 'q_identical_exp2_exp3': c['branches'][br]['q_rad'] == c2[cid]['branches'][br]['q_rad'],
                     'method_selection_exp3_capsule': c['method_selection']})
from collections import Counter
cnt = Counter(k['condition'] for k in keys)
print(len(keys), dict(sorted(cnt.items())), 'groups', len({(k['case_id'], k['condition']) for k in keys}))
assert len(keys) == 34 and dict(cnt) == {'G1': 5, 'G3': 8, 'G4': 8, 'S1': 5, 'G2': 4, 'S2': 4}
for k in keys:
    print(k['case_id'], k['condition'], 'br%d' % k['branch_index'], k['group'], json.dumps(k['lights_stored']), 'qsame', k['q_identical_exp2_exp3'])
(W / 'search/keys_34.json').write_text(json.dumps(keys, indent=1) + '\n')
