"""Experiment 1 - mesh-based geometric measures O (4 sight rays) and S (81 light rays) of the eight IK branches.

Reproduces the O and S values of Fig. 3(d) / Table A4 from the stored joint vectors, the stored target top-face
corners and the distant light (azimuth label 270 deg, elevation 30 deg), using the cached link meshes (numpy only;
no rendering), and the link that first intercepts each blocked light path when traced from the target (Fig. 1c:
br5, upper arm 52 / forearm 29). Writes outputs/exp1/results/exp1_mesh_measures.csv.

Run: python experiments/exp1/exp1_mesh_measures.py
"""
import csv
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
import numpy as np  # noqa: E402
import cached_geometry as UG  # noqa: E402

RUN = P.data('exp1', 'runs', 'exp1_c5_20261124_151644_38161604', 'results', 'result.json')
BR = json.loads(P.data('exp1', 'offline_branches.json').read_text())
RES = json.loads(RUN.read_text())
CORR = json.loads(P.upstream('exp1', 'results/exp1_darkening_corrected_c5.json',
                             P.results('exp1', 'exp1_darkening_corrected_c5.json')).read_text())
D_R = {b['branch_id']: b for b in CORR['branches']}

ev = UG.Evaluator(UG.load_cache(P.MESH_CACHE))
corners = np.array(BR['target_top_corners_world_m'], float)
grid = UG.grid_pts(corners)
az, el = BR['light_az_el_deg']
em = UG.emission(az, el, ev.c['R_parent'])
ref_cam = np.array(BR['reference_camera_world']['position_m'], float)



def first_link_from_target(p, T):
    """link of the first intersection met when the light path is traced from the target point p towards the light
    (Fig. 1c); None if the path is clear."""
    p0 = p - UG.FAR * em; d = p - p0; best = None
    for i, (V0, V1, V2, lo, hi) in enumerate(T):
        if not ev.seg_aabb(p0, p, lo, hi):
            continue
        e1 = V1 - V0; e2 = V2 - V0; h = np.cross(d, e2); a = np.sum(e1 * h, 1); par = np.abs(a) < 1e-12
        f = np.where(par, 0.0, 1.0 / np.where(par, 1.0, a)); sv = p0 - V0; u = f * np.sum(sv * h, 1)
        q = np.cross(sv, e1); v = f * np.sum(d * q, 1); t = f * np.sum(e2 * q, 1)
        ok = (~par) & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t >= -1e-9) & (t <= 1 + 1e-9)
        if ok.any() and (best is None or t[ok].max() > best[0]):
            best = (t[ok].max(), i)
    return None if best is None else UG.LINKS[best[1]]


rows = []
for b in RES['branches']:
    W, Wc = ev.fk(b['q_rad'])
    T = ev.transform(W)
    o, o_hits = ev.O(Wc[:3, 3], corners, T)
    s, _ = ev.S(grid, em, T)
    first = [first_link_from_target(p, T) for p in grid]
    counts = {lk: first.count(lk) for lk in UG.LINKS if first.count(lk)}
    d = D_R[b['branch_id']]
    V, D = d['V'], d['D_R_eq6']
    rows.append(dict(branch=b['branch_id'], O_blocked=o, O_rays=4, S_blocked=s, S_rays=len(grid),
                     O_first_hit_links='|'.join(UG.LINKS[h] for h in o_hits if h >= 0),
                     S_first_hit_from_target='|'.join(f'{k}:{v}' for k, v in counts.items()),
                     camera_fk_err_mm=round(1000 * float(np.linalg.norm(Wc[:3, 3] - ref_cam)), 4),
                     V=V, D=D, feasible=bool(V >= 0.99 and D <= 0.01)))

out = P.workdir('exp1') / 'results' / 'exp1_mesh_measures.csv'
with out.open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{'br':4}{'O':>6}{'S':>8}{'V':>9}{'D':>9}  feasible")
for r in rows:
    print(f"{r['branch']:4}{r['O_blocked']:>4}/4{r['S_blocked']:>5}/81{r['V']:9.4f}{r['D']:9.4f}  {r['feasible']}")
print('wrote', P.rel(out))
