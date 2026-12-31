"""Experiment 4 - illumination-direction sweep of the minimum-S set (paper Sec. 4.3, Eq. 21, Fig. 5, Table 4, App. A.4/A.5).

For the 200 generated configurations of Experiment 4 the 81-ray illumination measure S is evaluated offline for
324 distant-light directions (azimuth labels 5..355 deg in steps of 10 deg; elevations 5, 10, 15, 20, 25, 30,
40, 50, 60 deg). No images are rendered. The sight measure O (4 corner rays, light independent) and the eligibility
flags are taken from exp4_mesh_candidates.csv (written by exp4_mesh_selection.py). For every placement and
direction:

    A_S   = argmin_{q in E} S(q; d)              (all tied minimisers)
    R_vis = |{q in A_S : O(q) = 0}| / |A_S|     (independent of the tie order)

and the selections Pose / Occ / Shadow / Full with the fixed branch order (and Shadow with the joint-distance
tie-break) are recorded.

Writes outputs/exp4/results/{exp4_rvis_S_sweep.csv, exp4_rvis_summary.json}.
Run: python experiments/exp4/exp4_rvis_light_sweep.py [--no-recompute] [--workers N]
     (numpy; the ray tests take about 2 CPU-hours, i.e. a few minutes with 24 workers)
"""
import argparse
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

AZ = list(range(5, 360, 10))
EL = [5, 10, 15, 20, 25, 30, 40, 50, 60]
DIRS = [(az, el) for el in EL for az in AZ]
EXAMPLE = ('h004', 325, 5)            # Table 4

_EV = None


def _init():
    global _EV
    import cached_geometry as UG
    _EV = (UG, UG.Evaluator(UG.load_cache(P.MESH_CACHE)))


def _sweep(job):
    """S hit counts of one configuration for all directions."""
    q, corners = job
    UG, ev = _EV
    W, _ = ev.fk(q); T = ev.transform(W); grid = UG.grid_pts(np.asarray(corners, float))
    return [ev.S(grid, UG.emission(az, el, ev.c['R_parent']), T)[0] for az, el in DIRS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-recompute', action='store_true', help='use the archived exp4_rvis_S_sweep.csv')
    ap.add_argument('--workers', type=int, default=0, help='processes for the ray tests (default: all CPUs)')
    args = ap.parse_args()

    cases = json.loads(P.data('exp4', 'finalval2_cases.json').read_text())['cases']
    geom = json.loads(P.data('exp4', 'finalval2_geom.json').read_text())
    cand = {(r['case'], int(r['b'])): r for r in csv.DictReader(open(P.upstream(
        'exp4', 'results/exp4_mesh_candidates.csv', P.results('exp4', 'exp4_mesh_candidates.csv')))) if r['light'] == 'G1'}
    configs = [(c['case_id'], bi) for c in cases for bi in range(len(c['branches']))]
    out_dir = P.workdir('exp4') / 'results'
    sweep_csv = out_dir / 'exp4_rvis_S_sweep.csv'

    if args.no_recompute:
        src = P.upstream('exp4', 'results/exp4_rvis_S_sweep.csv', P.results('exp4', 'exp4_rvis_S_sweep.csv'))
        Sh = {}
        for r in csv.DictReader(open(src)):
            Sh[(r['case'], int(r['b']), int(r['az_label']), int(r['el']))] = int(r['S_hits'])
    else:
        jobs = []
        byid = {c['case_id']: c for c in cases}
        for cid, bi in configs:
            jobs.append((byid[cid]['branches'][bi]['q_rad'], geom[cid]['oriented_top_corners_world']))
        import multiprocessing as mp
        n = args.workers or mp.cpu_count()
        with mp.get_context('fork').Pool(n, initializer=_init) as pool:
            res = pool.map(_sweep, jobs, chunksize=1)
        Sh = {}
        for (cid, bi), hits in zip(configs, res):
            for (az, el), h in zip(DIRS, hits):
                Sh[(cid, bi, az, el)] = int(h)
    with sweep_csv.open('w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['case', 'b', 'az_label', 'el', 'S_hits'])
        for cid, bi in configs:
            for az, el in DIRS:
                w.writerow([cid, bi, az, el, Sh[(cid, bi, az, el)]])

    # ---------------------------------------------------------------- R_vis and selections
    placements = sorted({cid for cid, _ in configs})
    rows, sel_diff, shadow_qtie_obstructed = {}, 0, 0
    for cid in placements:
        E = [b for (c, b) in configs if c == cid and cand[(c, b)]['eligible'] == 'True']
        O = {b: int(cand[(cid, b)]['O_mesh_hits']) for b in E}
        dist = {b: float(cand[(cid, b)]['dist_start']) for b in E}
        for az, el in DIRS:
            S = {b: Sh[(cid, b, az, el)] for b in E}
            m = min(S.values()); A = [b for b in E if S[b] == m]
            clear = [b for b in E if O[b] == 0]
            shadow = min(E, key=lambda b: (S[b], b))
            full = min(clear, key=lambda b: (S[b], b)) if clear else None
            shadow_q = min(E, key=lambda b: (S[b], dist[b], b))
            sel_diff += shadow != full
            shadow_qtie_obstructed += O[shadow_q] > 0
            rows[(cid, az, el)] = dict(R_vis=sum(O[b] == 0 for b in A) / len(A), n_min=len(A), n_min_obstructed=sum(O[b] > 0 for b in A),
                                       min_S=m, min_S_clear=min((S[b] for b in clear), default=None),
                                       Pose=min(E, key=lambda b: (dist[b], b)), Occ=min(E, key=lambda b: (O[b], b)),
                                       Shadow=shadow, Full=full, S={b: S[b] for b in E}, O=O)
    Rmat = np.array([[rows[(cid, az, el)]['R_vis'] for cid in placements] for az, el in DIRS])     # 324 x 25
    mean_dir = Rmat.mean(1)
    below = [(cid, az, el) for (cid, az, el), r in rows.items() if r['R_vis'] < 1]
    per_pl = {}
    for cid, _, _ in below:
        per_pl[cid] = per_pl.get(cid, 0) + 1
    top4 = sorted(per_pl.items(), key=lambda kv: -kv[1])[:4]
    by_el = {el: float(np.mean([mean_dir[i] for i, (a, e) in enumerate(DIRS) if e == el])) for el in EL}
    az_below = {el: sorted(a for i, (a, e) in enumerate(DIRS) if e == el and mean_dir[i] < 1) for el in EL}
    single_obstructed = [dict(case=cid, az_label=az, el=el, min_S=r['min_S'], min_S_clear=r['min_S_clear'])
                         for (cid, az, el), r in sorted(rows.items()) if r['n_min'] == 1 and r['n_min_obstructed'] == 1]

    # minimum-S sets under the rendered lights G1 and S1 (archived S of exp4_mesh_candidates.csv)
    rendered = {}
    for L in ('G1', 'S1'):
        allc = [r for r in csv.DictReader(open(P.upstream('exp4', 'results/exp4_mesh_candidates.csv',
                                                          P.results('exp4', 'exp4_mesh_candidates.csv')))) if r['light'] == L]
        n_bad = 0
        for cid in placements:
            E = [r for r in allc if r['case'] == cid and r['eligible'] == 'True']
            m = min(float(r['S']) for r in E)
            n_bad += any(int(r['O_mesh_hits']) > 0 for r in E if float(r['S']) == m)
        rendered[L] = n_bad
    ex = rows[EXAMPLE]
    summary = dict(
        n_placements=len(placements), n_directions=len(DIRS), n_combinations=len(rows),
        directions=dict(az_labels=AZ, elevations=EL),
        mean_R_vis_by_direction=dict(min=round(float(mean_dir.min()), 4), max=round(float(mean_dir.max()), 4),
                                     overall_mean=round(float(Rmat.mean()), 4)),
        combinations_R_vis_below_1=dict(n=len(below), frac=round(len(below) / len(rows), 4),
                                        top4_placements=top4, top4_share=round(sum(v for _, v in top4) / len(below), 4)),
        mean_R_vis_by_elevation={str(k): round(v, 4) for k, v in by_el.items()},
        az_labels_with_mean_R_vis_below_1={str(k): v for k, v in az_below.items()},
        single_minimiser_obstructed=single_obstructed,
        rendered_lights_min_S_set_with_obstructed_member=rendered,
        shadow_vs_full_fixed_order_differ=sel_diff,
        shadow_joint_distance_tiebreak_obstructed=shadow_qtie_obstructed,
        table4_example=dict(case=EXAMPLE[0], az_label=EXAMPLE[1], el=EXAMPLE[2], O=ex['O'], S=ex['S'],
                            n_min=ex['n_min'], n_min_obstructed=ex['n_min_obstructed'],
                            Pose=ex['Pose'], Occ=ex['Occ'], Shadow=ex['Shadow'], Full=ex['Full']),
    )
    (out_dir / 'exp4_rvis_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('directions', 'single_minimiser_obstructed')}, indent=1))
    print('single obstructed minimiser:', single_obstructed)
    print('wrote', sweep_csv, 'and', out_dir / 'exp4_rvis_summary.json')


if __name__ == '__main__':
    main()
