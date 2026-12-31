# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t15g_dense_grids.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T15-GEOMETRY step 3: nested dense-grid sampling-miss diagnostic (NOT a new S definition).

Inputs (read-only): data/<case>_world_tris.npz produced by t15g_offline_extract.py (robot visual
triangles in world, stored oriented top corners, world emission e = az_el_to_dir @ R_parent),
data/offline_extract_log.json (9x9 flags that reproduced the stored S), and the ORIGINAL
tri_dist.py (loaded read-only, no bytecode written).

Same surface, same corner order, same bilinear map, same segment rule as the frozen S:
  p(u,v) = (1-u)(1-v)c00 + (1-u)v c01 + u(1-v)c10 + uv c11, u outer, v inner, us = linspace(0,1,N)
  blocked(p) = any(seg_tris_intersect(p - FAR*e, p, V0, V1, V2)), FAR = 5 m
Grids N = 9, 17, 33, 65 are nested (step 1/(N-1) halves each time) -> the original 81 points are
indices (8k/(N-1)*(N-1)/8) of every finer grid; we check exact coordinate equality and verdict.

Auxiliary diagnostic (reported separately, not used for any count): clearance(p) = min distance from
the segment to the robot triangles (tri_dist.seg_tris_distance, 0 if intersecting). Because the segment
translates rigidly with p, clearance is 1-Lipschitz in p; if clearance > cell half-diagonal at every
65x65 vertex, no blocking can exist anywhere on the face for this single emission direction.
"""
import sys, json, csv, hashlib, importlib.util, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np

sys.dont_write_bytecode = True
OUT = Path(ARCHIVE + '/T15_geometry_20261206')
E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
CASES = ['h020_G1_b6', 'h022_S1_b3', 'h022_S1_b4']
GRIDS = [9, 17, 33, 65]
FAR = 5.0
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']


def load_td():
    spec = importlib.util.spec_from_file_location('tri_dist', str(E4G / 'code' / 'tri_dist.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def grid_pts(corners, N):
    c00, c01, c10, c11 = [np.asarray(x, float) for x in corners]; us = np.linspace(0, 1, N)
    pts, uv = [], []
    for u in us:
        for v in us:
            pts.append((1 - u) * (1 - v) * c00 + (1 - u) * v * c01 + u * (1 - v) * c10 + u * v * c11); uv.append((u, v))
    return np.array(pts), np.array(uv)


def run_case(cid):
    td = load_td()
    d = np.load(OUT / 'data' / f'{cid}_world_tris.npz')
    V0, V1, V2, own = d['V0'], d['V1'], d['V2'], d['owner_link_index']
    corners = d['corners']; ems = d['emission']
    assert ems.shape[0] == 1, 'single light per case expected'
    e = ems[0]
    res = {}
    t0 = time.time()
    for N in GRIDS:
        pts, uv = grid_pts(corners, N)
        blk = np.zeros(len(pts), bool); clr = np.full(len(pts), np.nan); clr_link = np.full(len(pts), -1)
        nhit_tris = np.zeros(len(pts), int); hit_links = [''] * len(pts)
        for i, p in enumerate(pts):
            hit = td.seg_tris_intersect(p - FAR * e, p, V0, V1, V2)
            blk[i] = bool(hit.any()); nhit_tris[i] = int(hit.sum())
            if blk[i]:
                hit_links[i] = ';'.join(sorted({LINKS[k] for k in np.unique(own[hit])}))
            if N == 65:  # clearance only on the finest grid (superset of all others)
                dist = td.seg_tris_distance(p - FAR * e, p, V0, V1, V2)
                j = int(np.argmin(dist)); clr[i] = float(dist[j]); clr_link[i] = int(own[j])
        res[N] = dict(pts=pts, uv=uv, blk=blk, clr=clr, clr_link=clr_link, nhit=nhit_tris, hit_links=hit_links)
    return cid, res, corners, e, time.time() - t0


def main():
    log = json.loads((OUT / 'data' / 'offline_extract_log.json').read_text())
    with Pool(3) as pool:
        outs = pool.map(run_case, CASES)
    summary_rows = []; detail = {}
    for cid, res, corners, e, dt in outs:
        c00, c01, c10, c11 = [np.asarray(x, float) for x in corners]
        Lu = float(np.linalg.norm(c10 - c00)); Lv = float(np.linalg.norm(c01 - c00))
        flags81_stored = np.array(log['items'][cid]['flags_9x9'][0], bool)
        pts9 = res[9]['pts']
        # 9x9 recomputed here must equal the extraction-run flags
        same9 = bool(np.array_equal(res[9]['blk'], flags81_stored))
        for N in GRIDS:
            r = res[N]; step = (N - 1) // 8
            idx81 = np.array([iu * step * N + iv * step for iu in range(9) for iv in range(9)])
            coord_maxdiff = float(np.abs(r['pts'][idx81] - pts9).max())
            uv_exact = bool(np.array_equal(r['uv'][idx81], res[9]['uv']))
            verdict_same = bool(np.array_equal(r['blk'][idx81], flags81_stored))
            nb = int(r['blk'].sum()); den = N * N
            bu = r['uv'][r['blk']]
            row = dict(case=cid, grid=f'{N}x{N}', N=N, denominator=den, blocked=nb, ratio=nb / den,
                       orig81_blocked_in_this_grid=int(r['blk'][idx81].sum()),
                       orig81_coord_maxdiff_m=coord_maxdiff, orig81_uv_exact=uv_exact,
                       orig81_same_verdict_as_stored_9x9=verdict_same,
                       new_points_blocked=int(nb - r['blk'][idx81].sum()),
                       blocked_u_min=float(bu[:, 0].min()) if nb else '', blocked_u_max=float(bu[:, 0].max()) if nb else '',
                       blocked_v_min=float(bu[:, 1].min()) if nb else '', blocked_v_max=float(bu[:, 1].max()) if nb else '',
                       blocked_links=';'.join(sorted({l for l, b in zip(r['hit_links'], r['blk']) if b for l in l.split(';')})) if nb else '',
                       cell_u_m=Lu / (N - 1), cell_v_m=Lv / (N - 1))
            if N == 65:
                hd = 0.5 * np.hypot(Lu / 64, Lv / 64)
                row.update(min_clearance_m=float(np.nanmin(r['clr'])),
                           min_clearance_link=LINKS[int(r['clr_link'][int(np.nanargmin(r['clr']))])],
                           cell_half_diag_m=float(hd),
                           lipschitz_cover_certified=bool(np.nanmin(r['clr']) > hd))
            summary_rows.append(row)
            # per-point CSV in target-surface coordinates
            with open(OUT / 'results' / f'points_{cid}_{N}x{N}.csv', 'w', newline='') as f:
                w = csv.writer(f)
                hdr = ['iu', 'iv', 'u', 'v', 's_m_along_c00_c10', 't_m_along_c00_c01', 'x', 'y', 'z', 'blocked', 'n_hit_tris', 'hit_links', 'in_original_81']
                if N == 65: hdr += ['clearance_m', 'clearance_link']
                w.writerow(hdr)
                set81 = set(idx81.tolist())
                for i, (p, (u, v)) in enumerate(zip(r['pts'], r['uv'])):
                    rowp = [i // N, i % N, f'{u:.6f}', f'{v:.6f}', f'{u * Lu:.6f}', f'{v * Lv:.6f}',
                            f'{p[0]:.8f}', f'{p[1]:.8f}', f'{p[2]:.8f}', int(r['blk'][i]), int(r['nhit'][i]), r['hit_links'][i], int(i in set81)]
                    if N == 65: rowp += [f'{r["clr"][i]:.6f}', LINKS[int(r['clr_link'][i])]]
                    w.writerow(rowp)
        detail[cid] = dict(edge_len_c00_c10_m=Lu, edge_len_c00_c01_m=Lv, emission_world=e.tolist(),
                           recomputed_9x9_equals_extract_flags=same9, runtime_s=round(dt, 1))
    keys = list(summary_rows[0].keys()) + ['min_clearance_m', 'min_clearance_link', 'cell_half_diag_m', 'lipschitz_cover_certified']
    keys = list(dict.fromkeys(keys))
    with open(OUT / 'results' / 'T15_geometry_grid_results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=''); w.writeheader(); [w.writerow(r) for r in summary_rows]
    (OUT / 'results' / 'T15_geometry_grid_results.json').write_text(json.dumps(dict(summary=summary_rows, per_case=detail,
        rule='same corners/order/bilinear map/FAR/Moller-Trumbore as frozen S; dense grids are a sampling-miss diagnostic only; S stays 9x9',
        clearance_note='clearance = min segment-triangle distance (tri_dist.seg_tris_distance), auxiliary; 1-Lipschitz in p -> cover certificate if min clearance > 65x65 cell half-diagonal; single emission direction only (DistantLight inputs:angle=1 deg is not modeled by S)'),
        indent=1))
    for r in summary_rows: print({k: r[k] for k in ['case', 'grid', 'blocked', 'denominator', 'orig81_same_verdict_as_stored_9x9', 'orig81_coord_maxdiff_m'] + (['min_clearance_m', 'min_clearance_link', 'cell_half_diag_m', 'lipschitz_cover_certified'] if r['N'] == 65 else [])})
    print(detail)


if __name__ == '__main__':
    main()
