# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `tri_dist.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Vectorized segment<->triangle INTERSECTION (Moller-Trumbore, segment-clamped) and DISTANCE.
Correct physical 'does the light ray get blocked by this mesh' test (intersection) and the true
min surface distance when not intersecting. Replaces the vertex-min-distance proxy (which is an UPPER
bound on surface distance and can MISS a ray passing through a triangle interior far from vertices).
Pure numpy. Validation in __main__ includes the interior-pass example.
"""
import numpy as np


def seg_tris_intersect(p0, p1, V0, V1, V2, eps=1e-12):
    """boolean array: does segment [p0,p1] intersect each triangle (V0,V1,V2 are Nx3)?"""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = p1 - p0
    e1 = V1 - V0; e2 = V2 - V0
    h = np.cross(d, e2)                      # N x 3
    a = np.sum(e1 * h, axis=1)               # N
    par = np.abs(a) < eps
    f = np.where(par, 0.0, 1.0 / np.where(par, 1.0, a))
    s = p0 - V0                              # N x 3
    u = f * np.sum(s * h, axis=1)
    q = np.cross(s, e1)
    v = f * np.sum(d * q, axis=1)
    t = f * np.sum(e2 * q, axis=1)
    ok = (~par) & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t >= -1e-9) & (t <= 1 + 1e-9)
    return ok


def _seg_seg_dist_vec(a0, a1, B0, B1, eps=1e-12):
    """distance between fixed segment [a0,a1] and each segment [B0,B1] (Nx3). Vectorized Eberly."""
    d1 = a1 - a0                                   # 3
    d2 = B1 - B0                                   # N x 3
    r = a0 - B0                                     # N x 3
    a = float(d1 @ d1)
    e = np.sum(d2 * d2, axis=1)                     # N
    f = np.sum(d2 * r, axis=1)
    c = np.sum(d1 * r, axis=1)                      # = d1 . r  (broadcast)
    b = d2 @ d1                                     # N  (d1.d2)
    denom = a * e - b * b
    s = np.where(np.abs(denom) > eps, np.clip((b * f - c * e) / np.where(np.abs(denom) > eps, denom, 1.0), 0, 1), 0.0)
    safe_e = np.where(e > eps, e, 1.0)
    t = (b * s + f) / safe_e
    # reclamp
    tlt0 = t < 0; tgt1 = t > 1
    s = np.where(tlt0, np.clip(-c / a if a > eps else 0.0, 0, 1), s)
    s = np.where(tgt1, np.clip((b - c) / a if a > eps else 0.0, 0, 1), s)
    t = np.clip(t, 0, 1)
    t = np.where(e <= eps, 0.0, t)
    c1 = a0 + s[:, None] * d1
    c2 = B0 + t[:, None] * d2
    return np.linalg.norm(c1 - c2, axis=1)


def _pt_tris_dist(p, A, B, C):
    """distance from point p to each triangle (A,B,C Nx3) — vectorized Ericson closest-point."""
    p = np.asarray(p, float)
    ab = B - A; ac = C - A; ap = p - A
    d1 = np.sum(ab * ap, 1); d2 = np.sum(ac * ap, 1)
    bp = p - B; d3 = np.sum(ab * bp, 1); d4 = np.sum(ac * bp, 1)
    cp = p - C; d5 = np.sum(ab * cp, 1); d6 = np.sum(ac * cp, 1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc
    denom_safe = np.where(np.abs(denom) > 1e-20, denom, 1.0)
    v = vb / denom_safe; w = vc / denom_safe
    closest = A + v[:, None] * ab + w[:, None] * ac           # interior default
    # region A
    mA = (d1 <= 0) & (d2 <= 0); closest = np.where(mA[:, None], A, closest)
    # region B
    mB = (d3 >= 0) & (d4 <= d3); closest = np.where(mB[:, None], B, closest)
    # region C
    mC = (d6 >= 0) & (d5 <= d6); closest = np.where(mC[:, None], C, closest)
    # edge AB
    mAB = (vc <= 0) & (d1 >= 0) & (d3 <= 0) & ~mA & ~mB
    tAB = np.where((d1 - d3) != 0, d1 / np.where((d1 - d3) != 0, d1 - d3, 1.0), 0.0)
    cAB = A + tAB[:, None] * ab; closest = np.where(mAB[:, None], cAB, closest)
    # edge AC
    mAC = (vb <= 0) & (d2 >= 0) & (d6 <= 0) & ~mA & ~mC
    tAC = np.where((d2 - d6) != 0, d2 / np.where((d2 - d6) != 0, d2 - d6, 1.0), 0.0)
    cAC = A + tAC[:, None] * ac; closest = np.where(mAC[:, None], cAC, closest)
    # edge BC
    mBC = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0) & ~mB & ~mC
    denBC = (d4 - d3) + (d5 - d6)
    tBC = np.where(denBC != 0, (d4 - d3) / np.where(denBC != 0, denBC, 1.0), 0.0)
    cBC = B + tBC[:, None] * (C - B); closest = np.where(mBC[:, None], cBC, closest)
    return np.linalg.norm(p - closest, axis=1)


def seg_tris_distance(p0, p1, V0, V1, V2):
    """min distance from segment [p0,p1] to each triangle (0 where they intersect). Vectorized."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    inter = seg_tris_intersect(p0, p1, V0, V1, V2)
    dAB = _seg_seg_dist_vec(p0, p1, V0, V1)
    dBC = _seg_seg_dist_vec(p0, p1, V1, V2)
    dCA = _seg_seg_dist_vec(p0, p1, V2, V0)
    dP0 = _pt_tris_dist(p0, V0, V1, V2)
    dP1 = _pt_tris_dist(p1, V0, V1, V2)
    d = np.minimum.reduce([dAB, dBC, dCA, dP0, dP1])
    return np.where(inter, 0.0, d)


if __name__ == '__main__':
    import json
    # Triangle in z=0 plane, large, vertices far from center
    V0 = np.array([[-1.0, -1.0, 0.0]]); V1 = np.array([[1.0, -1.0, 0.0]]); V2 = np.array([[0.0, 1.5, 0.0]])
    # (1) ray passes through interior (0,0,0) far from all vertices -> intersect, dist 0
    inter1 = bool(seg_tris_intersect([0, 0, -1], [0, 0, 1], V0, V1, V2)[0])
    d1 = float(seg_tris_distance([0, 0, -1], [0, 0, 1], V0, V1, V2)[0])
    vtx_min1 = float(min(np.linalg.norm(np.array([0, 0, 0]) - v) for v in [V0[0], V1[0], V2[0]]))  # vertex-based (wrong) ~1.0
    # (2) ray parallel above plane at z=0.3 over interior -> no intersect, dist 0.3
    inter2 = bool(seg_tris_intersect([-0.5, 0, 0.3], [0.5, 0, 0.3], V0, V1, V2)[0])
    d2 = float(seg_tris_distance([-0.5, 0, 0.3], [0.5, 0, 0.3], V0, V1, V2)[0])
    # (3) ray far to the side -> dist ~ distance to nearest edge
    d3 = float(seg_tris_distance([3, 0, 0], [3, 0, 1], V0, V1, V2)[0])
    out = {'interior_pass_intersect': inter1, 'interior_pass_segtri_dist': round(d1, 6),
           'interior_pass_vertex_min_dist(WRONG_proxy)': round(vtx_min1, 4),
           'above_interior_intersect': inter2, 'above_interior_dist(expect 0.3)': round(d2, 4),
           'far_side_dist(expect ~2.0)': round(d3, 4)}
    print(json.dumps(out, indent=2))
    assert inter1 and d1 < 1e-9, 'interior pass must intersect (dist 0)'
    assert vtx_min1 > 0.9, 'vertex proxy wrongly reports ~1.0 for an interior-passing ray'
    assert (not inter2) and abs(d2 - 0.3) < 1e-6
    print('tri_dist validation PASSED (segment-triangle intersection/distance correct; vertex proxy shown wrong)')
