# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `seg_dist.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Segment-segment distance: OLD (buggy, exact copy from exp3_proxy._seg_seg_dist) vs FIXED,
with a brute-force reference. Used to verify/repair the degenerate-capsule (zero-length segment) bug.

Fix scope: ONLY correct the distance when one or both segments degenerate to a point (point->segment /
point->point). The general (both-proper) branch is the original Eberly code, UNCHANGED (regression-tested).
"""
import numpy as np


def seg_seg_dist_old(p0a, p1a, p0b, p1b, eps=1e-12):
    """EXACT copy of inspection_exp3_shadow_20261031/code/exp3_proxy._seg_seg_dist (buggy for e~0)."""
    p0a = np.asarray(p0a, float); p1a = np.asarray(p1a, float); p0b = np.asarray(p0b, float); p1b = np.asarray(p1b, float)
    d1 = p1a - p0a; d2 = p1b - p0b; r = p0a - p0b
    a = d1 @ d1; e = d2 @ d2; f = d2 @ r; c = d1 @ r; b = d1 @ d2
    denom = a * e - b * b
    s = np.clip((b * f - c * e) / denom, 0, 1) if abs(denom) > eps else 0.0
    t_unc = (b * s + f) / e if e > eps else 0.0
    if t_unc < 0:
        t = 0.0; s = np.clip(-c / a, 0, 1) if a > eps else 0.0
    elif t_unc > 1:
        t = 1.0; s = np.clip((b - c) / a, 0, 1) if a > eps else 0.0
    else:
        t = t_unc
    c1 = p0a + s * d1; c2 = p0b + t * d2
    return float(np.linalg.norm(c1 - c2))


def seg_seg_dist_fixed(p0a, p1a, p0b, p1b, eps=1e-12):
    """Correct min distance between segments [p0a,p1a] and [p0b,p1b], incl. degenerate (point) segments."""
    p0a = np.asarray(p0a, float); p1a = np.asarray(p1a, float); p0b = np.asarray(p0b, float); p1b = np.asarray(p1b, float)
    d1 = p1a - p0a; d2 = p1b - p0b; r = p0a - p0b
    a = d1 @ d1; e = d2 @ d2; f = d2 @ r; c = d1 @ r; b = d1 @ d2
    # --- degenerate handling (the fix) ---
    if a <= eps and e <= eps:            # both segments are points
        return float(np.linalg.norm(r))
    if a <= eps:                          # segment A is a point -> project A onto B
        t = np.clip(f / e, 0.0, 1.0); s = 0.0
    elif e <= eps:                        # segment B is a point -> project B onto A
        s = np.clip(-c / a, 0.0, 1.0); t = 0.0
    else:                                 # general case (original Eberly, unchanged)
        denom = a * e - b * b
        s = np.clip((b * f - c * e) / denom, 0.0, 1.0) if abs(denom) > eps else 0.0
        t_unc = (b * s + f) / e
        if t_unc < 0:
            t = 0.0; s = np.clip(-c / a, 0.0, 1.0)
        elif t_unc > 1:
            t = 1.0; s = np.clip((b - c) / a, 0.0, 1.0)
        else:
            t = t_unc
    c1 = p0a + s * d1; c2 = p0b + t * d2
    return float(np.linalg.norm(c1 - c2))


def seg_seg_dist_brute(p0a, p1a, p0b, p1b, n=2001):
    """Trusted reference by dense grid over both parameters (O(n) via per-point projection)."""
    p0a = np.asarray(p0a, float); p1a = np.asarray(p1a, float); p0b = np.asarray(p0b, float); p1b = np.asarray(p1b, float)
    ts = np.linspace(0, 1, n)
    A = p0a + np.outer(ts, p1a - p0a)      # n x 3
    B = p0b + np.outer(ts, p1b - p0b)
    # min over all pairs: for each point on A, distance to segment B (projected), take min
    dB = p1b - p0b; eB = dB @ dB
    best = np.inf
    for pa in A:
        if eB <= 1e-15:
            d = np.linalg.norm(pa - p0b)
        else:
            u = np.clip((pa - p0b) @ dB / eB, 0, 1)
            d = np.linalg.norm(pa - (p0b + u * dB))
        best = min(best, d)
    return float(best)


if __name__ == '__main__':
    import json
    rng = np.random.default_rng(0)
    cases = []
    # 1) the reported example
    cases.append(('reported_example', [-1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]))
    # 2) segment B degenerate (point) at various offsets
    cases.append(('B_point_on_A', [-1, 0, 0], [1, 0, 0], [0.3, 0, 0], [0.3, 0, 0]))
    cases.append(('B_point_off_A', [-1, 0, 0], [1, 0, 0], [0.3, 0.2, 0], [0.3, 0.2, 0]))
    cases.append(('B_point_beyond_end', [-1, 0, 0], [1, 0, 0], [2.0, 0.1, 0], [2.0, 0.1, 0]))
    # 3) segment A degenerate
    cases.append(('A_point', [0.2, 0.1, 0], [0.2, 0.1, 0], [-1, 0, 0], [1, 0, 0]))
    # 4) both points
    cases.append(('both_points', [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0, 0, 0], [0, 0, 0]))
    # 5) proper: internal crossing
    cases.append(('internal_cross', [-1, 0, 0], [1, 0, 0], [0, -1, 0.0], [0, 1, 0.0]))
    # 6) proper: endpoint-nearest
    cases.append(('endpoint_nearest', [0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 0]))
    # 7) proper: parallel
    cases.append(('parallel', [0, 0, 0], [1, 0, 0], [0, 0.5, 0], [1, 0.5, 0]))
    # 8) proper: near-parallel
    cases.append(('near_parallel', [0, 0, 0], [1, 0, 0], [0, 0.5, 0], [1.0, 0.5000001, 0]))
    # 9) skew lines in 3D
    cases.append(('skew_3d', [0, 0, 0], [1, 0, 0], [0.5, -1, 1], [0.5, 1, 1]))
    # 10) random proper segments (regression vs brute)
    for i in range(30):
        cases.append((f'rand_{i}', rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)))
    rows = []
    max_fixed_err = 0.0; n_old_wrong = 0
    for name, a0, a1, b0, b1 in cases:
        ref = seg_seg_dist_brute(a0, a1, b0, b1)
        old = seg_seg_dist_old(a0, a1, b0, b1)
        fix = seg_seg_dist_fixed(a0, a1, b0, b1)
        ferr = abs(fix - ref); oerr = abs(old - ref)
        max_fixed_err = max(max_fixed_err, ferr)
        if oerr > 1e-3:
            n_old_wrong += 1
        rows.append({'case': name, 'ref': round(ref, 6), 'old': round(old, 6), 'fixed': round(fix, 6),
                     'old_err': round(oerr, 6), 'fixed_err': round(ferr, 6), 'old_wrong': oerr > 1e-3})
    # smoothness/finite-diff gradient of FIXED in a smooth (general) region
    base = (np.array([0., 0, 0]), np.array([1., 0, 0]), np.array([0.3, 0.5, 0.2]), np.array([0.7, 0.5, 0.2]))
    h = 1e-6
    g = []
    for k in range(3):
        bp = [x.copy() for x in base]; bp[2] = bp[2].copy(); bp[2][k] += h
        bm = [x.copy() for x in base]; bm[2] = bm[2].copy(); bm[2][k] -= h
        g.append((seg_seg_dist_fixed(*bp) - seg_seg_dist_fixed(*bm)) / (2 * h))
    out = {'max_fixed_abs_err_vs_brute': round(max_fixed_err, 8),
           'n_cases': len(cases), 'n_old_wrong': n_old_wrong,
           'fixed_finite_diff_grad_smooth_region': [round(x, 4) for x in g],
           'rows': rows}
    from pathlib import Path
    (Path(__file__).resolve().parents[2] / 'outputs' / 'seg_dist_test.json').write_text(json.dumps(out, indent=2) + '\n')
    print('max |fixed - brute| =', out['max_fixed_abs_err_vs_brute'], '| n_cases', len(cases), '| OLD wrong in', n_old_wrong, 'cases')
    for r in rows:
        if r['old_wrong'] or r['fixed_err'] > 1e-4:
            print(f"  {r['case']:18s} ref={r['ref']:.4f} old={r['old']:.4f}(err{r['old_err']:.3f}{' WRONG' if r['old_wrong'] else ''}) fixed={r['fixed']:.4f}(err{r['fixed_err']:.5f})")
    print('fixed finite-diff grad (smooth region):', out['fixed_finite_diff_grad_smooth_region'])
    print('wrote results/seg_dist_test.json')
