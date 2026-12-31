# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `exp3_proxy.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Exp3 — reused box-corner shadow PROXY in world frame (numpy).

Reproduces case1_solver.compute_shadow_loss / point_light_solver.compute_point_shadow_loss
(squared-hinge ray-vs-capsule, worst of the 4 target top-face corners) but using the robot link
WORLD origins read from Isaac (exp3_fk_readout) and world target corners — so it is frame-consistent
with the render. Pure numpy; importable.
"""
import numpy as np

# capsule radii (case1_solver _R)
_RAD = {'base': 0.075, 'upper': 0.070, 'fore': 0.060, 'w1': 0.055, 'w2': 0.055, 'w3': 0.050}
SHADOW_MARGIN = 0.01
FAR = 5.0


def az_el_to_dir(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)], float)


def _seg_seg_dist(p0a, p1a, p0b, p1b, eps=1e-12):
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


def capsules_from_origins(P):
    """P = list of 7 link world origins [base, shoulder, upper_arm, forearm, w1, w2, w3]."""
    P = [np.asarray(p, float) for p in P]
    return [('base', P[0], P[1], _RAD['base']),
            ('upper', P[2], P[3], _RAD['upper']),
            ('fore', P[3], P[4], _RAD['fore']),
            ('w1', P[4], P[5], _RAD['w1']),
            ('w2', P[5], P[6], _RAD['w2']),
            ('w3', P[6], P[6], _RAD['w3'])]


def _ray_capsule_loss(ray0, ray1, caps, margin=SHADOW_MARGIN, skip=()):
    tot = 0.0
    for name, q0, q1, rad in caps:
        if name in skip:
            continue
        d = _seg_seg_dist(ray0, ray1, q0, q1)
        tot += max(0.0, rad + margin - d) ** 2
    return tot


def shadow_proxy(origins, corners, light, margin=SHADOW_MARGIN):
    """light = {'type':'distant','az','el'} or {'type':'sphere','pos':[x,y,z]}.
    Returns worst-corner squared-hinge shadow loss (0 = no link blocks any top corner)."""
    caps = capsules_from_origins(origins)
    per = []
    if light['type'] == 'distant':
        ld = az_el_to_dir(light['az'], light['el']); ld = ld / (np.linalg.norm(ld) + 1e-12)
        for c in corners:
            c = np.asarray(c, float)
            per.append(_ray_capsule_loss(c - FAR * ld, c, caps, margin))
    else:
        lp = np.asarray(light['pos'], float)
        for c in corners:
            c = np.asarray(c, float)
            per.append(_ray_capsule_loss(lp, c, caps, margin))
    return float(max(per))


def shadow_proxy_multi(origins, corners, lights, margin=SHADOW_MARGIN):
    """for a multi-light condition: the worst (max) single-light proxy (a shadow cast by ANY one
    light that is not optically filled — matches the prior 'evaluate with only the caster on' caveat)."""
    return max(shadow_proxy(origins, corners, lt, margin) for lt in lights)
