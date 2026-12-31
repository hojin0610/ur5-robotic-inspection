# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `geom_proxy.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Geometric shadow/occlusion proxy with PLUGGABLE segment distance (old buggy vs fixed).
Replicates exp3_proxy's box-corner squared-hinge ray-vs-capsule shadow loss (worst of 4 top-face
corners, max over lights), but lets us swap the distance function to isolate the degenerate-capsule fix.
Occlusion proxy = camera->corner ray vs capsules (skip w3,w2 like the original solver). NO render used.
"""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from seg_dist import seg_seg_dist_old, seg_seg_dist_fixed

_RAD = {'base': 0.075, 'upper': 0.070, 'fore': 0.060, 'w1': 0.055, 'w2': 0.055, 'w3': 0.050}
SHADOW_MARGIN = 0.01
FAR = 5.0


def az_el_to_dir(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)], float)


def capsules_from_origins(P):
    P = [np.asarray(p, float) for p in P]
    return [('base', P[0], P[1], _RAD['base']), ('upper', P[2], P[3], _RAD['upper']),
            ('fore', P[3], P[4], _RAD['fore']), ('w1', P[4], P[5], _RAD['w1']),
            ('w2', P[5], P[6], _RAD['w2']), ('w3', P[6], P[6], _RAD['w3'])]


def _ray_capsule_loss(ray0, ray1, caps, distfn, margin=SHADOW_MARGIN, skip=(), per_capsule=None):
    tot = 0.0
    for name, q0, q1, rad in caps:
        if name in skip:
            continue
        d = distfn(ray0, ray1, q0, q1)
        v = max(0.0, rad + margin - d) ** 2
        tot += v
        if per_capsule is not None:
            per_capsule[name] = max(per_capsule.get(name, 0.0), v)
    return tot


def shadow_proxy(origins, corners, light, distfn=seg_seg_dist_fixed, margin=SHADOW_MARGIN, per_capsule=None):
    caps = capsules_from_origins(origins)
    per = []
    if light['type'] == 'distant':
        ld = az_el_to_dir(light['az'], light['el']); ld = ld / (np.linalg.norm(ld) + 1e-12)
        for cnr in corners:
            cnr = np.asarray(cnr, float)
            per.append(_ray_capsule_loss(cnr - FAR * ld, cnr, caps, distfn, margin, per_capsule=per_capsule))
    else:
        lp = np.asarray(light['pos'], float)
        for cnr in corners:
            per.append(_ray_capsule_loss(lp, np.asarray(cnr, float), caps, distfn, margin, per_capsule=per_capsule))
    return float(max(per))


def shadow_proxy_multi(origins, corners, lights, distfn=seg_seg_dist_fixed, margin=SHADOW_MARGIN):
    return max(shadow_proxy(origins, corners, lt, distfn, margin) for lt in lights)


def occlusion_proxy(origins, corners, cam_pos, distfn=seg_seg_dist_fixed, margin=SHADOW_MARGIN, skip=('w3', 'w2')):
    """camera->corner sightline vs capsules, worst of 4 corners (skip w3,w2 = capsules at/near the lens)."""
    caps = capsules_from_origins(origins); cam = np.asarray(cam_pos, float)
    per = [_ray_capsule_loss(cam, np.asarray(cnr, float), caps, distfn, margin, skip=skip) for cnr in corners]
    return float(max(per))
