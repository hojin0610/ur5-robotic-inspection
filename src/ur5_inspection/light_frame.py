# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `light_frame.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Common light-direction helper (fixes the parent-rotation bug WITHOUT hardcoding the +90deg matrix).
Derives the light EMISSION direction from the light's actual local-to-world transform.

CONVENTIONS (explicit):
 - USD GfMatrix4d is ROW-MAJOR and uses the ROW-VECTOR convention: a world vector = local_vector @ M_rot
   (translation lives in row 3; for directions we use only the 3x3 rotation block M[:3,:3]).
 - A UsdLux DistantLight EMITS along its own local -Z axis. So the world EMISSION direction (the way photons
   travel) = (0,0,-1) @ orthonormalized_rows(L2W[:3,:3]).   (verified vs the renderer: dot=1.0, see verify_light_frame.py)
 - The geometric shadow ray goes from a target-surface point p TOWARD THE LIGHT SOURCE, i.e. along -emission.
   We build the test segment as r0 = p - FAR*emission (r0 sits upstream, on the source side) to p; a robot
   between the source and p intersects this segment. So the proxy's ray direction `ld` must equal EMISSION.
 - Elevation is preserved by any pure-Z parent rotation (emission_z = -sin(el) regardless); only AZIMUTH is
   rotated by the parent. So a stated (az,el) renders a physically valid directional light at the intended
   elevation but at azimuth offset by the parent rotation (az label is in the /ur5 base frame, not world).
"""
import numpy as np


def _orthonormal_rows(R):
    return np.stack([R[i] / (np.linalg.norm(R[i]) + 1e-12) for i in range(3)])


def emission_dir_world(L2W):
    """World-space EMISSION direction of a light from its 4x4 local-to-world (row-vector/row-major).
    = local -Z mapped to world, scale-stripped. Works for ANY parent/own rotation."""
    M = np.asarray(L2W, float).reshape(4, 4)
    Rn = _orthonormal_rows(M[:3, :3])
    e = np.array([0.0, 0.0, -1.0]) @ Rn
    return e / (np.linalg.norm(e) + 1e-12)


def parent_rotation(parent_L2W):
    """Orthonormalized 3x3 rotation (row-vector convention) of a prim's parent, read from the stage (NOT hardcoded)."""
    M = np.asarray(parent_L2W, float).reshape(4, 4)
    return _orthonormal_rows(M[:3, :3])


def world_light_dir(az_el_to_dir_fn, az, el, parent_R):
    """Correct world emission direction for a DistantLight whose LOCAL orient = az_el_quat(az,el) and whose parent
    world rotation is parent_R: world_emission = az_el_to_dir(az,el) @ parent_R  (row-vector). Returns (emission,
    target_to_source). parent_R is READ from the actual scene, not hardcoded."""
    d_local = np.asarray(az_el_to_dir_fn(az, el), float)
    d_local = d_local / (np.linalg.norm(d_local) + 1e-12)
    emission = d_local @ parent_R
    emission = emission / (np.linalg.norm(emission) + 1e-12)
    return emission, -emission


if __name__ == '__main__':
    # Synthetic verification across DIFFERENT rotations (pure function, no stage): emission = (0,0,-1)@Rn.
    def Rx(t):
        c, s = np.cos(t), np.sin(t); return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])  # row-vector

    def Rz(t):
        c, s = np.cos(t), np.sin(t); return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    ok = True
    for t in [0.0, 0.5, -1.2, 2.0]:
        M = np.eye(4); M[:3, :3] = Rx(t)
        exp = np.array([0, np.sin(t), -np.cos(t)])
        got = emission_dir_world(M)
        ok &= np.allclose(got, exp, atol=1e-9)
    # with scale baked in (like the real camera/light), result must be unchanged (scale-stripped)
    M = np.eye(4); M[:3, :3] = Rz(0.7) * np.array([[0.2], [0.2], [0.05]]); got = emission_dir_world(M)
    exp = np.array([0, 0, -1.0]) @ Rz(0.7); ok &= np.allclose(got, exp / np.linalg.norm(exp), atol=1e-9)
    print('light_frame synthetic verification', 'PASSED' if ok else 'FAILED')
    assert ok
