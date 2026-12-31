# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t15g_registration.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T15-GEOMETRY step 4a: registration test of a RECONSTRUCTED projection against the same-run M0/M1.
Criterion fixed beforehand in results/REGISTRATION_CRITERION_PRESTATED.md. Read-only on all inputs.
Two discrete fy hypotheses (H1 fy=fx, H2 fy from verticalAperture); no continuous fitting.
"""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sys.dont_write_bytecode = True
OUT = Path(ARCHIVE + '/T15_geometry_20261206')
T9 = Path(ARCHIVE + '/rev2_handoff_20261203/remaining_experiments_handoff/outputs/isaac/t9_full')
H_TARGET = 0.038471
W = H = 512
F, HAP, VAP = 18.14756, 20.955, 15.2908
CASES = {'h020_G1_b6': ('h020_G1', 6), 'h022_S1_b3': ('h022_S1', 3), 'h022_S1_b4': ('h022_S1', 4)}
from scipy import ndimage  # noqa: E402


def cam_extr(Tcol):
    R = Tcol[:3, :3].copy(); R = R / np.linalg.norm(R, axis=0, keepdims=True)  # strip prim scale
    return R, Tcol[:3, 3].copy()


def project(Pw, R, t, fx, fy):
    Pc = (Pw - t) @ R          # camera coords (columns of R = camera axes in world)
    x, y, z = Pc[:, 0], Pc[:, 1], -Pc[:, 2]   # USD camera looks -Z
    u = W / 2 + fx * x / z; v = H / 2 - fy * y / z
    return np.stack([u, v], 1), z


def poly_mask(uv):
    from scipy.spatial import ConvexHull
    hull = uv[ConvexHull(uv).vertices]
    im = Image.new('L', (W, H), 0); ImageDraw.Draw(im).polygon([tuple(p) for p in hull], fill=1)
    return np.array(im, bool), hull


def boundary(m):
    return m & ~ndimage.binary_erosion(m)


def main():
    out = {}
    for cid, (run, bi) in CASES.items():
        d = np.load(OUT / 'data' / f'{cid}_world_tris.npz'); z = np.load(T9 / f'{run}.npz')
        R, t = cam_extr(d['cam_world_col'])
        top = d['corners']; bot = top - np.array([0, 0, H_TARGET]); P8 = np.vstack([top, bot])
        m0 = z['m0']; m1 = z[f'b{bi}_m1']
        res = dict(run=run, branch=bi, m0_px=int(m0.sum()), m1_px=int(m1.sum()), m0_eq_m1_px=int((m0 == m1).sum()), m0_xor_m1_px=int((m0 ^ m1).sum()))
        fx = F / HAP * W
        for hyp, fy in (('H1_fy_eq_fx', fx), ('H2_fy_from_vAp', F / VAP * H)):
            uv, depth = project(P8, R, t, fx, fy)
            pm, hull = poly_mask(uv)
            iou = float((pm & m0).sum() / (pm | m0).sum())
            dt_poly = ndimage.distance_transform_edt(~boundary(pm))
            bd = dt_poly[boundary(m0)]
            ok = bool(iou >= 0.95 and np.median(bd) <= 1.5 and np.percentile(bd, 95) <= 3.0)
            # centroid offset diagnostic
            cy0, cx0 = ndimage.center_of_mass(m0); cyp, cxp = ndimage.center_of_mass(pm)
            res[hyp] = dict(fx=fx, fy=fy, iou=iou, bd_median_px=float(np.median(bd)), bd_p95_px=float(np.percentile(bd, 95)),
                            poly_px=int(pm.sum()), centroid_offset_px=[float(cxp - cx0), float(cyp - cy0)],
                            top_corners_uv=uv[:4].tolist(), depth_m=depth.tolist(), registered=ok)
            # overlay for visual check
            rgb = z['hid_rgb'][0].copy(); ov = Image.fromarray(rgb); dr = ImageDraw.Draw(ov)
            dr.polygon([tuple(p) for p in hull], outline=(255, 0, 0))
            dr.polygon([tuple(uv[i]) for i in (0, 1, 3, 2)], outline=(0, 255, 0))
            b0 = boundary(m0); arr = np.array(ov); arr[b0] = (255, 255, 0)
            Image.fromarray(arr).save(OUT / 'results' / f'registration_{cid}_{hyp}.png')
        out[cid] = res
        print(cid, {k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ('iou', 'bd_median_px', 'bd_p95_px', 'centroid_offset_px', 'registered')}) for k, v in res.items()})
    (OUT / 'results' / 'T15_registration.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
