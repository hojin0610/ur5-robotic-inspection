# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t15p_analyze.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T15-PILOT rerun analysis (criteria fixed in RERUN_PLAN_PRESTATED.md, 2026-12-06, before any data).

Per mode (A = RealTimePathTracing, B = PathTracing), everything from the SAME session only:
  0. image metrics (Exp3/4 definitions, original `combine` copied verbatim): M0/M1, V, D, tau  (b6 target, b3 control)
  1. AOV return-value check
  2. AOV closure: sum(components) vs HdrColor on robot-hidden frames inside M0 (median rel. diff <= 5 %, p95 <= 15 %)
  3. positive control b3: in geometric-shadow top-face pixels of R_b3:
       median(dDirect) > 10 * eta_direct(baseline p99)  AND  mean(dDirect)/mean(dHdr) >= 0.5
  4. baseline repeat variability eta per AOV (p99 over region of max_i |y_i - mean|, robot hidden reps)
  5. registration with the session's own CameraParams + actually loaded target mesh:
       IoU >= 0.95, median boundary distance <= 1.5 px, p95 <= 3 px; top/side split from mesh normals (n_z >= 0.9),
       cross-checked with PtWorldNormal where available.
  6. b6 component deltas (hidden - present) in R_b6, split top/side only if (5) passes.
"""
import sys, json, hashlib, importlib.util
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
spec = importlib.util.spec_from_file_location('tri_dist', str(E4G / 'code' / 'tri_dist.py')); TD = importlib.util.module_from_spec(spec); spec.loader.exec_module(TD)
from scipy import ndimage  # noqa: E402

W = H = 512
WL = np.array([0.2126, 0.7152, 0.0722], np.float32)
DARKEN_FLOOR, MIN_OVERLAP_PX, MIN_ROBOT_PX = 0.03, 500, 200   # isaac_c5_session constants
COMPONENTS = {'B2': {'direct': ['PtDirectIllumation'], 'indirect': ['PtGlobalIllumination'], 'reflections': ['PtReflections'],
                     'refractions': ['PtRefractions'], 'self': ['PtSelfIllumination'], 'background': ['PtBackground']},
              'A': {'direct': ['DirectDiffuse', 'DirectSpecular'], 'indirect': ['IndirectDiffuse'], 'reflections': ['Reflections']},
              'B': {'direct': ['PtDirectIllumation'], 'indirect': ['PtGlobalIllumination'], 'reflections': ['PtReflections'],
                    'refractions': ['PtRefractions'], 'self': ['PtSelfIllumination'], 'background': ['PtBackground']}}


def lum(rgb):  # isaac_c5_session.lum (verbatim)
    x = np.asarray(rgb, np.float32)[:, :, :3] / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def combine(m0, y0s, eh, hs, m1, y1s, ev, vs):  # isaac_c5_session.combine (verbatim)
    y0, y1 = y0s.mean(0), y1s.mean(0)
    seg_ok = hs and vs; ov = (m0 & m1) if (m0 is not None and m1 is not None) else None; opx = int(ov.sum()) if ov is not None else 0
    st = 'ok'
    if not seg_ok:
        st = 'bad_seg'
    elif ev is None or ev < MIN_ROBOT_PX:
        st = 'robot_not_in_ext'
    elif eh != 0:
        st = 'stale_toggle'
    elif opx < MIN_OVERLAP_PX:
        st = 'insufficient_overlap'
    elif m1 is not None and int(m1.sum()) > MIN_OVERLAP_PX and opx < 0.8 * int(m1.sum()):
        st = 'stale_target_mismatch'
    V = float(opx / m0.sum()) if (m0 is not None and m0.any()) else None
    res = {'measurable': st == 'ok', 'status': st, 'V': V, 'overlap_px': opx, 'm1_px': int(m1.sum()) if m1 is not None else None}
    if st == 'ok':
        noise = float(np.percentile(np.maximum(np.max(np.abs(y0s - y0), 0), np.max(np.abs(y1s - y1), 0))[ov], 99)); tau = max(DARKEN_FLOOR, 3 * noise)
        res.update({'tau': tau, 'noise_p99': noise, 'darkening': float((ov & ((y0 - y1) > tau)).sum() / opx)})
    else:
        res.update({'tau': None, 'noise_p99': None, 'darkening': None})
    return res


def aovY(arr):  # (R,H,W,4) float16 linear -> (R,H,W) luminance float64
    return np.asarray(arr, np.float64)[..., :3] @ WL.astype(np.float64)


def eta(stack, region):  # Exp3/4 eta: p99 over region of max_i |y_i - mean|
    return float(np.percentile(np.max(np.abs(stack - stack.mean(0)), 0)[region], 99)) if region.any() else None


def cam_mats(cp):
    V = np.array(cp['cameraViewTransform'], float).reshape(4, 4); P = np.array(cp['cameraProjection'], float).reshape(4, 4)
    return V, P


def project(Pw, V, P):
    ph = np.c_[Pw, np.ones(len(Pw))] @ V @ P
    ndc = ph[:, :3] / ph[:, 3:4]
    return np.stack([(ndc[:, 0] + 1) / 2 * W, (1 - ndc[:, 1]) / 2 * H], 1), 1.0 / ph[:, 3], ph[:, 3]   # 1/w is affine in screen space; larger = closer


def raster(tris_uv, tris_z, labels):
    """z-buffer rasterization at pixel centres. returns coverage mask, label image (-1 none)."""
    zbuf = np.full((H, W), -np.inf); lab = np.full((H, W), -1, int)   # stores 1/w (max = front-most)
    for (a, b, c), (za, zb, zc), L in zip(tris_uv, tris_z, labels):
        x0, x1 = int(max(0, np.floor(min(a[0], b[0], c[0]) - 0.5))), int(min(W - 1, np.ceil(max(a[0], b[0], c[0]))))
        y0, y1 = int(max(0, np.floor(min(a[1], b[1], c[1]) - 0.5))), int(min(H - 1, np.ceil(max(a[1], b[1], c[1]))))
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        l1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
        l2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
        l3 = 1 - l1 - l2
        inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not inside.any():
            continue
        z = l1 * za + l2 * zb + l3 * zc   # NDC z is affine in screen space
        sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]; sub_l = lab[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (z > sub_z)
        sub_z[upd] = z[upd]; sub_l[upd] = L
    return np.isfinite(zbuf), lab


def boundary(m):
    return m & ~ndimage.binary_erosion(m)


def registration(m0, cp, tmesh):
    V, P = cam_mats(cp)
    cam_from_view = np.linalg.inv(V)   # row-vector convention: inv(view) = camera-to-world
    tris_uv, tris_z, labels = [], [], []
    allP = []
    for k in sorted({kk.split('_')[0] for kk in tmesh.files}):
        Pw = tmesh[f'{k}_points_world']; fvc = tmesh[f'{k}_fvc']; fvi = tmesh[f'{k}_fvi']; allP.append(Pw)
        uv, z, w = project(Pw, V, P)
        cen = Pw.mean(0); off = 0
        for c in fvc:
            idx = fvi[off:off + c]; off += c
            for j in range(1, c - 1):
                t = [idx[0], idx[j], idx[j + 1]]
                n = np.cross(Pw[t[1]] - Pw[t[0]], Pw[t[2]] - Pw[t[0]]); nn = np.linalg.norm(n)
                if nn < 1e-15:
                    continue
                n = n / nn
                if np.dot(n, Pw[t].mean(0) - cen) < 0:
                    n = -n
                tris_uv.append(uv[t]); tris_z.append(z[t]); labels.append(1 if n[2] >= 0.9 else 0)
    cover, lab = raster(tris_uv, tris_z, labels)
    inter = (cover & m0).sum(); union = (cover | m0).sum()
    dt = ndimage.distance_transform_edt(~boundary(cover)); bd = dt[boundary(m0)]
    if bd.size == 0:
        bd = np.array([np.inf])   # empty M0 -> registration cannot pass
    res = dict(iou=float(inter / union), bd_median_px=float(np.median(bd)), bd_p95_px=float(np.percentile(bd, 95)),
               mesh_px=int(cover.sum()), m0_px=int(m0.sum()), n_tris=len(labels), n_top_tris=int(sum(labels)),
               view_inverse_translation=cam_from_view[3, :3].tolist())
    res['registered'] = bool(res['iou'] >= 0.95 and res['bd_median_px'] <= 1.5 and res['bd_p95_px'] <= 3.0)
    return res, cover, lab, V, P


def plane_points(V, P, z_plane, pix):
    """back-project pixel centres (rows, cols) onto world plane z=z_plane."""
    VP = V @ P; inv = np.linalg.inv(VP)
    x = (pix[1] + 0.5) / W * 2 - 1; y = 1 - (pix[0] + 0.5) / H * 2
    near = np.c_[x, y, np.full_like(x, 0.3), np.ones_like(x)] @ inv; far = np.c_[x, y, np.full_like(x, 0.7), np.ones_like(x)] @ inv  # two finite depths on the pixel ray
    near = near[:, :3] / near[:, 3:4]; far = far[:, :3] / far[:, 3:4]
    d = far - near; t = (z_plane - near[:, 2]) / d[:, 2]
    return near + t[:, None] * d


def grid_flags(corners, e, tris, N=65):
    c00, c01, c10, c11 = [np.asarray(x, float) for x in corners]; us = np.linspace(0, 1, N)
    V0, V1, V2 = tris['V0'], tris['V1'], tris['V2']; fl = np.zeros((N, N), bool)
    for i, u in enumerate(us):
        for j, v in enumerate(us):
            p = (1 - u) * (1 - v) * c00 + (1 - u) * v * c01 + u * (1 - v) * c10 + u * v * c11
            fl[i, j] = bool(TD.seg_tris_intersect(p - 5.0 * e, p, V0, V1, V2).any())
    return fl


def uv_of(points, corners):  # inverse of the bilinear map for a planar parallelogram (bbox top face)
    c00, c01, c10 = [np.asarray(x, float) for x in corners[:3]]
    A = np.stack([c10 - c00, c01 - c00], 1)[:2]; rel = (points - c00)[:, :2]
    return np.linalg.solve(A, rel.T).T


def analyze_mode(mode):
    D = RUN / 'raw' / f'mode{mode}'
    meta = json.loads((D / 'session.json').read_text())
    out = dict(mode=mode, session_status=meta.get('status'), settings_mismatches=meta.get('settings_mismatches'),
               attach_errors=meta.get('attach_errors'), settings_readback=meta.get('settings_readback'),
               settings_readback_end=meta.get('settings_readback_end'), lights_inventory=meta.get('lights_inventory'),
               distant_light_readback=meta.get('distant_light_readback'), branch_geometry=meta.get('branch_geometry'))
    if meta.get('status') != 'ok':
        out['verdict'] = 'UNVERIFIED (session error)'; out['error'] = meta.get('error'); return out
    C = {k: np.load(D / f'{k}.npz') for k in ('present_b6', 'present_b3', 'hidden_b3', 'hidden_b6')}
    tmesh = np.load(D / 'target_mesh.npz')
    aov_names = sorted({k[4:] for k in C['hidden_b6'].files if k.startswith('aov_')})
    out['aovs_returned'] = aov_names
    # ---- 0. image metrics per branch (hidden at the SAME pose as the branch)
    img = {}
    for b in (6, 3):
        h, p = C[f'hidden_b{b}'], C[f'present_b{b}']
        m0, m1 = h['tmask'][0], p['tmask'][0]
        y0s = np.stack([lum(x) for x in h['rgb']]); y1s = np.stack([lum(x) for x in p['rgb']])
        r = combine(m0, y0s, int(h['ext_robot_px'][0]), bool(h['tmask'][0].any()), m1, y1s, int(p['ext_robot_px'][0]), bool(p['tmask'][0].any()))
        r2 = combine(m0, y0s[:2], int(h['ext_robot_px'][0]), True, m1, y1s[:2], int(p['ext_robot_px'][0]), True)
        r.update(m0_px=int(m0.sum()), reps=len(y0s), D_first2reps=r2['darkening'], tau_first2reps=r2['tau'],
                 m0_rep_consistency_px=[int((x ^ m0).sum()) for x in h['tmask']], m1_rep_consistency_px=[int((x ^ m1).sum()) for x in p['tmask']])
        img[b] = r
    out['image_metrics'] = img
    # ---- 1. AOV return values
    ret = {}
    for nm in aov_names:
        a = C['hidden_b6'][f'aov_{nm}']; m0 = C['hidden_b6']['tmask'][0]
        ok_shape = a.ndim == 4 and a.shape[1:3] == (H, W)
        finite = float(np.isfinite(a).mean()) if a.size else 0.0
        y = aovY(a) if ok_shape else None
        ret[nm] = dict(shape=list(a.shape), dtype=str(a.dtype), finite_frac=finite,
                       m0_mean=float(y[:, m0].mean()) if ok_shape else None, m0_std=float(y[:, m0].std()) if ok_shape else None,
                       all_zero=bool(ok_shape and np.all(y[:, m0] == 0)))
        ret[nm]['valid_return'] = bool(ok_shape and finite == 1.0 and not ret[nm]['all_zero'] and ret[nm]['m0_std'] > 0)
    out['aov_return'] = ret
    comps = {k: [n for n in v] for k, v in COMPONENTS[mode].items()}
    have_all = bool(ret.get('HdrColor', {}).get('valid_return')) and all(ret.get(n, {}).get('valid_return') for v in comps.values() for n in v)
    out['components_all_valid_return'] = have_all
    # ---- 2. closure on hidden frames (both poses), inside M0
    clo = {}
    if have_all:
        rel_all = []
        for b in (6, 3):
            h = C[f'hidden_b{b}']; m0 = h['tmask'][0]
            hdr = aovY(h['aov_HdrColor']); s = sum(aovY(h[f'aov_{n}']) for v in comps.values() for n in v)
            rel = np.abs(s - hdr)[:, m0] / np.maximum(np.abs(hdr[:, m0]), 1e-12); rel_all.append(rel.ravel())
            clo[f'hidden_b{b}'] = dict(median_rel=float(np.median(rel)), p95_rel=float(np.percentile(rel, 95)),
                                     mean_hdr=float(hdr[:, m0].mean()), mean_sum=float(s[:, m0].mean()),
                                     per_component_mean={n: float(aovY(h[f'aov_{n}'])[:, m0].mean()) for v in comps.values() for n in v})
        rel = np.concatenate(rel_all)
        clo['median_rel'] = float(np.median(rel)); clo['p95_rel'] = float(np.percentile(rel, 95))
        clo['pass'] = bool(clo['median_rel'] <= 0.05 and clo['p95_rel'] <= 0.15)
    else:
        clo['pass'] = False; clo['reason'] = 'HdrColor or a component AOV not returned / invalid (criterion 1 failed)'
    out['closure'] = clo
    # ---- 5. registration (needed for region definitions)
    reg = {}; regions = {}
    corners = meta['target_top_corners_bbox']; z_top = float(np.mean([c[2] for c in corners]))
    e = None
    for L in (meta.get('lights_inventory') or []):
        if isinstance(L, dict) and L.get('path') == '/ur5/DistantLight':
            e = np.array(L['world_minusZ_dir'], float)
    out['distant_emission_world_session'] = e.tolist() if e is not None else None
    for b in (6, 3):
        h = C[f'hidden_b{b}']; cps = json.loads((D / 'session.json').read_text())[f'hidden_b{b}']['camera_params']
        cp = cps[0]
        r, cover, lab, V, P = registration(h['tmask'][0], cp, tmesh)
        r['camera_params_constant_across_reps'] = bool(all(np.allclose(np.array(c['cameraViewTransform']), np.array(cp['cameraViewTransform']), atol=1e-6) for c in cps))
        cpp = json.loads((D / 'session.json').read_text())[f'present_b{b}']['camera_params'][0]
        Vp, _ = cam_mats(cpp); r['present_vs_hidden_view_maxdiff'] = float(np.abs(Vp - V).max())
        R = h['tmask'][0] & C[f'present_b{b}']['tmask'][0]
        top = (lab == 1) & R; side = (lab == 0) & R
        r.update(R_px=int(R.sum()), R_top_px=int(top.sum()), R_side_px=int(side.sum()), R_unlabelled_px=int((R & (lab < 0)).sum()))
        if 'PtWorldNormal' in ret and ret['PtWorldNormal']['valid_return']:
            nz = np.asarray(h['aov_PtWorldNormal'][0], float)[..., 2]
            r['top_vs_PtWorldNormal_agreement_in_R'] = float(((nz >= 0.9) == (lab == 1))[R].mean())
        if r['registered'] and e is not None:
            tris = np.load(D / f'robot_tris_b{b}.npz')
            fl = grid_flags(corners, e, tris); r['grid65_blocked'] = int(fl.sum())
            pix = np.nonzero(top); pts = plane_points(V, P, z_top, pix); uv = uv_of(pts, corners)
            iu = np.clip(np.rint(uv[:, 0] * 64), 0, 64).astype(int); iv = np.clip(np.rint(uv[:, 1] * 64), 0, 64).astype(int)
            blk = np.zeros((H, W), bool); blk[pix] = fl[iu, iv]
            r['R_top_geom_blocked_px'] = int(blk.sum())
            regions[b] = dict(R=R, top=top, side=side, blocked=blk)
        else:
            regions[b] = dict(R=R, top=None, side=None, blocked=None)
        reg[b] = r
    out['registration'] = reg
    # ---- 4. baseline repeat variability (robot hidden), per AOV, in R
    base = {}
    for b in (6, 3):
        h = C[f'hidden_b{b}']; R = regions[b]['R']
        base[b] = {nm: eta(aovY(h[f'aov_{nm}']), R) for nm in aov_names if ret[nm]['valid_return'] and nm not in ('PtWorldNormal', 'PtWorldPos')}
        base[b]['LDR_lum'] = eta(np.stack([lum(x) for x in h['rgb']]), R)
    out['baseline_eta'] = base

    def comp_stack(cond, key):
        return sum(aovY(C[cond][f'aov_{n}']) for n in comps[key])
    # ---- 3. positive control b3
    pc = {}
    if have_all and regions[3]['blocked'] is not None and regions[3]['blocked'].any():
        G = regions[3]['blocked']
        dH = aovY(C['hidden_b3']['aov_HdrColor']).mean(0) - aovY(C['present_b3']['aov_HdrColor']).mean(0)
        dDir = comp_stack('hidden_b3', 'direct').mean(0) - comp_stack('present_b3', 'direct').mean(0)
        eta_dir = eta(comp_stack('hidden_b3', 'direct'), G)
        pc = dict(region_px=int(G.sum()), median_dDirect=float(np.median(dDir[G])), eta_direct=eta_dir,
                  ratio_to_eta=float(np.median(dDir[G]) / eta_dir) if eta_dir else None,
                  mean_dDirect=float(dDir[G].mean()), mean_dHdr=float(dH[G].mean()),
                  direct_share=float(dDir[G].mean() / dH[G].mean()) if dH[G].mean() != 0 else None,
                  other_components={k: float((comp_stack('hidden_b3', k).mean(0) - comp_stack('present_b3', k).mean(0))[G].mean()) for k in comps if k != 'direct'})
        pc['pass'] = bool(pc['ratio_to_eta'] is not None and pc['ratio_to_eta'] > 10 and pc['direct_share'] is not None and pc['direct_share'] >= 0.5)
    else:
        pc = dict(reason='components invalid/missing, registration failed, or no geometric-shadow pixels'); pc['pass'] = False
    out['positive_control_b3'] = pc
    out['component_decomposition_valid'] = bool(clo.get('pass') and pc.get('pass') and all(ret[n]['valid_return'] for v in comps.values() for n in v) and ret.get('HdrColor', {}).get('valid_return'))
    # ---- 6. b6 deltas
    b6 = {}
    if have_all:
        R = regions[6]['R']
        img6 = img[6]
        y0 = np.stack([lum(x) for x in C['hidden_b6']['rgb']]).mean(0); y1 = np.stack([lum(x) for x in C['present_b6']['rgb']]).mean(0)
        dark = R & ((y0 - y1) > (img6['tau'] if img6['tau'] is not None else np.inf))
        subsets = {'R': R, 'dark_pixels(D)': dark}
        if regions[6]['top'] is not None:
            subsets.update({'R_top': regions[6]['top'], 'R_side': regions[6]['side'], 'dark_top': dark & regions[6]['top'], 'dark_side': dark & regions[6]['side']})
        keys = ['HdrColor'] + list(comps)
        for sname, Sm in subsets.items():
            if not Sm.any():
                b6[sname] = dict(px=0); continue
            row = dict(px=int(Sm.sum()))
            for k in keys:
                hs = aovY(C['hidden_b6']['aov_HdrColor']) if k == 'HdrColor' else comp_stack('hidden_b6', k)
                ps = aovY(C['present_b6']['aov_HdrColor']) if k == 'HdrColor' else comp_stack('present_b6', k)
                d = hs.mean(0) - ps.mean(0)
                row[k] = dict(mean_delta=float(d[Sm].mean()), median_delta=float(np.median(d[Sm])), eta_hidden=eta(hs, Sm), eta_present=eta(ps, Sm),
                              mean_hidden=float(hs.mean(0)[Sm].mean()))
            b6[sname] = row
    out['b6_component_deltas'] = b6
    # ---- 6b. location of darkened pixels (component-free; only valid if registration passed) + figure
    loc = {}
    for b in (6, 3):
        R = regions[b]['R']; im = img[b]
        y0 = np.stack([lum(x) for x in C[f'hidden_b{b}']['rgb']]).mean(0); y1 = np.stack([lum(x) for x in C[f'present_b{b}']['rgb']]).mean(0)
        dY = y0 - y1; dark = R & (dY > im['tau']) if im['tau'] is not None else np.zeros_like(R)
        hd = aovY(C[f'hidden_b{b}']['aov_HdrColor']).mean(0) - aovY(C[f'present_b{b}']['aov_HdrColor']).mean(0)
        row = dict(registered=reg[b]['registered'], dark_px=int(dark.sum()), R_px=int(R.sum()), D=im['darkening'],
                   dY_mean_R=float(dY[R].mean()), dHdr_mean_R=float(hd[R].mean()), eta_Hdr_hidden=eta(aovY(C[f'hidden_b{b}']['aov_HdrColor']), R))
        if regions[b]['top'] is not None:
            T, Sd, G = regions[b]['top'], regions[b]['side'], regions[b]['blocked']
            row.update(dark_top_px=int((dark & T).sum()), dark_side_px=int((dark & Sd).sum()),
                       D_top=float((dark & T).sum() / max(1, T.sum())), D_side=float((dark & Sd).sum() / max(1, Sd.sum())),
                       dark_in_geom_shadow_px=int((dark & G).sum()), dY_mean_top=float(dY[T].mean()) if T.any() else None,
                       dY_mean_side=float(dY[Sd].mean()) if Sd.any() else None,
                       dHdr_mean_top=float(hd[T].mean()) if T.any() else None, dHdr_mean_side=float(hd[Sd].mean()) if Sd.any() else None)
        loc[b] = row
        try:
            from PIL import Image
            vis = np.zeros((H, W, 3), np.uint8); base = np.clip(y0 / max(1e-6, np.percentile(y0[R], 99)), 0, 1)
            vis[..., 0] = vis[..., 1] = vis[..., 2] = (base * 160).astype(np.uint8)
            vis[dark] = (255, 60, 60)
            if regions[b]['top'] is not None:
                vis[boundary(regions[b]['top'])] = (60, 220, 60); vis[boundary(regions[b]['side']) & ~regions[b]['top']] = (60, 160, 255)
            Image.fromarray(vis).save(RUN / 'results' / f'mode{mode}_b{b}_dark_pixels_top_side.png')
        except Exception as ex:
            row['figure_error'] = repr(ex)
    out['dark_location'] = loc
    return out


def main():
    res = {}
    for mode in ('A', 'B', 'B2'):
        if (RUN / 'raw' / f'mode{mode}' / 'session.json').exists():
            res[mode] = analyze_mode(mode)
    (RUN / 'results' / 'T15_pilot_analysis.json').write_text(json.dumps(res, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    for m, r in res.items():
        print(m, json.dumps({k: r.get(k) for k in ('session_status', 'settings_mismatches', 'aovs_returned', 'component_decomposition_valid')}, default=str))
        print(' image', json.dumps(r.get('image_metrics'), default=str)[:800])
        print(' closure', json.dumps(r.get('closure'), default=str)[:600])
        print(' reg', json.dumps(r.get('registration'), default=str)[:900])
        print(' pc', json.dumps(r.get('positive_control_b3'), default=str)[:600])


if __name__ == '__main__':
    main()
