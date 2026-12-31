# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t15g_offline_extract.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T15-GEOMETRY step 1 (offline, isolated, read-only). No kit, no GPU, no render, no writes outside OUT.
pxr from Isaac's omni.usd.libs; numpy from Isaac's pip_prebundle. Reproduces finalval2_fkgeom_mesh.py geometry:
 - SAME stage file (inspection_exp4_ablation_20261102/scene/0521_1.usda), SAME mesh traversal/filters/fan triangulation
   as visual_tris(), SAME light_frame/geom_proxy/tri_dist modules (loaded read-only, no bytecode).
 - DIFFERENCE vs original: link poses come from FK over the stage's UsdPhysics revolute-joint definitions instead of
   PhysX updateToUsd (kit cannot start: NVML driver/library mismatch). FK is validated against the original run's
   stored link origins (finalval2_fk.json) and camera pose (finalval2_cases.json camera_pose_world).
 - Target top corners: original run's stored oriented_top_corners_world (finalval2_geom.json); the YCB target asset is
   a remote S3 reference that offline pxr cannot resolve, so the bbox cannot be recomputed here.
"""
import sys, json, hashlib, importlib.util
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Gf
OUT = Path(ARCHIVE + '/T15_geometry_20261206')
E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
STAGE = Path(ARCHIVE + '/inspection_exp4_ablation_20261102/scene/0521_1.usda')
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
CAM = '/ur5/wrist_3_link/Camera'; DLIGHT = '/ur5/DistantLight'; GRID = 9; FAR = 5.0
TARGETS = [('h020', 'G1', 6), ('h022', 'S1', 3), ('h022', 'S1', 4)]
CONTROLS = [('h022', 'G1', 3), ('h022', 'G1', 4), ('h020', 'S1', 6)]   # same poses, other light: stored S > 0
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name):
    spec = importlib.util.spec_from_file_location(name, str(E4G / 'code' / f'{name}.py')); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
az_el_to_dir = load('geom_proxy').az_el_to_dir
seg_tris_intersect = load('tri_dist').seg_tris_intersect
LF = load('light_frame'); parent_rotation, world_light_dir = LF.parent_rotation, LF.world_light_dir
cases = {c['case_id']: c for c in json.loads((E4G / 'results/finalval2_cases.json').read_text())['cases']}
fk = {c['case_id']: c for c in json.loads((E4G / 'results/finalval2_fk.json').read_text())['cases']}
geo = json.loads((E4G / 'results/finalval2_geom.json').read_text())

st = Usd.Stage.Open(str(STAGE), Usd.Stage.LoadAll)
mpu = UsdGeom.GetStageMetersPerUnit(st)
xc = UsdGeom.XformCache()
def L2W(path): return np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath(path))).reshape(4, 4)   # row-major, row-vector
rest = {lk: L2W('/ur5/' + lk) for lk in LINKS}
parent_R = parent_rotation(L2W(st.GetPrimAtPath(DLIGHT).GetParent().GetPath().pathString))
def qmat(q):  # Gf quaternion -> 3x3 (column-vector convention)
    w = q.GetReal(); x, y, z = q.GetImaginary()
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def Tc(pos, q): T = np.eye(4); T[:3, :3] = qmat(q); T[:3, 3] = np.array(pos, float); return T
def Raxis(axis, a):
    c, s = np.cos(a), np.sin(a); R = np.eye(4)
    if axis == 'X': R[1:3, 1:3] = [[c, -s], [s, c]]
    elif axis == 'Y': R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
    else: R[:2, :2] = [[c, -s], [s, c]]
    return R
jdef = {}
for p in st.Traverse():
    if p.IsA(UsdPhysics.RevoluteJoint):
        J = UsdPhysics.RevoluteJoint(p)
        jdef[p.GetName()] = dict(b0=str(J.GetBody0Rel().GetTargets()[0]).split('/')[-1], b1=str(J.GetBody1Rel().GetTargets()[0]).split('/')[-1], axis=str(J.GetAxisAttr().Get()),
                                  J0=Tc(J.GetLocalPos0Attr().Get(), J.GetLocalRot0Attr().Get()), J1=Tc(J.GetLocalPos1Attr().Get(), J.GetLocalRot1Attr().Get()))
def fk_links(q, sign=1.0):  # column-vector world transforms of links
    W = {'base_link': rest['base_link'].T.copy()}
    for jn, a in zip(JOINTS, q):
        d = jdef[jn]; W[d['b1']] = W[d['b0']] @ d['J0'] @ Raxis(d['axis'], sign * a) @ np.linalg.inv(d['J1'])
    return W
# mesh local data (same traversal & filters as visual_tris), stored relative to their link (rest pose)
meshes = []
for li, link in enumerate(LINKS):
    for prim in Usd.PrimRange(st.GetPrimAtPath('/ur5/' + link), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or 'collision' in prim.GetPath().pathString.lower():
            continue
        img = UsdGeom.Imageable(prim)
        if str(img.ComputePurpose()) in ('proxy', 'guide') or str(img.ComputeVisibility()) == 'invisible':
            continue
        m = UsdGeom.Mesh(prim); pts = m.GetPointsAttr().Get(); fvc = m.GetFaceVertexCountsAttr().Get(); fvi = m.GetFaceVertexIndicesAttr().Get()
        if not pts or not fvc:
            continue
        Mrow = np.array(xc.GetLocalToWorldTransform(prim)).reshape(4, 4)
        rel_col = np.linalg.inv(rest[link].T) @ Mrow.T          # mesh->link (column-vector)
        idx = np.array(list(fvi)); a, b, c = [], [], []; off = 0
        for cnt in fvc:
            for k in range(1, cnt - 1):
                a.append(idx[off]); b.append(idx[off + k]); c.append(idx[off + k + 1])
            off += cnt
        meshes.append(dict(link=link, li=li, path=prim.GetPath().pathString, P=np.array(pts, float), rel=rel_col, ia=np.array(a), ib=np.array(b), ic=np.array(c)))
cam_rel = np.linalg.inv(rest['wrist_3_link'].T) @ L2W(CAM).T
camprim = st.GetPrimAtPath(CAM)
def attr(n):
    a = camprim.GetAttribute(n); return (a.Get() if a else None), (bool(a.HasAuthoredValue()) if a else False)
cam_attrs = {n: (lambda v: (list(v) if hasattr(v, '__len__') and not isinstance(v, str) else v))(attr(n)[0]) for n in ('focalLength', 'horizontalAperture', 'verticalAperture', 'horizontalApertureOffset', 'verticalApertureOffset', 'clippingRange', 'projection')}
cam_attrs.update({n + '_authored': attr(n)[1] for n in ('focalLength', 'horizontalAperture', 'verticalAperture')})
def world_tris(W):
    V0, V1, V2, own = [], [], [], []
    for m in meshes:
        M = W[m['link']] @ m['rel']; P = (np.c_[m['P'], np.ones(len(m['P']))] @ M.T)[:, :3]
        V0.append(P[m['ia']]); V1.append(P[m['ib']]); V2.append(P[m['ic']]); own.append(np.full(len(m['ia']), m['li'], np.int16))
    return np.vstack(V0), np.vstack(V1), np.vstack(V2), np.concatenate(own)
def quat_xyzw(R):
    from math import sqrt
    t = np.trace(R)
    if t > 0:
        s = sqrt(t + 1) * 2; return np.array([(R[2, 1]-R[1, 2])/s, (R[0, 2]-R[2, 0])/s, (R[1, 0]-R[0, 1])/s, 0.25*s])
    i = np.argmax(np.diag(R)); j, k = (i+1) % 3, (i+2) % 3; s = sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2; q = np.zeros(4)
    q[i] = 0.25*s; q[j] = (R[j, i]+R[i, j])/s; q[k] = (R[k, i]+R[i, k])/s; q[3] = (R[k, j]-R[j, k])/s; return q
# ---------- FK validation vs stored link origins (all 8 branches of h020 and h022) ----------
val = {}
for sign in (1.0, -1.0):
    errs = []
    for cid in ('h020', 'h022'):
        for b in cases[cid]['branches']:
            bi = int(b['branch'][1:]); W = fk_links(np.array(b['q_rad'], float), sign)
            got = np.array([W[lk][:3, 3] for lk in LINKS]); ref = np.array(fk[cid]['branch_link_origins'][str(bi)])
            errs.append(float(np.abs(got - ref).max()))
    val[f'sign{sign:+.0f}'] = dict(max_abs_err_m=max(errs), n_configs=len(errs))
SIGN = 1.0 if val['sign+1']['max_abs_err_m'] < val['sign-1']['max_abs_err_m'] else -1.0
def grid_pts(corners, N):
    c00, c01, c10, c11 = [np.asarray(x, float) for x in corners]; us = np.linspace(0, 1, N)
    return np.array([((1 - u) * (1 - v) * c00 + (1 - u) * v * c01 + u * (1 - v) * c10 + u * v * c11) for u in us for v in us])
log = dict(stage=str(STAGE), stage_sha256=sha(STAGE), metersPerUnit=mpu, parent_R=parent_R.tolist(), stored_R_parent=geo['_R_parent'],
           parent_R_maxdiff=float(np.abs(parent_R - np.array(geo['_R_parent'])).max()), fk_validation=val, fk_sign_used=SIGN,
           n_mesh_prims=len(meshes), mesh_prims={m['path']: int(len(m['ia'])) for m in meshes}, camera_attrs=cam_attrs,
           camera_rel_to_wrist3_col=cam_rel.tolist(), corner_order='c00=(min x,min y), c01=(min x,max y), c10=(max x,min y), c11=(max x,max y) of the target local bbox at local max z, mapped by the bbox matrix; grid point = (1-u)(1-v)c00+(1-u)v c01+u(1-v)c10+uv c11, u outer, v inner, us=linspace(0,1,N)',
           intersection_rule='segment p-FAR*e -> p (FAR=5 m, e=world emission), Moller-Trumbore per triangle, u,v>=-1e-9, u+v<=1+1e-9, t in [-1e-9,1+1e-9]; blocked if ANY robot visual triangle intersects; S=max over lights of blocked/N^2',
           items={})
for kind, lst in (('target', TARGETS), ('control', CONTROLS)):
    for cid, cond, bi in lst:
        c = cases[cid]; b = [x for x in c['branches'] if int(x['branch'][1:]) == bi][0]; q = np.array(b['q_rad'], float)
        W = fk_links(q, SIGN); V0, V1, V2, own = world_tris(W)
        origins = np.array([W[lk][:3, 3] for lk in LINKS]); ref = np.array(fk[cid]['branch_link_origins'][str(bi)])
        camW = W['wrist_3_link'] @ cam_rel; camR = camW[:3, :3] / np.linalg.norm(camW[:3, :3], axis=0)
        cpw = c['camera_pose_world']; qx = quat_xyzw(camR); qr = np.array(cpw['rotation_xyzw'])
        rot_err = float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(qx / np.linalg.norm(qx), qr / np.linalg.norm(qr))))))))
        corners = geo[cid]['oriented_top_corners_world']
        lights = c['conditions'][cond]['lights']; ems = [world_light_dir(az_el_to_dir, lt['az'], lt['el'], parent_R)[0] for lt in lights]
        g = grid_pts(corners, GRID)
        flags = [[bool(seg_tris_intersect(p - FAR * e, p, V0, V1, V2).any()) for p in g] for e in ems]
        S = max(sum(f) / len(g) for f in flags); stored = geo[cid]['branches'][str(bi)]['shadow_mesh_ratio'][cond]
        key = f'{cid}_{cond}_b{bi}'
        if kind == 'target':
            np.savez_compressed(OUT / f'data/{key}_world_tris.npz', V0=V0, V1=V1, V2=V2, owner_link_index=own, cam_world_col=camW, corners=np.array(corners), emission=np.array(ems))
        log['items'][key] = dict(kind=kind, q_rad=b['q_rad'], n_tris=int(len(V0)), link_origin_maxerr_m=float(np.abs(origins - ref).max()),
            camera_pos_err_vs_case_m=float(np.linalg.norm(camW[:3, 3] - np.array(cpw['position_m']))), camera_rot_err_vs_case_deg=rot_err,
            camera_world_col=camW.tolist(), corners=corners, lights=lights, world_emission=[e.tolist() for e in ems],
            blocked_9x9=[int(sum(f)) for f in flags], S_9x9=round(S, 4), S_stored=stored, reproduced=bool(round(S, 4) == stored), flags_9x9=flags)
        print(f'{kind:7s} {key}: tris {len(V0)} originErr {log["items"][key]["link_origin_maxerr_m"]:.2e} m camErr {log["items"][key]["camera_pos_err_vs_case_m"]:.2e} m/{rot_err:.3f}deg blocked {log["items"][key]["blocked_9x9"]}/81 S={S:.4f} stored={stored} reproduced={log["items"][key]["reproduced"]}', flush=True)
(OUT / 'data/offline_extract_log.json').write_text(json.dumps(log, indent=1, default=str) + '\n')
print('FK validation', val, 'sign', SIGN, '| parent_R maxdiff vs stored', log['parent_R_maxdiff'], '| mpu', mpu)
