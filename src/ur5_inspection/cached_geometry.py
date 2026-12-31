"""UR5 cached-mesh geometric evaluation of optical-path obstruction (numpy only after a one-time cache build).

 1) build_cache(stage)  [needs pxr, i.e. Isaac Sim's Python; see experiments/exp4/build_mesh_cache.py]
    One-time read of the 7 visual link meshes with the same traversal / filters / fan triangulation as
    experiments/exp4/finalval2_fkgeom_mesh.py, expressed once in each link's own frame (rest pose), plus the
    UsdPhysics revolute-joint constants (localPos0/localRot0/localPos1/localRot1, axis), the camera offset w.r.t.
    wrist_3_link and the DistantLight parent rotation R_parent.

 2) numpy-only evaluation (no pxr): forward kinematics of a stored joint vector, transform of the cached link
    meshes + per-link AABB, sight-path test O (camera centre -> 4 oriented top corners; wrist_2/wrist_3 excluded)
    and illumination-path test S (uniform 9x9 grid on the top face, segment p - 5 m * emission -> p; all 7 links).
    Ray-triangle test = tri_dist.seg_tris_intersect (Moller-Trumbore), applied only to links whose (1e-6 m padded)
    AABB the segment intersects. brute() is an all-triangle reference used for exactness checks only.
Light direction = light_frame.world_light_dir(geom_proxy.az_el_to_dir, az_label, el, R_parent): the azimuth label is
used unmodified; the parent rotation of the light supplies the frame change (world azimuth = label + 90 deg here).

Validated against the archived Experiment 4 values: S identical for 398/400 branch-light observations (two differ by
one grazing ray at h003 br7), mesh O identical for 200/200 postures, FK camera position error < 3e-8 m.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tri_dist import seg_tris_intersect  # noqa: E402
from geom_proxy import az_el_to_dir  # noqa: E402
from light_frame import world_light_dir, parent_rotation  # noqa: E402
from paths import SCENE_USD, UR5_ASSET, UR5_ASSET_HINT  # noqa: E402

GEOM_STAGE = SCENE_USD  # same layer as finalval2_fkgeom_mesh.py STAGE
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
SIGHT_EXCLUDE = ('wrist_2_link', 'wrist_3_link')
CAM = '/ur5/wrist_3_link/Camera'; DLIGHT = '/ur5/DistantLight'
GRID = 9; FAR = 5.0; AABB_PAD = 1e-6


# ----------------------------------------------------------------------------------------------- 1) cache build (pxr)
def build_cache(stage_path=GEOM_STAGE):
    if Path(stage_path).resolve() == Path(SCENE_USD).resolve() and not UR5_ASSET.exists():
        raise SystemExit(f'{UR5_ASSET}: not found.\n{UR5_ASSET_HINT}')
    from pxr import Usd, UsdGeom, UsdPhysics
    st = Usd.Stage.Open(str(stage_path), Usd.Stage.LoadAll)
    xc = UsdGeom.XformCache()

    def L2W(path):
        return np.array(xc.GetLocalToWorldTransform(st.GetPrimAtPath(path))).reshape(4, 4)  # row-major, row-vector

    rest = {lk: L2W('/ur5/' + lk) for lk in LINKS}

    def qmat(q):
        w = q.GetReal(); x, y, z = q.GetImaginary()
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def Tc(pos, q):
        T = np.eye(4); T[:3, :3] = qmat(q); T[:3, 3] = np.array(pos, float); return T

    jd = {}
    for p in st.Traverse():
        if p.IsA(UsdPhysics.RevoluteJoint):
            J = UsdPhysics.RevoluteJoint(p)
            jd[p.GetName()] = dict(b0=str(J.GetBody0Rel().GetTargets()[0]).split('/')[-1], b1=str(J.GetBody1Rel().GetTargets()[0]).split('/')[-1],
                                   axis=str(J.GetAxisAttr().Get()), J0=Tc(J.GetLocalPos0Attr().Get(), J.GetLocalRot0Attr().Get()),
                                   J1=Tc(J.GetLocalPos1Attr().Get(), J.GetLocalRot1Attr().Get()))
    verts, tris, paths = [], [], []
    for link in LINKS:
        lv, lt, lp, nv = [], [], [], 0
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
            rel = np.linalg.inv(rest[link].T) @ Mrow.T                       # mesh -> link (column-vector)
            P = np.asarray(pts, float); P = P @ rel[:3, :3].T + rel[:3, 3]   # vertices in link frame
            fvc = np.asarray(fvc); fvi = np.asarray(fvi); a, b, c = [], [], []; off = 0
            for cnt in fvc:
                for k in range(1, cnt - 1):
                    a.append(fvi[off]); b.append(fvi[off + k]); c.append(fvi[off + k + 1])
                off += cnt
            lv.append(P); lt.append(np.stack([a, b, c], 1) + nv); lp.append(prim.GetPath().pathString); nv += len(P)
        verts.append(np.vstack(lv)); tris.append(np.vstack(lt).astype(np.int64)); paths.append(lp)
    cam_rel = np.linalg.inv(rest['wrist_3_link'].T) @ L2W(CAM).T
    Rp = parent_rotation(L2W(st.GetPrimAtPath(DLIGHT).GetParent().GetPath().pathString))
    cache = dict(link_names=np.array(LINKS), base_world=rest['base_link'].T.copy(), cam_rel=cam_rel, R_parent=Rp,
                 j_b0=np.array([LINKS.index(jd[j]['b0']) for j in JOINTS]), j_b1=np.array([LINKS.index(jd[j]['b1']) for j in JOINTS]),
                 j_axis=np.array([jd[j]['axis'] for j in JOINTS]), j_J0=np.stack([jd[j]['J0'] for j in JOINTS]),
                 j_J1inv=np.stack([np.linalg.inv(jd[j]['J1']) for j in JOINTS]))
    for i in range(len(LINKS)):
        cache[f'verts_{i}'] = verts[i]; cache[f'tris_{i}'] = tris[i]
    cache['mesh_paths'] = np.array([';'.join(p) for p in paths])
    return cache


def save_cache(cache, path):
    np.savez(path, **cache)


def load_cache(path):
    if not Path(path).exists():
        raise SystemExit(f'{path}: not found.\n{UR5_ASSET_HINT}')
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------------------------- 2) numpy evaluation
def _raxis(axis, a):
    c, s = np.cos(a), np.sin(a); R = np.eye(4)
    if axis == 'X':
        R[1:3, 1:3] = [[c, -s], [s, c]]
    elif axis == 'Y':
        R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
    else:
        R[:2, :2] = [[c, -s], [s, c]]
    return R


class Evaluator:
    def __init__(self, cache):
        self.c = cache; self.n = len(LINKS)
        self.vl = [cache[f'verts_{i}'] for i in range(self.n)]
        self.tl = [cache[f'tris_{i}'] for i in range(self.n)]
        self.sight_links = [i for i, l in enumerate(LINKS) if l not in SIGHT_EXCLUDE]
        self.all_links = list(range(self.n))
        self.axes = [str(a) for a in cache['j_axis']]

    def n_tris(self):
        return int(sum(len(t) for t in self.tl))

    def fk(self, q):
        """column-vector world transforms of the 7 links + camera (joint sign +1, validated)."""
        c = self.c; W = [None] * self.n; W[0] = c['base_world']
        for j in range(6):
            W[c['j_b1'][j]] = W[c['j_b0'][j]] @ c['j_J0'][j] @ _raxis(self.axes[j], float(q[j])) @ c['j_J1inv'][j]
        return W, W[6] @ c['cam_rel']

    def transform(self, W):
        """cached link meshes -> world triangles (V0,V1,V2 per link) + padded AABB per link."""
        T = []
        for i in range(self.n):
            P = self.vl[i] @ W[i][:3, :3].T + W[i][:3, 3]
            t = self.tl[i]
            T.append((P[t[:, 0]], P[t[:, 1]], P[t[:, 2]], P.min(0) - AABB_PAD, P.max(0) + AABB_PAD))
        return T

    @staticmethod
    def seg_aabb(p0, p1, lo, hi):
        d = p1 - p0; t0, t1 = 0.0, 1.0
        for k in range(3):
            if abs(d[k]) < 1e-15:
                if p0[k] < lo[k] or p0[k] > hi[k]:
                    return False
            else:
                a = (lo[k] - p0[k]) / d[k]; b = (hi[k] - p0[k]) / d[k]
                if a > b:
                    a, b = b, a
                t0 = max(t0, a); t1 = min(t1, b)
                if t0 > t1:
                    return False
        return True

    def blocked(self, p0, p1, T, links):
        """first link (in LINKS order) whose triangles intersect segment p0->p1, else -1."""
        for i in links:
            V0, V1, V2, lo, hi = T[i]
            if self.seg_aabb(p0, p1, lo, hi) and seg_tris_intersect(p0, p1, V0, V1, V2).any():
                return i
        return -1

    def O(self, cam, corners, T):
        hits = [self.blocked(cam, np.asarray(cn, float), T, self.sight_links) for cn in corners]
        return sum(h >= 0 for h in hits), hits

    def S(self, grid, em, T):
        hits = [self.blocked(p - FAR * em, p, T, self.all_links) for p in grid]
        return sum(h >= 0 for h in hits), hits

    # ---- brute-force reference (validation only; never timed)
    def brute(self, p0, p1, T, links):
        V0 = np.vstack([T[i][0] for i in links]); V1 = np.vstack([T[i][1] for i in links]); V2 = np.vstack([T[i][2] for i in links])
        return bool(seg_tris_intersect(p0, p1, V0, V1, V2).any())


def grid_pts(corners, N=GRID):
    """original finalval2_fkgeom_mesh.py grid: c00,c01,c10,c11 bilinear, u outer, v inner, linspace(0,1,N)."""
    c00, c01, c10, c11 = [np.asarray(x, float) for x in corners]; us = np.linspace(0, 1, N)
    return np.array([((1 - u) * (1 - v) * c00 + (1 - u) * v * c01 + u * (1 - v) * c10 + u * v * c11) for u in us for v in us])


def emission(az, el, Rp):
    return world_light_dir(az_el_to_dir, az, el, Rp)[0]


def select(eligible, O, S, n):
    """final rules (paper Eq. 11-12, 18): E = eligible; Occ = argmin O over E; Shadow = argmin S over E;
    Full = argmin S over {E : O == 0}; ties -> lowest stored index. O,S given as integer counts."""
    E = [b for b in range(n) if eligible[b]]
    if not E:
        return {'Occ': None, 'Shadow': None, 'Full': None}
    occ = min(E, key=lambda b: (O[b], b)); sh = min(E, key=lambda b: (S[b], b))
    vis = [b for b in E if O[b] == 0]
    full = min(vis, key=lambda b: (S[b], b)) if vis else None
    return {'Occ': occ, 'Shadow': sh, 'Full': full}
