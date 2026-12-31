# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: isaac_c5_session.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""Shared Isaac Sim 6.0.1 session for the remaining experiments. NOT EXECUTED (prepared on a PC without Isaac Sim).

Every function below is copied from the original scripts with only these changes:
  - paths come from c5common (C5_ROOT) instead of hard-coded <home>/Downloads;
  - optional render variants (light angle, direct-light only) for T15;
  - optional per-stage wall-clock timing (T20).
Sources: inspection_exp4geom_20261105/code/c5_render.py (settings, exposure, cap, warm, move,
setlights, render_vis, render_hid, combine) and finalval2_fkgeom_mesh.py (link_origins,
top_corners, visual_tris, collision_detail).

Usage (in a script run with $ISAAC_SIM/python.sh):
    from isaacsim import SimulationApp
    kit = SimulationApp({'headless': True})
    import isaac_c5_session as S
    sess = S.Session(kit, stage_path, render=True)
"""
import time

import numpy as np
import carb.settings
import omni.timeline
import omni.usd
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.types import ArticulationAction
from pxr import Gf, PhysicsSchemaTools, Sdf, Semantics, Usd, UsdGeom

CAMERA = '/ur5/wrist_3_link/Camera'; EXTERNAL = '/Replicator/Camera_Xform/Camera'; TARGET = '/ur5/Cube'; DLIGHT = '/ur5/DistantLight'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
ADJ = {('base_link', 'shoulder_link'), ('shoulder_link', 'upper_arm_link'), ('upper_arm_link', 'forearm_link'),
       ('forearm_link', 'wrist_1_link'), ('wrist_1_link', 'wrist_2_link'), ('wrist_2_link', 'wrist_3_link')}
POS_TOL, ROT_TOL, JOINT_TOL = 0.001, 0.1, 0.002
DARKEN_FLOOR, MIN_OVERLAP_PX, MIN_ROBOT_PX = 0.03, 500, 200


def az_el_quat(az, el):
    az, el = np.deg2rad([az, el]); d = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)])
    src = np.array([0., 0., -1.]); ax = np.cross(src, d); n = np.linalg.norm(ax)
    if n < 1e-10:
        return Gf.Quatd(1, 0, 0, 0)
    ax /= n; h = np.arccos(np.clip(np.dot(src, d), -1, 1)) / 2
    return Gf.Quatd(float(np.cos(h)), *(ax * np.sin(h)))


def lum(rgb):
    x = np.asarray(rgb, np.float32)[:, :, :3] / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722], np.float32)


class StageTimer:
    """Accumulates wall-clock ms per stage name. Rendering calls are blocking
    (orchestrator.step returns after the frames are produced and annotator.get_data()
    copies the result to host memory), so host wall-clock includes the GPU work."""
    def __init__(self):
        self.ms = {}

    def add(self, name, t0):
        self.ms.setdefault(name, []).append((time.perf_counter_ns() - t0) / 1e6)


class Session:
    def __init__(self, kit, stage_path, render=True, budget=256, repeats=2, wrist_res=(512, 512), ext_res=(480, 360),
                 light_angle=None, direct_only=False):
        self.kit, self.budget, self.repeats = kit, budget, repeats
        self.T = StageTimer()
        s = self.s = carb.settings.get_settings()
        self.INT = {'/rtx/rendermode': 'RealTimePathTracing', '/rtx/post/histogram/enabled': False,
                    '/rtx/rtpt/cached/enabled': False, '/physics/updateToUsd': True}
        if render:
            for k, v in self.INT.items():
                (s.set_string if isinstance(v, str) else s.set_bool)(k, v)
            if direct_only:  # T15 variant; the toggle is NOT validated (diag_lighting_contrast.py) -> verify read-back + no-robot change
                s.set_int('/rtx/pathtracing/maxBounces', 0); s.set_int('/rtx/pathtracing/maxSpecularAndTransmissionBounces', 0)
                s.set_bool('/rtx/indirectDiffuse/enabled', False)
                self.INT.update({'/rtx/pathtracing/maxBounces': 0, '/rtx/pathtracing/maxSpecularAndTransmissionBounces': 0,
                                 '/rtx/indirectDiffuse/enabled': False})
            import omni.replicator.core as rep
            self.rep = rep
            rep.orchestrator.set_capture_on_play(False)
        else:
            s.set_bool('/physics/updateToUsd', True)
        open_stage(str(stage_path))
        while is_stage_loading():
            kit.update()
        self.settle(30)
        st = self.stage = omni.usd.get_context().get_stage()
        if render:
            for p in ['/ur5/wrist_3_link/InspectionLight', '/World/case1_light']:
                pr = st.GetPrimAtPath(p)
                if pr and pr.GetAttribute('inputs:intensity'):
                    pr.GetAttribute('inputs:intensity').Set(0.0)
            for cp in (CAMERA, EXTERNAL):
                pr = st.GetPrimAtPath(cp); pr.CreateAttribute('omni:rtx:autoExposure:enabled', Sdf.ValueTypeNames.Bool).Set(False)
                for n, v in [('exposure:time', 0.02), ('exposure:fStop', 5.0), ('exposure:responsivity', 1.1026709)]:
                    pr.CreateAttribute(n, Sdf.ValueTypeNames.Float).Set(v)
            if light_angle is not None:  # T15 variant: stored scene value is inputs:angle = 1 deg
                st.GetPrimAtPath(DLIGHT).GetAttribute('inputs:angle').Set(float(light_angle))
        self.rvis = []
        for link in LINKS:
            for ch in st.GetPrimAtPath('/ur5/' + link).GetChildren():
                if ch.GetName() not in ('Camera', 'InspectionLight') and ch.IsActive() and UsdGeom.Imageable(ch):
                    self.rvis.append(ch.GetPath().pathString)
        if render:
            for p in self.rvis:
                sem = Semantics.SemanticsAPI.Apply(st.GetPrimAtPath(p), 'Semantics'); sem.CreateSemanticTypeAttr().Set('class'); sem.CreateSemanticDataAttr().Set('ur5_robot')
        tr = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(st.GetPrimAtPath(TARGET)))
        self.OR_, self.OS_ = tr.GetRotation(), tr.GetScale()
        omni.timeline.get_timeline_interface().play()
        self.settle(40)
        if render:
            for _ in range(4):
                s.set_bool('/rtx/rtpt/cached/enabled', False); self.settle(5)
        self.mismatches = [k for k in self.INT if s.get(k) != self.INT[k]]
        print('[sess] settings mismatches:', self.mismatches, flush=True)
        self.robot = SingleArticulation(prim_path='/ur5', name='c5r'); self.robot.initialize()
        self.dof = list(self.robot.dof_names); self.reorder = [JOINTS.index(x) for x in self.dof]
        self.sim = SimulationManager.get_physics_sim_view()
        if render:
            rep = self.rep
            self.wr = rep.create.render_product(CAMERA, wrist_res, force_new=True, name='C5W')
            self.ex = rep.create.render_product(EXTERNAL, ext_res, force_new=True, name='C5E')
            self.wr_rgb = rep.AnnotatorRegistry.get_annotator('rgb')
            self.wr_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
            self.ex_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
            self.wr_rgb.attach(self.wr); self.wr_seg.attach(self.wr); self.ex_seg.attach(self.ex)

    # ---------------- common ----------------
    def settle(self, n):
        for _ in range(n):
            self.kit.update()

    def move(self, tx, ty, tz, yaw):
        st = self.stage; cube = st.GetPrimAtPath(TARGET)
        mp = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(cube.GetParent())
        tn = Gf.Transform(); tn.SetScale(self.OS_); tn.SetRotation(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw) * self.OR_); tn.SetTranslation(Gf.Vec3d(tx, ty, tz))
        xf = UsdGeom.Xformable(cube); xf.ClearXformOpOrder(); xf.AddTransformOp().Set(tn.GetMatrix() * mp.GetInverse())

    def set_q(self, q_ordered_joints, settle_a=30, settle_b=6):
        q = np.asarray(q_ordered_joints, np.float32)[self.reorder]
        self.robot.set_joint_positions(q); self.robot.apply_action(ArticulationAction(joint_positions=q))
        self.sim.update_articulations_kinematic(); self.settle(settle_a); self.sim.update_articulations_kinematic(); self.settle(settle_b)

    def joint_error(self, intended):
        meas = np.asarray(self.robot.get_joint_positions()).reshape(-1); mj = np.zeros(6)
        for j, nm in enumerate(self.dof):
            mj[JOINTS.index(nm)] = meas[j]
        return float(np.max(np.abs(mj - np.asarray(intended, float))))

    # ---------------- geometry (finalval2_fkgeom_mesh.py) ----------------
    def link_origins(self):
        xf = UsdGeom.XformCache(Usd.TimeCode.Default()); out = []
        for lk in LINKS:
            t = Gf.Transform(xf.GetLocalToWorldTransform(self.stage.GetPrimAtPath('/ur5/' + lk))).GetTranslation(); out.append([float(t[0]), float(t[1]), float(t[2])])
        return out

    def top_corners(self):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        bb = cache.ComputeWorldBound(self.stage.GetPrimAtPath(TARGET)); m = bb.GetMatrix(); rng = bb.GetRange(); mn, mx = rng.GetMin(), rng.GetMax(); zt = mx[2]
        return [[float(p[0]), float(p[1]), float(p[2])] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for p in [m.Transform(Gf.Vec3d(x, y, zt))]]

    def visual_tris(self):
        cache = UsdGeom.XformCache(Usd.TimeCode.Default()); V0 = []; V1 = []; V2 = []
        for link in LINKS:
            for prim in Usd.PrimRange(self.stage.GetPrimAtPath('/ur5/' + link), Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh) or 'collision' in prim.GetPath().pathString.lower():
                    continue
                img = UsdGeom.Imageable(prim)
                if str(img.ComputePurpose()) in ('proxy', 'guide') or str(img.ComputeVisibility()) == 'invisible':
                    continue
                m = UsdGeom.Mesh(prim); pts = m.GetPointsAttr().Get(); fvc = m.GetFaceVertexCountsAttr().Get(); fvi = m.GetFaceVertexIndicesAttr().Get()
                if not pts or not fvc:
                    continue
                Mm = cache.GetLocalToWorldTransform(prim); P = np.array([list(Mm.Transform(Gf.Vec3d(p[0], p[1], p[2]))) for p in pts])
                idx = list(fvi); off = 0
                for c in fvc:
                    for k in range(1, c - 1):
                        V0.append(P[idx[off]]); V1.append(P[idx[off + k]]); V2.append(P[idx[off + k + 1]])
                    off += c
        return np.array(V0), np.array(V1), np.array(V2)

    def collision_detail(self):
        from omni.physx import get_physx_scene_query_interface
        st = self.stage; shapes = []
        for link in LINKS:
            root = st.GetPrimAtPath('/ur5/' + link + '/collisions')
            if root.IsValid():
                for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                    if prim.IsA(UsdGeom.Gprim):
                        shapes.append((link, prim.GetPath().pathString))
        iface = get_physx_scene_query_interface(); sh, eh, tgt, er = [], [], 0, 0
        for link, sp in shapes:
            hits = []

            def on_hit(h):
                hits.append((str(getattr(h, 'rigid_body', '')), str(getattr(h, 'collision', '')))); return True
            try:
                enc = PhysicsSchemaTools.encodeSdfPath(Sdf.Path(sp)); iface.overlap_shape(enc[0], enc[1], on_hit, False)
            except Exception:
                er += 1; continue
            for rb, col in hits:
                other = rb or col
                if TARGET in other or '/Cube' in other:
                    tgt += 1; continue
                ol = next((l for l in LINKS if f'/ur5/{l}' in other), None)
                if ol:
                    if ol != link and (link, ol) not in ADJ and (ol, link) not in ADJ:
                        sh.append([link, ol])
                elif '/ur5' not in other and not (link == 'base_link' and 'table' in other.lower()):
                    eh.append([link, other])
        return sh, eh, tgt, er

    # ---------------- render (c5_render.py) ----------------
    def setlights(self, lights):
        st = self.stage
        st.GetPrimAtPath(DLIGHT).GetAttribute('inputs:intensity').Set(0.0)
        for lt in lights:
            if lt['type'] == 'distant':
                d = st.GetPrimAtPath(DLIGHT); d.GetAttribute('xformOp:orient').Set(az_el_quat(lt['az'], lt['el'])); d.GetAttribute('inputs:intensity').Set(float(lt['intensity']))
            else:
                raise NotImplementedError('sphere lights: use c5_exp3_run.set_lights (Exp3), not needed for Exp4')

    def segm(self, an, lab):
        sd = an.get_data()
        if not (isinstance(sd, dict) and sd.get('data') is not None):
            return None
        labels = sd.get('info', {}).get('idToLabels', {}); ids_ = [int(k) for k, v in labels.items() if lab in str(v)]
        arr = np.squeeze(np.asarray(sd['data']))
        return np.isin(arr, ids_) if ids_ else np.zeros(arr.shape, bool)

    def cap(self):
        for _ in range(max(4, self.budget // 64)):
            self.rep.orchestrator.step(rt_subframes=64, pause_timeline=False)
        tm = self.segm(self.wr_seg, 'target_cube'); erm = self.segm(self.ex_seg, 'ur5_robot')
        rgb = np.asarray(self.wr_rgb.get_data())[:, :, :3].astype(np.uint8)
        return rgb, tm, (int(erm.sum()) if erm is not None else None), (tm is not None and erm is not None)

    def warm(self):
        for _ in range(8):
            self.settle(6); r = self.cap()
            if r[3] and r[1] is not None and int(r[1].sum()) > 1000:
                return

    def render_vis(self, q):
        """Returns m1, rgb stack (R,H,W,3) uint8, ext robot px, seg_ok. Timed stages: pose, capture."""
        t0 = time.perf_counter_ns(); self.set_q(q); self.settle(6); self.T.add('render_pose_settle', t0)
        t0 = time.perf_counter_ns(); _ = self.cap(); caps = [self.cap() for _ in range(self.repeats)]; self.T.add('render_visible_capture', t0)
        return caps[0][1], np.stack([c[0] for c in caps]), caps[0][2], all(c[3] for c in caps)

    def render_hid(self):
        t0 = time.perf_counter_ns(); st = self.stage; prev = {}
        for p in self.rvis:
            a = UsdGeom.Imageable(st.GetPrimAtPath(p)).GetVisibilityAttr(); prev[p] = (bool(a.HasAuthoredValueOpinion()), a.Get()); a.Set(UsdGeom.Tokens.invisible)
        self.settle(14)
        for _ in range(8):
            self.settle(6); rr = self.cap()
            if rr[3] and rr[1] is not None and int(rr[1].sum()) > 1000:
                break
        caps = [self.cap() for _ in range(self.repeats)]
        for p in self.rvis:
            a = UsdGeom.Imageable(st.GetPrimAtPath(p)).GetVisibilityAttr(); au, va = prev[p]; a.Set(va) if au else a.Clear()
        self.settle(6); self.T.add('render_hidden', t0)
        return caps[0][1], np.stack([c[0] for c in caps]), caps[0][2], all(c[3] for c in caps)


def combine(m0, y0s, eh, hs, m1, y1s, ev, vs):
    """c5_render.combine, with y0/y1 = mean over repeats computed here from luminance stacks."""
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
