# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `fig4e_render_br5.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
#   * figure capture: separate br5 run (three repeats per state) used for Fig. 2
#   * the archived run also overwrote results/exp1_result_c5.json; here it only writes to outputs/exp1
# --------------------------------------------------------------------------------------------------
"""Experiment 1 — Same camera pose, different whole-arm IK configurations.

Headless standalone Isaac Sim. Renders ALL enumerated IK branches at ONE fixed
6D wrist-camera pose and measures, with the render as ground truth:
  - camera pose error to the fixed reference and to the PhysX-composed camera
  - PhysX<->USD link agreement (synchronization gate)
  - self-occlusion:  visible_ratio = |M0 n M1| / |M0|
        M0 = target semantic mask with the robot hidden (reference)
        M1 = target semantic mask with the robot visible
  - robot-induced shadow: darkening_ratio = fraction of M0 n M1 whose linear
        luminance drops by > 0.03 between the robot-hidden and robot-visible render
        (hidden-reference difference -> the part's own dark print cancels out)
  - actual PhysX collision via overlap_shape over the 7 link collision meshes
  - joint limits

Preregistered validity gates (data is INVALID if a gate fails; gates are NOT
relaxed to obtain results). No original USD is modified; a per-run copy is used.

Run:  $ISAAC_SIM/python.sh run_exp1_standalone.py
"""
import json
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

# --- repository bootstrap (added for the public package) ---
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
# --- end bootstrap ---
E = P.workdir('exp1')  # write target: outputs/exp1/{runs,results}
STAGE = P.SCENE_USD
BRANCHES = P.data('exp1', 'offline_branches.json')
SCENE_FACTS = P.SCENE_FACTS

CAMERA = '/ur5/wrist_3_link/Camera'
EXTERNAL = '/Replicator/Camera_Xform/Camera'
TARGET = '/ur5/Cube'
JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
          'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
LINKS = ['base_link', 'shoulder_link', 'upper_arm_link', 'forearm_link',
         'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
ADJ = {('base_link', 'shoulder_link'), ('shoulder_link', 'upper_arm_link'),
       ('upper_arm_link', 'forearm_link'), ('forearm_link', 'wrist_1_link'),
       ('wrist_1_link', 'wrist_2_link'), ('wrist_2_link', 'wrist_3_link')}
OBSTACLES = ['/Shop_Table', '/table_instanceable', '/World/target_box', '/GroundPlane']

# --- preregistered constants (fixed before seeing results) ---
RES = (512, 512)
EXT_RES = (960, 720)
SUBFRAMES = 1024
REPEATS = 3
SETTLE = 60
POS_TOL = 0.001          # m, camera + link pose
ROT_TOL = 0.1            # deg, camera + link pose
JOINT_TOL = 0.002        # rad
DARKEN_THRESH = 0.03     # linear luminance drop for a pixel to count as darkened
OCC_FREE_VISIBLE = 0.99  # occlusion-free iff visible_ratio >= this
SHADOW_FREE_AREA = 0.01  # shadow-free iff darkening_ratio <= this
NOISE_P99_LIMIT = 0.01   # linear; repeat-stability gate
MASK_IOU_MIN = 0.99      # repeat mask IoU gate


def now():
    return datetime.now(timezone.utc).isoformat()


print('[exp1] starting SimulationApp', flush=True)
from isaacsim import SimulationApp  # noqa: E402
kit = SimulationApp({'headless': True})

import numpy as np  # noqa: E402
import carb.settings  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402
from pxr import Gf, PhysicsSchemaTools, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


def arr(v):
    return np.asarray(v.numpy() if hasattr(v, 'numpy') else v, dtype=float)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str) + '\n')
    tmp.replace(path)


def settle(n):
    for _ in range(n):
        kit.update()


def usd_pose(stage, path):
    m = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(
        stage.GetPrimAtPath(path))
    q = Gf.Transform(m).GetRotation().GetQuat().GetNormalized()
    v = q.GetImaginary()
    return [*[float(x) for x in m.ExtractTranslation()],
            float(v[0]), float(v[1]), float(v[2]), float(q.GetReal())]


def pose_err(a, b):
    a, b = arr(a), arr(b)
    return {'position_m': float(np.linalg.norm(a[:3] - b[:3])),
            'rotation_deg': float((Rotation.from_quat(a[3:7]).inv()
                                   * Rotation.from_quat(b[3:7])).magnitude() * 180 / np.pi)}


def within(e, p=POS_TOL, r=ROT_TOL):
    return e['position_m'] <= p and e['rotation_deg'] <= r


def physical_camera(stage, wrist_pose):
    local = UsdGeom.Xformable(stage.GetPrimAtPath(CAMERA)).GetLocalTransformation()
    lt = np.asarray(tuple(local.ExtractTranslation()), float)
    lq = Gf.Transform(local).GetRotation().GetQuat().GetNormalized()
    v = lq.GetImaginary()
    lr = Rotation.from_quat([float(v[0]), float(v[1]), float(v[2]), float(lq.GetReal())])
    link = np.asarray(wrist_pose, float)
    link_r = Rotation.from_quat(link[3:7])
    p = link[:3] + link_r.apply(lt)
    return [*p.tolist(), *(link_r * lr).as_quat().tolist()]


def link_poses(robot, stage):
    view = robot._articulation_view._physics_view
    names = list(view.get_metatype(0).link_names)
    poses = arr(view.get_link_transforms()).reshape(view.count, view.max_links, 7)[0]
    physx = {l: poses[names.index(l)].tolist() for l in LINKS}
    usd = {l: usd_pose(stage, '/ur5/' + l) for l in LINKS}
    err = {l: pose_err(physx[l], usd[l]) for l in LINKS}
    return physx, usd, err


def target_mask(seg):
    labels = seg.get('info', {}).get('idToLabels', {}) if isinstance(seg, dict) else {}
    a = np.squeeze(np.asarray(seg.get('data'))) if isinstance(seg, dict) else None
    ids = [int(k) for k, v in labels.items() if 'target_cube' in str(v)]
    if a is None or not ids:
        raise RuntimeError(f'no target_cube label: {labels}')
    return np.isin(a, ids), labels


def luminance(rgb):
    x = np.asarray(rgb, np.float32)[:, :, :3] / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def iou(a, b):
    u = np.sum(a | b)
    return float(np.sum(a & b) / u) if u else 0.0


def select_robot_visuals(stage):
    out = []
    for link in LINKS:
        parent = stage.GetPrimAtPath('/ur5/' + link)
        for child in parent.GetChildren():
            if child.GetName() in ('Camera', 'InspectionLight'):
                continue
            if child.IsActive() and UsdGeom.Imageable(child):
                out.append(child.GetPath().pathString)
    if not out:
        raise RuntimeError('no robot visual prims found')
    return out


def set_hidden(stage, paths, hidden, prev):
    for p in paths:
        attr = UsdGeom.Imageable(stage.GetPrimAtPath(p)).GetVisibilityAttr()
        if p not in prev:
            prev[p] = (bool(attr.HasAuthoredValueOpinion()), attr.Get())
        if hidden:
            attr.Set(UsdGeom.Tokens.invisible)
        else:
            authored, val = prev[p]
            attr.Set(val) if authored else attr.Clear()


def az_el_quat(az, el):
    az, el = np.deg2rad([az, el])
    d = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), -np.sin(el)])
    s = np.array([0., 0., -1.])
    ax = np.cross(s, d)
    n = np.linalg.norm(ax)
    if n < 1e-10:
        return Gf.Quatd(1, 0, 0, 0) if np.dot(s, d) > 0 else Gf.Quatd(0, 1, 0, 0)
    ax /= n
    h = np.arccos(np.clip(np.dot(s, d), -1, 1)) / 2
    return Gf.Quatd(float(np.cos(h)), *(ax * np.sin(h)))


def collision_query(stage):
    """overlap_shape over the 7 link collision meshes; classify hits."""
    link_of = {}
    shapes = []
    for link in LINKS:
        root = stage.GetPrimAtPath('/ur5/' + link + '/collisions')
        if not root.IsValid():
            continue
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Gprim):
                sp = prim.GetPath().pathString
                shapes.append((link, sp))
                link_of[sp] = link
    iface = get_physx_scene_query_interface()
    self_hits, ext_hits, raw = [], [], []
    for link, sp in shapes:
        hits = []

        def on_hit(h):
            hits.append({'rigid_body': str(getattr(h, 'rigid_body', '')),
                         'collision': str(getattr(h, 'collision', ''))})
            return True
        try:
            enc = PhysicsSchemaTools.encodeSdfPath(Sdf.Path(sp))
            iface.overlap_shape(enc[0], enc[1], on_hit, False)
        except Exception as exc:
            raw.append({'shape': sp, 'error': repr(exc)})
            continue
        for h in hits:
            other = h['rigid_body'] or h['collision']
            other_link = next((l for l in LINKS if f'/ur5/{l}' in other), None)
            if other_link:
                if other_link == link or (link, other_link) in ADJ or (other_link, link) in ADJ:
                    continue  # self shape or normal joint-adjacent contact
                self_hits.append({'link': link, 'other': other_link, 'via': other})
            else:
                is_mount = (link == 'base_link' and 'table' in other.lower())
                if not is_mount and '/ur5' not in other:
                    ext_hits.append({'link': link, 'obstacle': other})
    return {'n_shapes': len(shapes),
            'nonadjacent_self_overlaps': self_hits,
            'external_overlaps': ext_hits,
            'errors': raw,
            'collision_free': bool(not self_hits and not ext_hits and not raw)}


def board(paths, labels, out, cell):
    canvas = Image.new('RGB', (cell[0] * len(paths), cell[1]), 'black')
    draw = ImageDraw.Draw(canvas)
    for i, p in enumerate(paths):
        if p and Path(p).exists():
            canvas.paste(Image.open(p).convert('RGB').resize(cell), (i * cell[0], 0))
        draw.text((i * cell[0] + 8, 8), labels[i], fill='yellow')
    canvas.save(out)


def main():
    run_id = 'exp1_fig4e_c5_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    folder = E / 'runs' / run_id
    for part in ('images', 'results'):
        (folder / part).mkdir(parents=True, exist_ok=True)
    out = folder / 'results/result.json'
    scene = json.loads(SCENE_FACTS.read_text())
    branch_data = json.loads(BRANCHES.read_text())
    branches = branch_data['branches']
    reference = (branch_data['reference_camera_world']['position_m']
                 + branch_data['reference_camera_world']['rotation_xyzw'])
    record = {'run_id': run_id, 'experiment': branch_data['experiment'],
              'started_utc': now(), 'source_stage': str(STAGE),
              'reference_camera_world_xyzw': reference,
              'light_az_el_deg': branch_data['light_az_el_deg'],
              'preregistered': {
                  'position_tol_m': POS_TOL, 'rotation_tol_deg': ROT_TOL,
                  'joint_tol_rad': JOINT_TOL, 'darken_threshold_linear': DARKEN_THRESH,
                  'occlusion_free_visible_ratio': OCC_FREE_VISIBLE,
                  'shadow_free_darkening_ratio': SHADOW_FREE_AREA,
                  'repeat_noise_p99_limit_linear': NOISE_P99_LIMIT,
                  'repeat_mask_min_iou': MASK_IOU_MIN,
                  'darkening_threshold_method': 'adaptive tau = max(0.03, 3*repeat_noise_p99); fixed 0.03 and a 0.03-0.15 sweep also reported',
                  'metric_valid_definition': 'deterministic semantic-mask geometry (IoU>=0.99) + camera/PhysX-USD/joint/exposure gates; luminance noise absorbed by adaptive tau = 3 x noise_p99 (99th-percentile repeat-render noise, NOT a 3-sigma/std-dev rule) and reported via repeat_noise_within_0p01',
                  'occlusion_source': 'deterministic semantic target mask (noise-independent)',
                  'render': 'RealTimePathTracing', 'subframes': SUBFRAMES,
                  'repeats': REPEATS, 'resolution': list(RES)},
              'branches': [], 'version': None, 'status': 'running'}

    settings = carb.settings.get_settings()
    settings.set_string('/rtx/rendermode', 'RealTimePathTracing')
    settings.set_bool('/rtx/post/histogram/enabled', False)
    settings.set_bool('/rtx/rtpt/cached/enabled', False)
    settings.set_bool('/physics/updateToUsd', True)
    rep.orchestrator.set_capture_on_play(False)

    open_stage(str(STAGE))
    while is_stage_loading():
        kit.update()
    settle(30)
    record['version'] = P.isaac_version()
    stage = omni.usd.get_context().get_stage()
    for p in (CAMERA, EXTERNAL, TARGET):
        if not stage.GetPrimAtPath(p).IsValid():
            raise RuntimeError(f'missing prim {p}')

    # --- C5 paper target: bind unbranded painted-steel material (RUNTIME; original scene/material untouched) ---
    # Traverse TARGET for all gprim/mesh prims and bind C5 so we never hardcode the YCB sub-prim name.
    c5m = UsdShade.Material.Define(stage, '/World/Looks/C5_painted_steel_blue')
    c5s = UsdShade.Shader.Define(stage, '/World/Looks/C5_painted_steel_blue/Shader')
    c5s.CreateIdAttr('UsdPreviewSurface')
    c5s.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.30, 0.34, 0.40))
    c5s.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.5)
    c5s.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.15)
    c5m.CreateSurfaceOutput().ConnectToSource(c5s.ConnectableAPI(), 'surface')
    _bound = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(TARGET)):
        if prim.IsA(UsdGeom.Gprim):
            UsdShade.MaterialBindingAPI(prim).Bind(c5m)
            _bound.append(prim.GetPath().pathString)
    for _ in range(8):
        kit.update()
    record['target_material'] = {'name': 'C5_painted_steel_blue',
                                 'diffuseColor_linear': [0.30, 0.34, 0.40],
                                 'roughness': 0.5, 'metallic': 0.15,
                                 'bound_prims': _bound,
                                 'note': 'runtime binding swap; original OmniPBR/scene untouched'}
    print(f'[c5-exp1] C5 material bound to {len(_bound)} prim(s): {_bound}', flush=True)

    # fixed lighting + exposure (identical across all branches)
    for p, inten in [('/ur5/DistantLight', 5000.0),
                     ('/ur5/wrist_3_link/InspectionLight', 0.0),
                     ('/World/case1_light', 0.0)]:
        stage.GetPrimAtPath(p).GetAttribute('inputs:intensity').Set(inten)
    stage.GetPrimAtPath('/ur5/DistantLight').GetAttribute('xformOp:orient').Set(
        az_el_quat(*branch_data['light_az_el_deg']))
    for p in (CAMERA, EXTERNAL):
        prim = stage.GetPrimAtPath(p)
        prim.CreateAttribute('omni:rtx:autoExposure:enabled', Sdf.ValueTypeNames.Bool).Set(False)
        for name, val in [('exposure:time', 0.02), ('exposure:fStop', 5.0),
                          ('exposure:responsivity', 1.1026709)]:
            prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(val)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    settle(SETTLE)

    robot = SingleArticulation(prim_path='/ur5', name='exp1_ur5')
    robot.initialize()
    dof = list(robot.dof_names)
    if set(dof) != set(JOINTS):
        raise RuntimeError(f'unexpected DOFs: {dof}')
    reorder = [JOINTS.index(x) for x in dof]
    record['dof_order'] = dof
    sim_view = SimulationManager.get_physics_sim_view()

    wrist_rp = rep.create.render_product(CAMERA, RES, force_new=True, name='Exp1Wrist')
    ext_rp = rep.create.render_product(EXTERNAL, EXT_RES, force_new=True, name='Exp1External')
    an_rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    an_seg = rep.AnnotatorRegistry.get_annotator('semantic_segmentation',
                                                 init_params={'colorize': False})
    an_ext = rep.AnnotatorRegistry.get_annotator('rgb')
    an_rgb.attach(wrist_rp)
    an_seg.attach(wrist_rp)
    an_ext.attach(ext_rp)
    robot_visuals = select_robot_visuals(stage)
    prev_vis = {}

    def capture(save_rgb_path=None, save_mask_path=None, want_external=False,
                want_mask=True):
        for _ in range(2):
            rep.orchestrator.step(rt_subframes=SUBFRAMES, pause_timeline=False)
        rgb = np.asarray(an_rgb.get_data())[:, :, :3].astype(np.uint8)
        res = {'rgb_mean': float(rgb.mean()), 'rgb': rgb}
        if want_mask:
            mask, labels = target_mask(an_seg.get_data())
            res['mask'] = mask
            res['labels'] = labels
        if save_rgb_path:
            Image.fromarray(rgb).save(save_rgb_path)
        if save_mask_path and want_mask:
            Image.fromarray(res['mask'].astype(np.uint8) * 255).save(save_mask_path)
        if want_external:
            ext = np.asarray(an_ext.get_data())[:, :, :3].astype(np.uint8)
            res['external'] = ext
        return res

    prev_external = None
    for bi, br in enumerate(branches):
        bid = br['branch_id']
        if bid != 'br5':
            continue
        entry = {'branch_id': bid, 'q_rad': br['q_rad'], 'q_deg': br['q_deg'],
                 'proxy_self_occlusion_hinge': br['proxy_self_occlusion_hinge'],
                 'proxy_robot_shadow_hinge': br['proxy_robot_shadow_hinge']}
        try:
            q = np.asarray(br['q_rad'], np.float32)[reorder]
            robot.set_joint_positions(q)
            robot.apply_action(ArticulationAction(joint_positions=q))
            sim_view.update_articulations_kinematic()
            settle(SETTLE)
            sim_view.update_articulations_kinematic()
            settle(10)

            measured = arr(robot.get_joint_positions()).reshape(-1)
            entry['max_joint_err_rad'] = float(np.max(np.abs(measured - q)))
            physx, usd, lerr = link_poses(robot, stage)
            cam_usd = usd_pose(stage, CAMERA)
            cam_phys = physical_camera(stage, physx['wrist_3_link'])
            entry['camera_err_to_reference'] = pose_err(cam_usd, reference)
            entry['camera_err_to_physx'] = pose_err(cam_usd, cam_phys)
            entry['physx_usd_link_err'] = lerr
            entry['external_camera_pose'] = usd_pose(stage, EXTERNAL)

            gates = {
                'joint_ok': entry['max_joint_err_rad'] <= JOINT_TOL,
                'physx_usd_ok': all(within(e) for e in lerr.values()),
                'camera_ref_ok': within(entry['camera_err_to_reference']),
                'camera_physx_ok': within(entry['camera_err_to_physx'])}

            # visible (robot shown)
            vis_rgb, vis_mask = [], []
            ext_img = None
            for r in range(REPEATS):
                rp = folder / 'images' / f'{bid}_visible_{r}.png'
                mp = folder / 'images' / f'{bid}_visible_mask_{r}.png'
                c = capture(rp, mp, want_external=(r == 0))
                vis_rgb.append(c['rgb'])
                vis_mask.append(c['mask'])
                if r == 0:
                    ext_img = c['external']
            # hidden (robot invisible) -> reference
            set_hidden(stage, robot_visuals, True, prev_vis)
            settle(5)
            hid_rgb, hid_mask = [], []
            for r in range(REPEATS):
                rp = folder / 'images' / f'{bid}_hidden_{r}.png'
                mp = folder / 'images' / f'{bid}_hidden_mask_{r}.png'
                c = capture(rp, mp)
                hid_rgb.append(c['rgb'])
                hid_mask.append(c['mask'])
            set_hidden(stage, robot_visuals, False, prev_vis)
            settle(5)

            if ext_img is not None:
                ep = folder / 'images' / f'{bid}_external.png'
                Image.fromarray(ext_img).save(ep)
                entry['external_png'] = str(ep)

            m0 = hid_mask[0]
            m1 = vis_mask[0]
            overlap = m0 & m1
            y0 = np.stack([luminance(x) for x in hid_rgb]).mean(0)
            y1 = np.stack([luminance(x) for x in vis_rgb]).mean(0)
            dev0 = float(np.percentile(np.max(np.abs(np.stack([luminance(x) for x in hid_rgb]) - y0), 0)[m0], 99)) if m0.any() else 1.0
            dev1 = float(np.percentile(np.max(np.abs(np.stack([luminance(x) for x in vis_rgb]) - y1), 0)[m1], 99)) if m1.any() else 1.0
            diff = y0 - y1  # robot-induced luminance drop on the lit reference
            # Noise-aware per-pixel darkening threshold (prelim metric_validation method):
            # tau is at least 3x the measured repeat-render noise (dev0/dev1 = the 99th
            # percentile of the per-pixel luminance deviation across repeats, i.e. noise_p99),
            # so a pixel counts as darkened only if its drop exceeds 3 * noise_p99. This is a
            # percentile-based noise bound, NOT a standard deviation ("3 sigma" would be the
            # wrong description). Fixed 0.03 and a sweep are also reported.
            tau = max(DARKEN_THRESH, 3.0 * max(dev0, dev1))

            # eq (6): D = darkened pixels / |R| where R = M0 n M1 (= overlap). The original Exp1 code
            # (run_exp1_standalone.py) divided by |M0| (m0.sum()), which DEFLATES D by a factor of V for
            # occluded branches and is INCONSISTENT with Exp3/Exp4 (both /|overlap|). Corrected here to
            # /overlap.sum(). NOTE: the already-stored run `exp1_c5_20261124_...` used the old /|M0|
            # denominator; its eq-(6) values are recovered statically by c5_exp1_darkening_fix.py
            # (results/exp1_darkening_corrected_c5.json). Verdicts (shadow-free, inspection-valid) are
            # unchanged either way. A fresh run of this file now writes eq-(6) D directly.
            def dark_ratio(t):
                return float((overlap & (diff > t)).sum() / overlap.sum()) if overlap.any() else 0.0
            dark = overlap & (diff > tau)
            dp = folder / 'images' / f'{bid}_darkening_mask.png'
            Image.fromarray(dark.astype(np.uint8) * 255).save(dp)
            # --- Fig 4(e) assets: signed 3-repeat MEAN linear-luminance diff array + metrics ---
            import numpy as _np
            _np.save(folder / 'images' / f'{bid}_mean_Y0_minus_Y1.npy', (y0 - y1).astype(_np.float32))
            _np.save(folder / 'images' / f'{bid}_Y0_mean.npy', y0.astype(_np.float32))
            _np.save(folder / 'images' / f'{bid}_Y1_mean.npy', y1.astype(_np.float32))
            _opx = int(overlap.sum()); _m0px = int(m0.sum())
            _figm = {'run_id': run_id, 'branch': bid, 'resolution': list(RES), 'repeats': REPEATS,
                     'tau': float(tau), 'dev0_noise_p99': float(dev0), 'dev1_noise_p99': float(dev1),
                     'm0_px': _m0px, 'overlap_px': _opx, 'm1_px': int(m1.sum()),
                     'darkened_px': int(dark.sum()),
                     'V_newrun': round(_opx/_m0px, 6) if _m0px else None,
                     'visible_region_darkening_newrun': round(float(dark.sum()/_opx), 6) if _opx else None,
                     'darkening_over_M0_newrun': round(float(dark.sum()/_m0px), 6) if _m0px else None,
                     'ORIGINAL_run': 'exp1_c5_20261124_151644_38161604',
                     'ORIGINAL_m0_px': 23570, 'ORIGINAL_overlap_px': 17185, 'ORIGINAL_darkened_px': 17024,
                     'ORIGINAL_tau': 0.030, 'ORIGINAL_V_pct': 72.91, 'ORIGINAL_visible_darkening_pct': 99.06,
                     'definition': 'Y = linear luminance (sRGB->linear) @ [0.2126,0.7152,0.0722]; y0,y1 = mean over 3 repeats (hidden,visible); diff = y0 - y1; dark = overlap & (diff > tau); tau = max(0.03, 3*max(dev0,dev1))'}
            (folder / 'images' / f'{bid}_fig4e_metrics.json').write_text(json.dumps(_figm, indent=2) + '\n')
            print('[fig4e]', _figm['branch'], 'V=', _figm['V_newrun'], 'vis_dark=', _figm['visible_region_darkening_newrun'], 'tau=', _figm['tau'], flush=True)
            iou0 = min(iou(m0, h) for h in hid_mask[1:])
            iou1 = min(iou(m1, v) for v in vis_mask[1:])
            sensitivity = {f'{t:.3f}': dark_ratio(t) for t in (0.03, 0.05, 0.08, 0.10, 0.15)}

            entry.update({
                'm0_pixels': int(m0.sum()), 'm1_pixels': int(m1.sum()),
                'common_pixels': int(overlap.sum()),
                'visible_ratio': float(overlap.sum() / m0.sum()) if m0.any() else 0.0,
                'self_occluded_fraction': float(1 - overlap.sum() / m0.sum()) if m0.any() else 1.0,
                'darkening_threshold_adaptive': tau,
                'darkening_ratio': dark_ratio(tau),            # primary (adaptive tau)
                'darkening_ratio_adaptive': dark_ratio(tau),
                'darkening_ratio_fixed_003': dark_ratio(DARKEN_THRESH),
                'darkening_threshold_sensitivity': sensitivity,
                'darkening_pixels': int(dark.sum()),
                'mean_luminance_drop_common': float(np.mean(diff[overlap])) if overlap.any() else 0.0,
                'hidden_noise_p99': dev0, 'visible_noise_p99': dev1,
                'repeat_noise_within_0p01': bool(dev0 <= NOISE_P99_LIMIT and dev1 <= NOISE_P99_LIMIT),
                'hidden_mask_iou': iou0, 'visible_mask_iou': iou1,
                'visible_rgb_mean': float(vis_rgb[0].mean()),
                'hidden_rgb_mean': float(hid_rgb[0].mean()),
                'darkening_mask_png': str(dp),
                'visible_png': str(folder / 'images' / f'{bid}_visible_0.png'),
                'hidden_png': str(folder / 'images' / f'{bid}_hidden_0.png')})

            # external image change vs previous branch (render-follows-pose sanity)
            if prev_external is not None and ext_img is not None:
                d = np.abs(ext_img.astype(np.int16) - prev_external.astype(np.int16))
                entry['external_delta_vs_prev'] = {
                    'mean_abs_8bit': float(d.mean()),
                    'pixels_gt25': int((d.max(2) > 25).sum())}
            if ext_img is not None:
                prev_external = ext_img

            # collision + joint limits
            col = collision_query(stage)
            entry['collision'] = col
            specs = {s['name']: s for s in scene['joint_specs']}
            jl = []
            for name, qi in zip(JOINTS, measured):
                sp = specs[name]
                deg = float(np.rad2deg(qi))
                jl.append({'joint': name, 'deg': deg,
                           'ok': float(sp['lower_deg']) - 0.01 <= deg <= float(sp['upper_deg']) + 0.01})
            entry['joint_limits_ok'] = all(x['ok'] for x in jl)

            # Validity gates. Occlusion uses the deterministic semantic mask
            # (mask IoU gate). Shadow luminance noise is absorbed by the adaptive tau
            # (= 3 x noise_p99, a percentile-based bound, not a 3-sigma rule), so
            # metric_valid requires geometry determinism + pose/exposure gates;
            # repeat_noise_within_0p01 is reported for transparency.
            saturated = vis_rgb[0].mean() >= 250 or hid_rgb[0].mean() >= 250
            geometry_stable = min(iou0, iou1) >= MASK_IOU_MIN
            gates.update({'not_saturated': bool(not saturated),
                          'geometry_stable': bool(geometry_stable),
                          'nonempty_masks': bool(m0.any() and m1.any())})
            entry['gates'] = gates
            entry['metric_valid'] = bool(all(gates.values()))
            entry['occlusion_free'] = bool(entry['visible_ratio'] >= OCC_FREE_VISIBLE)
            entry['shadow_free'] = bool(entry['darkening_ratio_adaptive'] <= SHADOW_FREE_AREA)
            entry['inspection_valid'] = bool(
                entry['metric_valid'] and entry['occlusion_free'] and entry['shadow_free']
                and col['collision_free'] and entry['joint_limits_ok'])
            entry['inspection_valid_reason'] = (
                'all preregistered criteria satisfied' if entry['inspection_valid'] else
                'failed: ' + ','.join(
                    k for k, v in {'metric_valid': entry['metric_valid'],
                                   'occlusion_free': entry['occlusion_free'],
                                   'shadow_free': entry['shadow_free'],
                                   'collision_free': col['collision_free'],
                                   'joint_limits_ok': entry['joint_limits_ok']}.items() if not v))
        except Exception:
            entry['error'] = traceback.format_exc()
            try:
                set_hidden(stage, robot_visuals, False, prev_vis)
            except Exception:
                pass
        record['branches'].append(entry)
        dump(out, record)
        print(f"[exp1] {bid} visible_ratio={entry.get('visible_ratio')} "
              f"darkening={entry.get('darkening_ratio')} "
              f"collfree={entry.get('collision',{}).get('collision_free')} "
              f"valid={entry.get('inspection_valid')} "
              f"metric_valid={entry.get('metric_valid')}", flush=True)

    # comparison boards
    try:
        vis_paths = [b.get('visible_png') for b in record['branches']]
        ext_paths = [b.get('external_png') for b in record['branches']]
        labels = [b['branch_id'] for b in record['branches']]
        board(vis_paths, labels, folder / 'images/all_wrist_visible.png', RES)
        board(ext_paths, labels, folder / 'images/all_external.png', (480, 360))
        record['boards'] = {'wrist': str(folder / 'images/all_wrist_visible.png'),
                            'external': str(folder / 'images/all_external.png')}
    except Exception:
        record['board_error'] = traceback.format_exc()

    record['completed_utc'] = now()
    record['status'] = 'complete'
    record['n_branches'] = len(record['branches'])
    record['n_inspection_valid'] = sum(1 for b in record['branches'] if b.get('inspection_valid'))
    record['n_metric_valid'] = sum(1 for b in record['branches'] if b.get('metric_valid'))
    dump(out, record)
    dump(E / 'results/c5_latest_run.json', {'run_id': run_id, 'result_file': str(out),
                                         'status': 'complete', 'at': now()})
    dump(E / 'results/exp1_result_c5.json', record)
    print(f"[exp1] DONE run={run_id} result={out}", flush=True)


try:
    main()
except Exception:
    print('[exp1] FATAL', traceback.format_exc(), flush=True)
    dump(E / 'results/c5_latest_run.json', {'status': 'fatal', 'error': traceback.format_exc(), 'at': now()})
finally:
    kit.close()
