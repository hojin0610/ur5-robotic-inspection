# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `c5_setup.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""C5 target setup & verification (paper target = painted steel blue-gray).
(1) Record C5 exact shape/size/material/color/paths.
(2) Verify C5 is a MATERIAL-ONLY change: same mesh path, same local bbox extent, same world transform/scale, same
    semantic label as the branded pilot — material (binding swap) differs only.
(3) Save a SEPARATE persistent version `scene/c5_target_override.usda` (sublayer the original + author C5 material +
    binding), WITHOUT modifying the original scene file; verify it opens and the C5 material is bound and geometry
    identical.
Writes results/c5_target_spec.json. Run: $ISAAC_SIM/python.sh c5_setup.py
"""
import json
from pathlib import Path
import numpy as np
# --- repository bootstrap (added for the public package) ---
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
# --- end bootstrap ---
E4G = P.workdir('exp4')  # write target (the archived override layer is configs/scene/c5_target_override.usda)
STAGE = P.SCENE_USD
C5_SCENE = E4G / 'scene/c5_target_override.usda'
C5_SCENE.parent.mkdir(parents=True, exist_ok=True)
MESH = '/ur5/Cube/_08_pudding_box'; TARGET = '/ur5/Cube'
# C5 spec (exactly the approved preview candidate C5_painted_steel_blue)
C5 = {'name': 'C5_painted_steel_blue', 'diffuseColor_linear': [0.30, 0.34, 0.40], 'roughness': 0.50, 'metallic': 0.15,
      'shader': 'UsdPreviewSurface', 'textures': 'none (brand diffuse_texture removed)', 'colorspace': 'linear (UsdPreviewSurface diffuseColor)'}
from isaacsim import SimulationApp
kit = SimulationApp({'headless': True})
import omni.usd, carb.settings
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
carb.settings.get_settings().set_bool('/physics/updateToUsd', True)
open_stage(str(STAGE))
while is_stage_loading():
    kit.update()
for _ in range(30):
    kit.update()
stage = omni.usd.get_context().get_stage()
meshprim = stage.GetPrimAtPath(MESH)
cubeprim = stage.GetPrimAtPath(TARGET)


def local_extent(prim):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeLocalBound(prim).ComputeAlignedRange()
    mn, mx = r.GetMin(), r.GetMax(); return [round(mx[i] - mn[i], 6) for i in range(3)]


def world_corners(prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]); bb = cache.ComputeWorldBound(prim); m = bb.GetMatrix(); rng = bb.GetRange(); mn, mx = rng.GetMin(), rng.GetMax()
    return [[round(float(p[i]), 6) for i in range(3)] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2]) for p in [m.Transform(Gf.Vec3d(x, y, z))]]


# (1)+(2) record BEFORE (branded) geometry
orig_mat = UsdShade.MaterialBindingAPI(meshprim).ComputeBoundMaterial()[0]
ext_before = local_extent(meshprim); corners_before = world_corners(cubeprim)
sem = cubeprim.GetAttribute('semantic:Semantics:params:semanticData'); sem_val = sem.Get() if sem else None
scale_op = None
for op in UsdGeom.Xformable(cubeprim).GetOrderedXformOps():
    if 'scale' in op.GetName().lower():
        scale_op = list(op.Get()) if op.Get() is not None else None
# apply C5 binding swap (runtime) and re-check geometry unchanged
c5mat = UsdShade.Material.Define(stage, '/World/Looks/C5_painted_steel_blue')
c5sh = UsdShade.Shader.Define(stage, '/World/Looks/C5_painted_steel_blue/Shader'); c5sh.CreateIdAttr('UsdPreviewSurface')
c5sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*C5['diffuseColor_linear']))
c5sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(C5['roughness']))
c5sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(C5['metallic']))
c5mat.CreateSurfaceOutput().ConnectToSource(c5sh.ConnectableAPI(), 'surface')
UsdShade.MaterialBindingAPI(meshprim).Bind(c5mat)
for _ in range(8):
    kit.update()
ext_after = local_extent(meshprim); corners_after = world_corners(cubeprim)
bound_after = UsdShade.MaterialBindingAPI(meshprim).ComputeBoundMaterial()[0]
material_only = (ext_before == ext_after) and (np.max(np.abs(np.array(corners_before) - np.array(corners_after))) == 0.0) and (bound_after.GetPath().pathString == '/World/Looks/C5_painted_steel_blue')

spec = {'target': 'C5 (paper target)', 'shape': 'UNCHANGED original mesh (YCB 008_pudding_box)', 'mesh_path': MESH,
        'local_bbox_extent_m_before': ext_before, 'local_bbox_extent_m_after_C5': ext_after,
        'world_bbox_corner_maxdiff_m': float(np.max(np.abs(np.array(corners_before) - np.array(corners_after)))),
        'scale_xformop': scale_op, 'semantic_label': sem_val,
        'orig_material_path': orig_mat.GetPath().pathString, 'removed_map': 'Materials/Textures/008_pudding_box_COLOR.png',
        'c5_material': C5, 'c5_material_path': '/World/Looks/C5_painted_steel_blue',
        'material_only_change_confirmed': bool(material_only),
        'original_scene_preserved': str(STAGE), 'c5_separate_version': str(C5_SCENE),
        'preview_source': 'results/target_candidates/C5_painted_steel_blue.png (approved)'}
print('material_only_change_confirmed:', material_only)
print('local extent before/after:', ext_before, ext_after, '| world corner maxdiff:', spec['world_bbox_corner_maxdiff_m'])

# (3) save SEPARATE persistent C5 version: new root layer sublayers the original, authors C5 material + binding
try:
    newlayer = Sdf.Layer.CreateNew(str(C5_SCENE))
    newlayer.subLayerPaths.append(str(STAGE))
    st2 = Usd.Stage.Open(newlayer)
    m2 = UsdShade.Material.Define(st2, '/World/Looks/C5_painted_steel_blue')
    s2 = UsdShade.Shader.Define(st2, '/World/Looks/C5_painted_steel_blue/Shader'); s2.CreateIdAttr('UsdPreviewSurface')
    s2.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*C5['diffuseColor_linear']))
    s2.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(C5['roughness']))
    s2.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(C5['metallic']))
    m2.CreateSurfaceOutput().ConnectToSource(s2.ConnectableAPI(), 'surface')
    mp2 = st2.GetPrimAtPath(MESH)
    UsdShade.MaterialBindingAPI(mp2).Bind(m2)
    st2.GetRootLayer().Save()
    # verify re-open
    st3 = Usd.Stage.Open(str(C5_SCENE))
    b3 = UsdShade.MaterialBindingAPI(st3.GetPrimAtPath(MESH)).ComputeBoundMaterial()[0]
    ext3 = [round(x, 6) for x in [UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeLocalBound(st3.GetPrimAtPath(MESH)).ComputeAlignedRange().GetSize()[i] for i in range(3)]]
    spec['c5_scene_verify'] = {'opens': True, 'bound_material': b3.GetPath().pathString, 'local_extent_m': ext3,
                               'mesh_present': bool(st3.GetPrimAtPath(MESH).IsValid()), 'robot_present': bool(st3.GetPrimAtPath('/ur5').IsValid())}
    print('c5 scene saved+verified:', spec['c5_scene_verify'])
except Exception as e:
    import traceback
    spec['c5_scene_verify'] = {'opens': False, 'error': traceback.format_exc()}
    print('c5 scene export FAILED (will use runtime binding swap for eval instead):', e)

(E4G / 'results/c5_target_spec.json').write_text(json.dumps(spec, indent=2, default=str) + '\n')
print('wrote', E4G / 'results/c5_target_spec.json')
kit.close()
