# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `exp3_measure_target.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Exp3 — measure the ACTUAL target (pudding box in /ur5/Cube) bounding box.
The reused shadow/occlusion proxy's box-corner model needs the real half-extent; the prior
(0.057,0.045,0.019) was the PLAIN cube and must NOT be assumed. Reports world-aligned size,
the base-frame (robot /ur5 frame) half-extents, and the base-frame target center.
Run: $ISAAC_SIM/python.sh exp3_measure_target.py
"""
import json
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
E3 = P.workdir('exp3')  # write target
STAGE = P.SCENE_USD
TARGET = '/ur5/Cube'; BASE = '/ur5'
from isaacsim import SimulationApp  # noqa
kit = SimulationApp({'headless': True})
import numpy as np  # noqa
import omni.usd  # noqa
from isaacsim.core.experimental.utils.stage import is_stage_loading, open_stage  # noqa
from pxr import Gf, Usd, UsdGeom  # noqa
open_stage(str(STAGE))
while is_stage_loading():
    kit.update()
for _ in range(20):
    kit.update()
stage = omni.usd.get_context().get_stage()
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
# world-aligned bbox
wb = cache.ComputeWorldBound(stage.GetPrimAtPath(TARGET)).ComputeAlignedRange()
wmin, wmax = np.array(wb.GetMin()), np.array(wb.GetMax()); wsize = wmax - wmin
# base-frame: transform the target's untransformed bound into the /ur5 base frame
xf = UsdGeom.XformCache(Usd.TimeCode.Default())
t_l2w = Gf.Transform(xf.GetLocalToWorldTransform(stage.GetPrimAtPath(TARGET))).GetMatrix()
base_l2w = Gf.Transform(xf.GetLocalToWorldTransform(stage.GetPrimAtPath(BASE))).GetMatrix()
local = cache.ComputeLocalBound(stage.GetPrimAtPath(TARGET)).ComputeAlignedRange()
lmin, lmax = np.array(local.GetMin()), np.array(local.GetMax())
# 8 local corners -> base frame
to_base = t_l2w * base_l2w.GetInverse()
corners_local = [Gf.Vec3d(x, y, z) for x in (lmin[0], lmax[0]) for y in (lmin[1], lmax[1]) for z in (lmin[2], lmax[2])]
corners_base = np.array([list(to_base.Transform(c)) for c in corners_local])
bmin, bmax = corners_base.min(0), corners_base.max(0)
bcenter = 0.5 * (bmin + bmax); bhalf = 0.5 * (bmax - bmin)
out = {'target_prim': TARGET,
       'world_aligned': {'min': wmin.tolist(), 'max': wmax.tolist(), 'size_m': wsize.tolist()},
       'base_frame': {'center': bcenter.tolist(), 'half_extent': bhalf.tolist(),
                      'min': bmin.tolist(), 'max': bmax.tolist()},
       'note': 'base_frame.half_extent replaces the prior plain-cube (0.057,0.045,0.019) for the proxy corner model; '
               'top-face (camera-visible) corners = center +/- (hx,hy) at z=center_z+hz'}
(E3 / 'results/exp3_target_bbox.json').write_text(json.dumps(out, indent=2) + '\n')
print('[tgt] world size (m):', np.round(wsize, 4).tolist())
print('[tgt] base-frame center:', np.round(bcenter, 4).tolist(), 'half_extent:', np.round(bhalf, 4).tolist())
print('[tgt] wrote results/exp3_target_bbox.json', flush=True)
kit.close()
