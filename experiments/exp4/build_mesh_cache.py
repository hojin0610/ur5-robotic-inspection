"""Prepare the UR5 robot asset and export its link meshes into the numpy cache of the geometric evaluation.

The UR5 robot layer configs/scene/ur5_base.usd (a sub-layer of the capture scene configs/scene/0521_1.usda) is an
NVIDIA Isaac Sim asset and is not redistributed in this repository. Neither is the cache derived from it,
data/geometry/ur5_mesh_cache.npz, which src/ur5_inspection/cached_geometry.py uses to evaluate the sight-path
measure O and the illumination-path measure S with numpy only. This script

  1. --fetch-asset: copies Isaac/Robots/UniversalRobots/ur5/configuration/ur5_base.usd from the asset library your
     Isaac Sim installation is configured with (isaacsim.storage.native.get_assets_root_path) to
     configs/scene/ur5_base.usd. A file that is already there is kept;
  2. checks the SHA-256 of configs/scene/ur5_base.usd against the file used for the paper;
  3. exports the seven visual link meshes, the joint constants, the camera offset and the rotation of the light's
     parent prim from the scene into outputs/geometry/ur5_mesh_cache.npz (cached_geometry.build_cache);
  4. compares every array of the new cache with fingerprints of the cache used for the paper;
  5. --install: copies the cache to data/geometry/ur5_mesh_cache.npz, where the experiment scripts read it.

Run from the repository root with Isaac Sim's Python (it provides pxr and omni.client):
    $ISAAC_SIM/python.sh experiments/exp4/build_mesh_cache.py --fetch-asset --install

Both files are listed in .gitignore. Tested with Isaac Sim 6.0.1; the asset libraries of Isaac Sim 5.0, 5.1 and
6.0 contain the same file.
"""
import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402

ap = argparse.ArgumentParser(description='Prepare the UR5 asset and build data/geometry/ur5_mesh_cache.npz')
ap.add_argument('--fetch-asset', action='store_true',
                help='copy ur5_base.usd from the Isaac Sim asset library to configs/scene/ (if not present)')
ap.add_argument('--install', action='store_true',
                help='also copy the cache to data/geometry/ur5_mesh_cache.npz (read by the experiment scripts)')
args = ap.parse_args()

# Fingerprints (dtype, shape, SHA-256 of the array bytes) of the cache used for the paper, 95,694 triangles.
REFERENCE = {
    'R_parent': ('<f8', (3, 3), '590c76a2423138da93a5a2205c40485b24a48166063f1bf517d7448545b2049e'),
    'base_world': ('<f8', (4, 4), '25469988e8adb33b048bf424874b01c1b24b3b9dffb6793f0617016417465830'),
    'cam_rel': ('<f8', (4, 4), '0db07c2e513cb95860208d3957373c184040d9b3b44eee55b522c76187552a94'),
    'j_J0': ('<f8', (6, 4, 4), 'ae7b462a646ee448f26432035d0b371eef6565652f3e6a46c21ab516e3f94fd1'),
    'j_J1inv': ('<f8', (6, 4, 4), '9ca020260b3069f91f82eaf2701165e73f1d73cf0add4850cbcbe50ba3dbfba3'),
    'j_axis': ('<U1', (6,), '764a2ff55911155eaa20a0d7e369d0dd5fc70397c9c0b3aaecddbca7d75cd7ec'),
    'j_b0': ('<i8', (6,), 'f190072c5052f4f440d4a607c25f5bced487c420806c9aab4ca5b0653e72da61'),
    'j_b1': ('<i8', (6,), '5f544d51f4618ae3c5c6bcc2bbb9a8f64f63585665c1440d3075790d5e00ccbd'),
    'link_names': ('<U14', (7,), '09966d18ff9eb9674ffb81315f7ac891621d9b6d84f90d5df57c075680891f1a'),
    'mesh_paths': ('<U41', (7,), 'f31138e4655a558436bd6897ae5ce8af26a53d29dc3de764cb6417075e78e30d'),
    'tris_0': ('<i8', (1932, 3), '5ad50afc3356547e08aac4ad578b3373685adaedd30a5629b021db03f381a22a'),
    'tris_1': ('<i8', (13492, 3), '343b17d8965bf2d41b0e1b8a8742293fa4f48dad6c1592d10454527e701989e4'),
    'tris_2': ('<i8', (29436, 3), '0845e3d19bedfc8f99edf7797d234510a6e032beb611721a3e0b5f98d1ef2e3d'),
    'tris_3': ('<i8', (21028, 3), '64fdb77d27e7982e777d507f7dcae5a785ecdf6cf68952ae869791a7ea6a14ad'),
    'tris_4': ('<i8', (14074, 3), '5bccc256405278936bf0bddf05849effef8e3623b0388c438a9cb94caeaf7907'),
    'tris_5': ('<i8', (14074, 3), '5bccc256405278936bf0bddf05849effef8e3623b0388c438a9cb94caeaf7907'),
    'tris_6': ('<i8', (1658, 3), '92f31e093e1d70cc2ff27164711145e9a18ea222672fa7142357d0833e750adc'),
    'verts_0': ('<f8', (5796, 3), '1aee823f6220a58cfb837c299f808def66fcd8fa0777b64a0e0130da9e3e1bea'),
    'verts_1': ('<f8', (40476, 3), 'c234d2f932cdf90bf061540aacab1a3f343156045a26670da963fefdcc0407a6'),
    'verts_2': ('<f8', (88308, 3), '9d98754e60f3c173389d4cf5a60a5ce1354c5893a4bb78f5c2b174d24366bbfe'),
    'verts_3': ('<f8', (63084, 3), '32ab86dff2c5663b5fdeddae78f147de65cbe625591776672ed61cf65535fddd'),
    'verts_4': ('<f8', (42222, 3), '90b0e495aed8270d165ab70e73e8c7e04dddeee495a9735813512c3b1d471e68'),
    'verts_5': ('<f8', (42222, 3), '0dccb60aaca21faf0d742bebe28554e1c13aff8dcdfaa5da8d1f017664c691e4'),
    'verts_6': ('<f8', (4974, 3), 'ad570100e92eb8d7413c5f3c736cda37a52571e8337c88d08418edac93ac5bfc'),
}

kit = None
need_kit = args.fetch_asset  # omni.client exists only inside a running Kit app
try:
    import pxr  # noqa: F401
except ImportError:  # standalone Isaac Sim exposes pxr only inside a running Kit app
    need_kit = True
if need_kit:
    from isaacsim import SimulationApp
    kit = SimulationApp({'headless': True})


def finish(code, msg=None):
    if msg:
        print(msg, flush=True)
    sys.stdout.flush()
    if kit is not None:  # close() ends the process; Isaac Sim 6 keeps the exit status through exit_code
        try:
            kit.close(exit_code=code)
        except TypeError:
            if code:
                os._exit(code)
            kit.close()
    sys.exit(code)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------ 1-2. UR5 asset
asset = P.UR5_ASSET
if args.fetch_asset:
    if asset.exists():
        print(f'[asset] {P.rel(asset)} is already present; it is not fetched again')
    else:
        from isaacsim.storage.native import get_assets_root_path
        import omni.client
        root = get_assets_root_path()
        if not root:
            finish(2, '[asset] Isaac Sim reports no asset root. Configure the asset library of your Isaac Sim '
                      f'installation, or copy <asset root>/{P.UR5_ASSET_LIBRARY_PATH} to {P.rel(asset)} by hand.')
        src = root.rstrip('/') + '/' + P.UR5_ASSET_LIBRARY_PATH
        asset.parent.mkdir(parents=True, exist_ok=True)
        result = omni.client.copy(src, str(asset))
        print(f'[asset] {src} -> {P.rel(asset)}: {result}')
        if result != omni.client.Result.OK or not asset.exists():
            finish(2, '[asset] copy failed')
if not asset.exists():
    finish(2, f'[asset] {P.rel(asset)} not found.\n' + P.UR5_ASSET_HINT)
if sha256(asset) == P.UR5_ASSET_SHA256:
    print('[asset] SHA-256 matches the UR5 asset used for the paper')
else:
    print(f'[asset] WARNING: the SHA-256 of {P.rel(asset)} differs from the asset used for the paper '
          f'({P.UR5_ASSET_SHA256[:12]}...). The cache and every result that depends on it may differ.')

# ------------------------------------------------------------------ 3-4. cache
import numpy as np  # noqa: E402
import cached_geometry as UG  # noqa: E402

out = P.OUTPUTS / 'geometry' / 'ur5_mesh_cache.npz'
out.parent.mkdir(parents=True, exist_ok=True)
cache = UG.build_cache(P.SCENE_USD)
UG.save_cache(cache, out)
print('[cache] wrote', P.rel(out), ' triangles:', sum(len(cache[f'tris_{i}']) for i in range(len(UG.LINKS))))


def fingerprint(a):
    a = np.ascontiguousarray(a)
    return (a.dtype.str, tuple(a.shape), hashlib.sha256(a.tobytes()).hexdigest())


differ = [k for k in sorted(set(REFERENCE) | set(cache)) if k not in cache or fingerprint(cache[k]) != REFERENCE.get(k)]
if not differ:
    print(f'[cache] all {len(REFERENCE)} arrays are identical to the cache used for the paper')
else:
    print(f'[cache] WARNING: {len(differ)} of {len(REFERENCE)} arrays differ from the cache used for the paper: '
          f'{", ".join(differ)}. Run scripts/verify_reproduction.py to see whether O and S still reproduce.')

# ------------------------------------------------------------------ 5. install
if args.install:
    P.MESH_CACHE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, P.MESH_CACHE)
    print('[cache] installed', P.rel(P.MESH_CACHE))
else:
    print(f'[cache] not installed: re-run with --install, or copy it to {P.rel(P.MESH_CACHE)}')
finish(0)
