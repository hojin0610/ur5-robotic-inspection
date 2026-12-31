"""Repository-relative paths shared by every script in this package.

The archived experiment scripts used absolute paths on the original workstation and wrote their
outputs back into the archive. In this package:

* inputs are read from ``configs/`` and ``data/`` (frozen copies of the archived inputs),
* archived analysis outputs live in ``results/`` (used for comparison only),
* every script writes to ``outputs/<experiment>/`` (or ``$UR5I_OUTPUT_DIR/<experiment>/``),
  so re-running a script can never overwrite the archived files.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / 'src'
LIB = SRC / 'ur5_inspection'
EXPERIMENTS = REPO_ROOT / 'experiments'
CONFIGS = REPO_ROOT / 'configs'
DATA = REPO_ROOT / 'data'
RESULTS = REPO_ROOT / 'results'
SUPPLEMENTARY = REPO_ROOT / 'supplementary'
OUTPUTS = Path(os.environ.get('UR5I_OUTPUT_DIR', str(REPO_ROOT / 'outputs'))).resolve()

# Scene layers (USD). SCENE_USD is the capture scene used by all four experiments
# (robot, target, tables, lights, wrist and external cameras). C5_SCENE_USD sub-layers it and
# re-binds the target to the unbranded painted-steel material used in the paper (C5).
SCENE_DIR = CONFIGS / 'scene'
SCENE_USD = SCENE_DIR / '0521_1.usda'
C5_SCENE_USD = SCENE_DIR / 'c5_target_override.usda'
SCENE_FACTS = CONFIGS / 'scene_facts.json'


def data(exp, *parts):
    """Frozen archived input or raw measurement, e.g. data('exp3', 'exp3_cases.json')."""
    return DATA.joinpath(exp, *parts)


def results(exp, *parts):
    """Archived analysis output, e.g. results('exp4', 'c5_finalval2_eval.json')."""
    return RESULTS.joinpath(exp, *parts)


def workdir(exp):
    """Output root of one experiment; replaces the archived experiment folder as write target.

    Creates ``outputs/<exp>/`` with the ``results/`` and ``runs/`` sub-folders the original
    scripts expect.
    """
    root = OUTPUTS / exp
    for sub in ('results', 'runs'):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def upstream(exp, rel_output, archived):
    """Input produced by an earlier step of the same pipeline.

    Uses ``outputs/<exp>/<rel_output>`` when that step has been re-run in this checkout,
    otherwise the archived copy ``archived``. Prints which one is used.
    """
    regenerated = OUTPUTS / exp / rel_output
    chosen = regenerated if regenerated.exists() else Path(archived)
    tag = 'regenerated' if chosen == regenerated else 'archived'
    print(f'[paths] {tag} input: {rel(chosen)}', flush=True)
    return chosen


def rel(path):
    """Path relative to the repository root when possible (for metadata written to JSON)."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def isaac_version():
    """Isaac Sim version string. ``python.sh`` of a standalone Isaac Sim install exports ISAAC_PATH."""
    root = os.environ.get('ISAAC_PATH') or os.environ.get('ISAAC_SIM_ROOT')
    if root and (Path(root) / 'VERSION').exists():
        return (Path(root) / 'VERSION').read_text().strip()
    return 'unknown (set ISAAC_PATH or ISAAC_SIM_ROOT)'

# UR5 robot layer of the capture scene. It is an NVIDIA Isaac Sim asset and is not redistributed in this
# repository; experiments/exp4/build_mesh_cache.py --fetch-asset copies it from the Isaac Sim asset library.
UR5_ASSET = SCENE_DIR / 'ur5_base.usd'
UR5_ASSET_LIBRARY_PATH = 'Isaac/Robots/UniversalRobots/ur5/configuration/ur5_base.usd'
UR5_ASSET_SHA256 = '6baa929c4a51ea179b3ce150bb294e34b6225da444e24f44040f90286ba6ffcb'

# Link-frame triangle meshes + joint constants exported once from configs/scene/ur5_base.usd
# (experiments/exp4/build_mesh_cache.py); lets the geometric evaluation run with numpy only.
# Derived from the UR5 asset, so it is not redistributed either.
MESH_CACHE = DATA / 'geometry' / 'ur5_mesh_cache.npz'

UR5_ASSET_HINT = (
    'The UR5 robot asset (configs/scene/ur5_base.usd) and the link-mesh cache derived from it\n'
    '(data/geometry/ur5_mesh_cache.npz) are not included in this repository. Prepare both once with Isaac Sim:\n'
    '    $ISAAC_SIM/python.sh experiments/exp4/build_mesh_cache.py --fetch-asset --install\n'
    'See README.md, section "UR5 robot asset". Analyses with an archived alternative accept --no-recompute\n'
    '(exp23_mesh_selection.py, exp4_mesh_selection.py, exp4_rvis_light_sweep.py).')
