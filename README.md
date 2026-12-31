# Kinematic–optical coupling for robot configuration selection in industrial visual inspection

Code and data for the four numerical experiments of the manuscript (UR5 manipulator with a wrist
camera, NVIDIA Isaac Sim). Different inverse-kinematics (IK) configurations that realize the same
camera pose can block the camera's sight paths (self-occlusion) or the light paths to the
target (robot shadow). The geometric measures used for configuration selection are

* **O**: sight-path obstruction. Four rays run from the camera to the corners of the target's top face
  and are tested against the link meshes base … wrist 1. Wrists 2 and 3 carry the camera, so they are not tested.
* **S**: illumination-path obstruction. A 9 × 9 grid on the target's top face casts rays towards the
  light, tested against all seven link meshes. S is the blocked fraction.

The selected configurations are evaluated with image-based measures from paired renders (robot present and robot
hidden): **V** = |M0 ∩ M1| / |M0| (visible fraction of the target) and **D** = the darkened fraction of
the co-visible region R = M0 ∩ M1.

> **Agreement with the manuscript.** The manuscript has been submitted for publication. Table, figure and section
> numbers refer to the submitted version (December 2026). Every numbered result of Experiments 1–4 in that version
> was compared with the output of this code, and almost all are reproduced exactly. The exceptions are listed under
> [Known discrepancies and limitations](#known-discrepancies-and-limitations): bootstrap interval end points, one
> rounded figure label, and a few values whose source data are not in this archive.
>
> **The UR5 robot asset is not included.** It is an NVIDIA Isaac Sim asset. The analyses run without it, but
> recomputing the ray tests and rendering need it. See [UR5 robot asset](#ur5-robot-asset-not-included) for how to
> prepare it in your own Isaac Sim installation.

## Contents

| Folder | What it holds |
|---|---|
| `src/ur5_inspection/` | Shared modules: UR5 kinematics and capsule proxy (`case1_solver_np.py`), light frame (`light_frame.py`), segment–triangle tests (`tri_dist.py`, `seg_dist.py`, `geom_proxy.py`), cached-mesh evaluation of O and S (`cached_geometry.py`), repository paths (`paths.py`) |
| `experiments/exp1` … `exp4/` | The scripts of each experiment. Each folder has a README with the steps |
| `configs/` | Scene (`scene/0521_1.usda`, `scene/c5_target_override.usda`), target specification, scene facts, summary of all settings (`experiment_settings.json`). The UR5 layer `scene/ur5_base.usd` that the scene uses is not included |
| `data/exp1` … `exp4/` | Archived inputs and raw measurements: IK branches, placements, light conditions, rendered V/D, selected images |
| `data/geometry/` | Not included. The link-mesh cache `ur5_mesh_cache.npz` is created here from the UR5 asset |
| `results/exp1`, `exp2`, `exp4/` | Analysis outputs behind the tables and figures (comparison references); `results/exp2/` holds the joint results of Experiments 2 and 3 |
| `supplementary/` | Analyses behind Tables 4, 5, 6 and A9–A12, and the additional renders used by Table 4 and Experiment 3. See its README |
| `scripts/` | `verify_reproduction.py` (one-command check), `check_manuscript_values.py` (printed values vs result files), `make_figures.py` (data panels of Figs. 4–7), `compare_json.py`, `check_release_safety.py` (scan for paths, addresses and keys before pushing changes) |
| `outputs/` | Created on demand. Every re-run writes here (ignored by git), so archived files are never overwritten |

[PAPER_MAPPING.md](PAPER_MAPPING.md) lists, for every table and figure, the script and the data or result
file it comes from. [VERIFICATION.md](VERIFICATION.md) reports what was re-run and how the results compare
with the archived originals and with the manuscript.

## Environment

| Component | Version used |
|---|---|
| OS | Ubuntu 24.04 (Linux 7.0) |
| Isaac Sim | 6.0.1-rc.7, standalone install, run headless through `SimulationApp` |
| Python | 3.12 (Isaac Sim's bundled interpreter, `python.sh`) |
| numpy / scipy / matplotlib | 2.3.1 / 1.17.0 / 3.10.8 (bundled with Isaac Sim) |
| Hardware | Intel Core i9-14900KF, NVIDIA GeForce RTX 4070 Ti 12 GB, driver 595.99.02 (original runs) |

* Steps that **render** or read USD (`pxr`) need Isaac Sim, the UR5 asset and, for rendering, an RTX GPU. Run them
  with `$ISAAC_SIM/python.sh`, where `ISAAC_SIM` is the Isaac Sim install folder.
* Steps that only **analyse** stored data, and the geometric evaluation with the mesh cache, need only
  numpy, scipy, matplotlib and Pillow (`pip install -r requirements.txt`). Isaac Sim's `python.sh` also works. The
  check without the UR5 asset was also run with numpy 2.5.4, scipy 1.18.1, matplotlib 3.10.9 and Pillow 12.3 and
  gave the same results.
* All commands below are run from the repository root.

## UR5 robot asset (not included)

The scene `configs/scene/0521_1.usda` uses the UR5 robot layer `configs/scene/ur5_base.usd`. The geometric
evaluation of O and S uses a numpy cache of its seven visual link meshes, `data/geometry/ur5_mesh_cache.npz`. The
layer is the file `Isaac/Robots/UniversalRobots/ur5/configuration/ur5_base.usd` of the NVIDIA Isaac Sim asset
library, and the cache is derived from it. Both are subject to NVIDIA's licence terms for Isaac Sim, so neither is
redistributed here. The asset libraries of Isaac Sim 5.0, 5.1 and 6.0 contain the same file, which is the one used
for the paper (SHA-256 `6baa929c4a51ea179b3ce150bb294e34b6225da444e24f44040f90286ba6ffcb`, 7,236,050 bytes).

To prepare both once:

1. Install NVIDIA Isaac Sim (standalone install, tested with 6.0.1) and accept its licence.
2. From the repository root, run

   ```bash
   $ISAAC_SIM/python.sh experiments/exp4/build_mesh_cache.py --fetch-asset --install
   ```

   The script
   * copies the UR5 layer from the asset library your Isaac Sim installation is configured with
     (`isaacsim.storage.native.get_assets_root_path()`, by default NVIDIA's public asset server) to
     `configs/scene/ur5_base.usd`, and checks its SHA-256;
   * reads the link meshes, joint constants, camera offset and light frame from the scene and writes
     `outputs/geometry/ur5_mesh_cache.npz` (the whole command took 8 s, including the download);
   * compares each of the 24 arrays of the new cache with fingerprints of the cache used for the paper
     (95,694 triangles), and with `--install` copies the cache to `data/geometry/ur5_mesh_cache.npz`.
3. Run `python scripts/verify_reproduction.py`. With the cache in place it also recomputes the ray tests.

If your Isaac Sim installation has no network access, use a local copy of the Isaac Sim asset library (or a Nucleus
server) as asset root. You can also copy `<asset root>/Isaac/Robots/UniversalRobots/ur5/configuration/ur5_base.usd`
to `configs/scene/ur5_base.usd` yourself and run the command without `--fetch-asset`. Both files are listed in
`.gitignore`, so they are not committed by accident.

This procedure was tested on 2026-12-31 with Isaac Sim 6.0.1. The fetched layer had the expected SHA-256. All 24
arrays of the rebuilt cache were bit-identical to the cache used for the paper, and every step of
`verify_reproduction.py --full` then reproduced the archived results.

## Quick check (no GPU)

```bash
python scripts/verify_reproduction.py          # analyses; with the mesh cache also the ray tests (~75 s, else ~5 s)
python scripts/verify_reproduction.py --full   # + IK enumeration, placement generation and, with the mesh cache,
                                               #   the 324-direction light sweep of Sec. 4.3 (~23 min on 24 cores)
```

The script re-runs every step that does not render. Its outputs go to `outputs/verify/`, and it compares
each regenerated file value by value with the archived file in `data/` or `results/`. It then compares
188 numbers printed in the manuscript with the regenerated results (`scripts/check_manuscript_values.py`),
rebuilds Tables 4, 5, 6 and A9–A12 with their own checks, and draws the data panels of Figs. 4–7.

Without the mesh cache the script prints `ALL RUNNABLE STEPS REPRODUCE THE ARCHIVED RESULTS` and lists what it could
not recompute. The selections of Experiments 2–4 then use the archived O and S of each configuration
(`--no-recompute`). The two steps that consist only of ray tests are skipped: the Experiment 1 mesh measures and the
324-direction sweep. Their archived outputs are still checked against the manuscript.

### What can be reproduced without the UR5 asset

| Task | Without the asset | Verified result |
|---|---|---|
| Analyses of Experiments 1–4 from the archived renders and the archived O and S: V and D, selections, success rates, paired tests, bootstrap intervals (Tables A4–A8, Secs. 4.1–4.5, App. A.1, A.3, A.5) | yes | regenerated files identical to the archived results |
| Tables 4, 5, 6 and A9–A12 rebuilt from the archived supplementary data; the check of 188 printed values; data panels of Figs. 4–7 | yes | tables match; 176 values exact, 12 bootstrap end points approximate (below) |
| IK branches, placements and light conditions of Experiments 1–4 (`--full`) | yes (analytic kinematics, capsule proxy) | identical |
| Ray tests on the link meshes: Experiment 1 O and S and the Fig. 1(c) attribution; O of the 980 candidates of Experiments 2/3; O and the S recheck of Experiment 4; the 324-direction sweep (Fig. 5) | no: needs `data/geometry/ur5_mesh_cache.npz`. The archived outputs are used instead | identical after preparing the asset |
| Rebuilding the mesh cache; USD and PhysX checks (`exp23_geometry_checks.py`, `finalval2_fkgeom_mesh.py`, `exp3_fk_readout.py`, …) | no: needs Isaac Sim and `configs/scene/ur5_base.usd` | cache rebuilt bit-identically from the Isaac Sim asset |
| Rendering: every script that opens the scene to render, including the archived `supplementary/*/code/` | no: needs Isaac Sim, an RTX GPU and `ur5_base.usd`. The supplementary code also reads raw renders of the research archive that are not distributed | not part of the automatic check. A re-render of placement h000 is reported in [VERIFICATION.md](VERIFICATION.md#4-rendering-check) |

## Experiments

| | Question | Scale | Paper |
|---|---|---|---|
| [Exp. 1](experiments/exp1/README.md) | Same camera pose, eight IK branches: do they see and light the target differently? | 1 pose × 8 branches | Figs. 1–3, Table A4 |
| [Exp. 2](experiments/exp2/README.md) | Does sight-path-aware branch selection avoid self-occlusion? | 123 placements × 4 rules | Fig. 4(a), Table A5 |
| [Exp. 3](experiments/exp3/README.md) | Does it also reduce robot-induced darkening under six lights? | 123 placements × 6 lights × 4 rules | Fig. 4(b,c), Table A6 |
| [Exp. 4](experiments/exp4/README.md) | Held-out test of sight- and illumination-aware selection (Pose/Occ/Shadow/Full/Oracle), and the 324-direction light sweep | 25 placements × 8 branches × 2 lights | Figs. 4(d), 5–7, Tables 4–6, A7–A12 |

Experiments 2 and 3 share their placements and selections; their selection and evaluation script is
`experiments/exp2/exp23_mesh_selection.py`, and their combined results are in `results/exp2/`.

Each experiment has three kinds of step:

1. **Generate**, CPU only: IK branches, placements and light conditions. The outputs match the
   archived inputs exactly (checked by `verify_reproduction.py --full`).
2. **Render**, Isaac Sim with a GPU and the UR5 asset: wrist-camera images with the robot present and hidden, from
   which V and D are computed. Path tracing is stochastic, so a re-render gives the same V (mask-based) and D
   within a few 10⁻³. The archived renders are in `data/` and are what the analyses use.
3. **Analyse**, CPU only: statistics and selections. These reproduce the archived results exactly.

## Data and file conventions

* Experiment scripts read inputs from `configs/` and `data/`. They write only to `outputs/<exp>/`, or to
  `$UR5I_OUTPUT_DIR/<exp>/` if that variable is set.
* When a step needs the output of an earlier step, it uses a regenerated file under
  `outputs/` if one exists, and the archived copy otherwise. Each script prints which one it used
  (`[paths] regenerated input` or `[paths] archived input`). Render a *subset* of placements with
  `UR5I_OUTPUT_DIR` set to a separate folder, so that a partial file does not take the place of the complete archived one.
* The experiment scripts are the archived research scripts. The only changes are the repository
  bootstrap at the top, relative paths and output locations, plus clearly marked additive exports. Their
  docstrings still use the original file names. The command lines in the experiment READMEs are the
  ones to use.
* Placement identifiers: `c000`–`c122` are the placements of Exps. 2 and 3. `h000`–`h024` are the
  held-out placements of Exp. 4. Branch `brK` / `bK` is the K-th stored IK branch.
* Light conditions (Table A3): G1 is the fixed distant light (azimuth label 285°, elevation 30°), G2 a random
  distant light, G3 a sampled sphere light, G4 the G1 direction plus two sphere lights; S1 is a random distant
  light near G1 and S2 a per-placement directional hot spot chosen with a geometric obstruction proxy. Experiment 1
  uses azimuth label 270°, elevation 30°. Azimuth labels are given in the frame of the robot base prim
  (see `light_frame.py`).

## Known discrepancies and limitations

Details and the full comparison are in [VERIFICATION.md](VERIFICATION.md#5-comparison-with-the-manuscript).

1. **Bootstrap interval end points.** The point values are reproduced exactly. The percentile intervals depend on
   the resampling stream, which the original computation did not archive. Table A8: end points within 0.007 of the
   printed ones; the fixed-order fraction gives .30–.60 against the printed .32–.60, one step of the 1/50 grid.
   Experiment 2 paired difference (App. A.5): 22.5–39.2 pp against the printed 23.3–39.2 pp.
2. **Fig. 7(b)** prints D = 0.0023 for h000 Full. The archived evaluation gives 0.00236, which rounds to 0.0024.
3. **Table A10 / App. A.6**: the h022 pixel counts (13,079 of 13,122; 10,404 of 10,432) and the projected-mask IoU
   0.99969 come from a capture that is not in this archive. They cannot be checked. The h020 capture distributed here
   registers with IoU 1.0.
4. **App. A.2**: the times of the separate Experiment 1 replay (0.18 / 3.46 / 44.5 / 906.2 ms) have no data file in
   this archive. Neither does the statement that meshes exported at Experiment 1 br5 reproduce S for 394 of 400
   observations. The mesh cache of this repository reproduces S for 398 of 400; the other two (h003 br7 under G1
   and S1) differ by one grazing ray, and their D is not measurable. All selections use the archived S.
5. **Figure layouts.** The camera-ready layouts of Figs. 1–7, A1 and A2 are not included. The repository provides the
   data of every figure, the capture scripts of the image panels and reference plots of the data panels
   (`scripts/make_figures.py`).
6. **Rendering is stochastic.** A re-render gives the same V (mask-based) and D within a few 10⁻³. For placement
   h000, V was identical and D differed by at most 0.0026, with the same success outcome for all 16 observations.
   The archived renders were made with NVIDIA driver 595.99.02, the re-render with 595.112.07.
7. **Without the UR5 asset** the ray tests cannot be recomputed, and their archived outputs are used instead (see
   the table above).

## Third-party assets and licences

* `configs/scene/0521_1.usda` refers to NVIDIA Isaac Sim sample assets (YCB 008 pudding box, shop table,
  optical table) by their public URLs. These assets are not redistributed here.
* The UR5 robot layer `configs/scene/ur5_base.usd` and the link-mesh cache `data/geometry/ur5_mesh_cache.npz` derived
  from it are not redistributed. They are prepared from your own Isaac Sim installation, as described
  [above](#ur5-robot-asset-not-included).
* No licence file has been added to this repository yet. Until one is added, the code and data are not licensed for
  reuse; please contact the authors.

## Citation

A citation will be added when the manuscript is published.
