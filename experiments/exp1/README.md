# Experiment 1: one camera pose, eight IK branches

One fixed 6-D wrist-camera pose above the target, one distant light (label azimuth 270°, elevation 30°).
Multi-start IK finds eight distinct UR5 branches that realize this pose. Each branch is rendered with
the robot present and hidden, and the geometric measures O and S are computed from the link meshes.

Paper: **Fig. 1** (br0, br2, br5 and the cell), **Fig. 2** (paired images of br5), **Fig. 3** (br0 / br2 / br5 and
the measures of all eight branches), **Table A4** (O, S, V, D, feasibility per branch), Sec. 4.1 and Appendices A.1, A.3.

## Steps

| # | Command | Needs | Output (`outputs/exp1/…`) | Archived copy |
|---|---|---|---|---|
| 1 | `python experiments/exp1/enumerate_branches.py` | CPU, ~20 s | `results/offline_branches.json` (8 branches) | `data/exp1/offline_branches.json` |
| 2 | `$ISAAC_SIM/python.sh experiments/exp1/c5_run_exp1.py` | Isaac Sim + GPU | `runs/exp1_c5_<time>_<id>/` (result.json, images) | `data/exp1/runs/exp1_c5_20261124_151644_38161604/` |
| 3 | `python experiments/exp1/c5_exp1_darkening_fix.py` | CPU | `results/exp1_darkening_corrected_c5.json` (V and D on R = M0 ∩ M1) | `results/exp1/exp1_darkening_corrected_c5.json` |
| 4 | `python experiments/exp1/exp1_mesh_measures.py` | CPU, UR5 mesh cache | `results/exp1_mesh_measures.csv` (O, S, V, D, feasibility, first intercepting link of each light path) | `results/exp1/exp1_mesh_measures.csv` |
| 5 | `$ISAAC_SIM/python.sh experiments/exp1/fig2_capture_br5.py` | Isaac Sim + GPU | separate capture of br5 (three repeats per state) | `data/exp1/fig2_br5_capture/` |
| 6 | `python experiments/exp1/exp1_appendix_checks.py` | CPU (numpy, Pillow) | `results/exp1_appendix_checks.json` (camera deviation, Table A4, Fig. 2 pixel counts, fixed-threshold and common-region checks of App. A.3) | `results/exp1/exp1_appendix_checks.json` |

Notes

* **UR5 asset.** Steps 2 and 5 (Isaac Sim) need the UR5 robot layer `configs/scene/ur5_base.usd`, and step 4
  needs the mesh cache derived from it. Neither is included in this repository; see the main [README](../../README.md#ur5-robot-asset-not-included). Without them,
  `results/exp1/exp1_mesh_measures.csv` is the archived output of step 4.
* Step 1 reads the reference camera pose from `data/exp1/offline_candidates.json`. That pose was frozen in a
  preliminary search before the experiment.
* Steps 3 and 4 read the archived render of step 2. Step 2 renders the target with the unbranded
  painted-steel material, which it applies at run time. It uses 3 repeats of 1024 subframes per state.
* Step 3 recomputes D with the co-visible region R = M0 ∩ M1 as the denominator. This is the definition used in the
  paper (the run's own `result.json` stores the earlier |M0|-based value).
* Step 4 uses the cached link meshes (`data/geometry/ur5_mesh_cache.npz`). It reproduces the O and S
  columns of Table A4: br0, br3: 0/4 and 0/81; br2, br4: 0/4 and 54/81; br1, br5, br6, br7: 2/4 and 81/81.
  Tracing each blocked light path from the target towards the light, the first intercepting link at br5 is
  the upper arm for 52 paths and the forearm for 29 (Fig. 1(c)).
* Fig. 2 uses the separate capture of step 5, so its D (0.9905) differs from Fig. 3 / Table A4 (0.9906) in the
  fourth decimal, as the caption states.
* Step 6 reads the archived run (step 2, masks and images of the first repeat) and the capture of step 5. Its
  fixed-threshold checks use the single archived RGB repeat; the 4/3 bound on the repeat noise is the argument
  of Appendix A.3.
