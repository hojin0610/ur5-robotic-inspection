# Experiment 4: held-out validation of sight- and illumination-aware selection

25 new placements (seed 5050, disjoint from Experiments 2 and 3), with eight stored IK configurations each,
under the fixed light G1 and a per-placement stress light S1. Selection uses geometry only:

| Rule | Selects among the eligible configurations (pose reached, collision-free, no target contact) |
|---|---|
| Pose | minimum joint distance ||q − q_start||₂ |
| Occ | minimum sight-path obstruction O (mesh, 4 rays) |
| Shadow | minimum illumination-path obstruction S (mesh, 81 rays) |
| Full | minimum S among configurations with O = 0 |
| Oracle | minimum rendered D among measurable configurations with V ≥ 0.99 (evaluation only) |

Ties go to the lowest stored branch index. Each configuration is rendered under both lights, and
success means V ≥ 0.99 and a measurable D ≤ 0.05.

Paper: Secs. 4.3–4.6; **Fig. 4(d)** (illumination-dependent feasibility), **Fig. 5** (R_vis over 324 light
directions), **Fig. 6** (validation of O and S; success and mean D per rule), **Fig. 7** (distribution of D,
wrist images), **Table 4** (h004 example, see `supplementary/additional_renders/h004_light_direction`),
**Table 5** (capsule vs mesh, `supplementary/geometry_representation`), **Table 6, A11, A12** (computational cost,
`supplementary/computational_cost`), **Table A7** (success and mean D), **Table A8** (S as a predictor of
D > 0.05, ranking, regret), **Table A9** (sensitivity, `supplementary/threshold_sensitivity`), **Table A10**
(`supplementary/photometric_discrepancy`).

## Steps

| # | Command | Needs | Output (`outputs/exp4/…`) | Archived copy |
|---|---|---|---|---|
| 1 | `python experiments/exp4/gen_finalval2.py` | CPU, ~1.5 min | `results/finalval2_cases.json` | `data/exp4/finalval2_cases.json` |
| 2 | `$ISAAC_SIM/python.sh experiments/exp4/finalval2_fkgeom_mesh.py` | Isaac Sim | `results/finalval2_geom.json`, `results/finalval2_fk.json` (eligibility, capsule O, mesh S) | `data/exp4/finalval2_geom.json`, `finalval2_fk.json` |
| 3 | `$ISAAC_SIM/python.sh experiments/exp4/c5_setup.py` | Isaac Sim | target material override and specification | `configs/scene/c5_target_override.usda`, `configs/c5_target_spec.json` |
| 4 | `$ISAAC_SIM/python.sh experiments/exp4/c5_render.py [start] [end]` | Isaac Sim + GPU, ~5.5 min per placement | `results/c5_finalval2_render.json` (V, D of all 400 configuration–light pairs) | `data/exp4/c5_finalval2_render.json` |
| 5 | `python experiments/exp4/exp4_mesh_selection.py` | CPU, ~1 min, UR5 mesh cache (or `--no-recompute`) | `results/exp4_mesh_selection.json`, `exp4_mesh_candidates.csv`, `exp4_mesh_placement_light.csv` | `results/exp4/` |
| 6 | `python experiments/exp4/exp4_rvis_light_sweep.py` | CPU, ~13 min on 24 cores, UR5 mesh cache (or `--no-recompute`) | `results/exp4_rvis_S_sweep.csv` (S of 200 configurations × 324 directions), `exp4_rvis_summary.json` | `results/exp4/` |
| 7 | `python experiments/exp4/c5_eval.py` | CPU | `results/c5_finalval2_eval.json` (per-placement bookkeeping of the rendered values) | `results/exp4/c5_finalval2_eval.json` |
| 8 | `$ISAAC_SIM/python.sh experiments/exp4/c5_images.py` | Isaac Sim + GPU | wrist and external views of h000 G1 (Pose, Full) | `data/exp4/c5_images/` |
| 9 | `$ISAAC_SIM/python.sh experiments/exp4/fig7_capture_h023_s1.py` | Isaac Sim + GPU | separate capture of h023 / S1 (Full br2, Oracle br4) with its V and D | `data/exp4/fig7_h023_s1_capture/` |
| – | `$ISAAC_SIM/python.sh experiments/exp4/build_mesh_cache.py --fetch-asset --install` | Isaac Sim | `configs/scene/ur5_base.usd` (from the Isaac Sim asset library), `outputs/geometry/ur5_mesh_cache.npz`, installed as `data/geometry/ur5_mesh_cache.npz` | not included (Isaac Sim asset) |

Notes

* **UR5 asset.** Steps 2–4, 8 and 9 (Isaac Sim) need the UR5 robot layer `configs/scene/ur5_base.usd`. Steps 5
  and 6 run ray tests with the mesh cache derived from it; `--no-recompute` uses the archived values instead.
  Neither file is included in this repository. `build_mesh_cache.py --fetch-asset --install` prepares both
  from your Isaac Sim installation; see the main [README](../../README.md#ur5-robot-asset-not-included).
* **Step 5 is the analysis of Secs. 4.4–4.5.** It computes O for the 200 postures from the cached link meshes and
  uses the archived S of step 2 (it also recomputes S: 398 of 400 agree; h003 br7 under G1 and S1 differs by one
  grazing ray, and its D is not measurable). Results: success G1/S1 = Pose 9/9, Occ 15/12, Shadow 25/24,
  Full 25/24, Oracle 25/24, random branch 7.8/7.8 of 25; Full vs Pose +16/+15 and vs Occ +10/+12 with Holm p
  0.000183 / 0.000305 / 0.003906 / 0.001953; regret 0.00133; Table A8 TP/FP/FN/TN = 226/33/3/106 and
  recall 0.987, precision 0.873, ROC area 0.943, ρ = 0.919; Fig. 4(d) 196 eligible, 49 / 12 / 12 / 123, 13
  placements. The percentile intervals of Table A8 come from 2,000 placement bootstrap samples (seed 2026);
  their end points differ from the printed ones by at most 0.007 (one 1/50 step for the ranking fractions)
  because the resampling stream of the original computation is not archived.
* **Step 6 is Sec. 4.3** (Eq. 21, Fig. 5): for 324 directions (azimuth labels 5°–355° in 10° steps × elevations
  5°–60°) it evaluates S of every configuration and reports, per placement and direction, the fraction R_vis of the
  minimum-S configurations whose sight path is clear. It also gives the tie-break statistics of App. A.5 and the
  O, S and selections of Table 4. `--no-recompute` summarizes the archived sweep.
* Step 7 keeps the per-placement bookkeeping of the original evaluation, which the repeat-render scripts of
  Table A9 (`supplementary/threshold_sensitivity/code/`) read. Its Occ and Full columns use the capsule sight
  score of the original study; the manuscript reports the mesh-based rules of step 5.
* Step 4 renders the target through `configs/scene/c5_target_override.usda` with 2 repeats of 256 subframes per
  state. Path tracing is stochastic. Re-rendering h000 with this code on 2026-12-30 gave identical V and
  |ΔD| ≤ 0.0026, with the same success outcome for all 16 observations. Render a subset into a separate folder
  (`UR5I_OUTPUT_DIR=…`) so that it does not take the place of the complete archived file in later steps.
* The labels of Fig. 7(b) are the values of the captures shown: h023 from step 9 (0.7486, 0.7439); h000 from the
  original evaluation (Pose V 0.5232, D 0.9843; Full V 0.9999, D 0.00236, printed as 0.0023).
* The geometric evaluation (`src/ur5_inspection/cached_geometry.py`) needs only numpy. The mesh cache is
  exported once from `configs/scene/ur5_base.usd` (see the UR5 asset note above).
