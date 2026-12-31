# Experiments 2 and 3: selection rules and their evaluation (shared)

123 target placements (position, yaw and camera height sampled at random, seed 0): 120 hard placements, each
with at least one sight-path-clear and one sight-path-obstructed configuration according to the capsule
measure, and three all-clear placements (Appendix A.4). For each placement, multi-start IK gives the candidate
configurations that realize the inspection camera pose (980 in total). Four rules select one configuration
each over the eligible set E (pose reached, collision-free, no target overlap, no query error; 960 candidates):

* **Pose**: minimum joint distance ||q − q_start||₂
* **Collision**: minimum capsule collision measure
* **Occ**: minimum mesh sight-path measure O (four corner rays, links base … wrist 1)
* **Occ+Collision**: minimum collision measure among the configurations with minimum O

Ties go to the lowest stored branch index. Experiment 2 scores each selection by the visible fraction V
(V ≥ 0.99), Experiment 3 by the darkened fraction D under six lights (see [../exp3/README.md](../exp3/README.md)).
V depends only on the masks, so the Experiment 2 visibility is the V of the Experiment 3 renders under G1; it is
identical under all six lights.

Paper: **Fig. 4(a)** and **Table A5** (visibility success), **Fig. 4(b,c)** and **Table A6** (darkening),
Sec. 4.2, Appendices A.3 and A.5.

## Steps

| # | Command | Needs | Output (`outputs/exp2/…`) | Archived copy |
|---|---|---|---|---|
| 1 | `python experiments/exp2/generate_exp2_cases.py` | CPU, ~6 min | `results/exp2_cases.json` (placements, IK candidates, capsule measures) | `data/exp2/exp2_cases.json` |
| 2 | `$ISAAC_SIM/python.sh experiments/exp2/exp23_geometry_checks.py` | Isaac Sim (USD, PhysX queries; no rendering) | `results/exp23_geom_checks.json` (pose reached, collisions, target overlap, oriented target corners of all 980 candidates) | `data/exp2/exp23_geom_checks.json` |
| 3 | Experiment 3 steps 1–5 | | renders of the selected configurations | `data/exp3/exp3_results_c5.json`, `data/exp3/exp3_additional_observations.csv` |
| 4 | `python experiments/exp2/exp23_mesh_selection.py` | CPU (numpy, scipy), ~15 s, UR5 mesh cache (or `--no-recompute`) | `results/exp23_mesh_candidates.csv` (O of every candidate), `exp23_selections.csv`, `exp23_observations.csv` (V, D of the 2,952 placement–light–rule observations), `exp23_mesh_selection.json` (Tables A5, A6, App. A.5) | `results/exp2/` |

Notes

* **UR5 asset.** Step 2 needs Isaac Sim and the UR5 robot layer `configs/scene/ur5_base.usd`, and step 4
  recomputes O with the mesh cache derived from it. Neither is included in this repository; see the main [README](../../README.md#ur5-robot-asset-not-included).
  Without the cache, run step 4 with `--no-recompute`.
* Step 4 recomputes O from the stored joint vectors and the cached link meshes (`--no-recompute` reuses the
  archived `exp23_mesh_candidates.csv`; `--selection-only` stops after the selections).
* Of the 1,698 distinct placement–light–configuration combinations selected by the four rules, 1,650 are in the
  original Experiment 3 rendering and 48 were rendered separately with the same engine and settings
  (`data/exp3/exp3_additional_observations.csv`; code in
  `supplementary/additional_renders/exp3_selected_configurations/`). A configuration selected by more than one
  rule is evaluated once per light.
* Results: visibility success Pose 86 (69.9 %), Collision 120, Occ 123, Occ+Collision 123; on the 120 hard
  placements 83 / 117 / 120 / 120, and Occ+Collision − Pose = 30.8 percentage points. The bootstrap interval
  (5,000 placement resamples, seed 0) is 22.5–39.2; the manuscript prints 23.3–39.2. Both lower ends lie on the
  1/120 grid of the statistic, and the difference comes from the resampling stream.
* Step 2 uses the paper's scene (`configs/scene/0521_1.usda`) and the Experiment 2 placements. It was first run
  in an ablation stage of Experiment 4, hence the original name `exp4_geom_recheck.py` in its header.
