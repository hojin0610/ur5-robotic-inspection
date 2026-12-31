# Supplementary analyses

Analyses behind Tables 4, 5, 6 and Appendix Tables A9–A12, and the additional renders used by Table 4 and
Experiment 3. Each folder has the archived analysis code (`code/`), the derived data it produced (`data/`), and
a short script that rebuilds the manuscript table from those data with numpy/scipy or the standard library and
compares it with the printed values.

| Folder | Paper | Rebuild | Re-run of `code/` needs |
|---|---|---|---|
| `additional_renders/h004_light_direction/` | Table 4; Sec. 4.3 example; App. A.3 (reference mask) | `python supplementary/additional_renders/h004_light_direction/table_4.py` | Isaac Sim + GPU |
| `additional_renders/exp3_selected_configurations/` | Experiments 2/3: renders of 48 selected combinations (App. A.3) | data: `data/exp3/exp3_additional_observations.csv`; used by `experiments/exp2/exp23_mesh_selection.py` | Isaac Sim + GPU |
| `geometry_representation/` | Table 5 (capsule vs mesh, 4 vs 81 rays); App. A.2 | `python supplementary/geometry_representation/table_5.py` | Isaac Sim (USD meshes) |
| `threshold_sensitivity/` | Table A9 (repeat rendering, τ = 0.03 / 0.05, common region C) | `python supplementary/threshold_sensitivity/table_A9.py` | Isaac Sim + GPU (400 repeat renders, ~174 MB pixel arrays) |
| `photometric_discrepancy/` | Table A10, App. A.6 (65 × 65 light grids, clearance, pixel attribution) | `python supplementary/photometric_discrepancy/table_A10.py` | Isaac Sim (USD meshes, path-traced renders) |
| `computational_cost/` | Table 6, Table A11 (stage times), Table A12 (continuous run), App. A.7 | `python supplementary/computational_cost/table_6_A11_A12.py` | Isaac Sim + GPU, single-thread CPU timing |

The scripts in `code/` are the archived versions. They read the complete research archive (raw renders and pixel
arrays), which is not part of this repository because of its size. Workstation paths were replaced by the
environment variables `UR5I_ARCHIVE` (root of that archive) and `ISAAC_PATH`. Some scripts import helpers from the
same folder (`c5common.py`, `isaac_c5_session.py`). Host names were removed from the stored JSON files. Every
re-run with Isaac Sim also needs the UR5 robot asset, which is not included (main
[README](../README.md#ur5-robot-asset-not-included)). The rebuild scripts need neither Isaac Sim nor the asset.

## Notes per folder

* **additional_renders/h004_light_direction**: placement h004 of Experiment 4 under a distant light with azimuth
  label 325° and elevation 5°, one of the 324 directions of Sec. 4.3. `code/geometry_h004.py` evaluates O and S
  of the eight configurations (`data/h004_geometry.*`); `code/c5_render_h004.py` renders configurations A (br2),
  B (br0) and C (br3) with the Experiment 4 engine and settings (`data/h004_rendered_ABC.csv`, wrist images in
  `data/images/`). `table_4.py` rebuilds Table 4 and checks the selections (Pose = Shadow = A, Occ = B,
  Full = C), the four configurations with S = 0 (two obstructed), and the reference mask (17,738 px, 11.7 %
  at or below τ).
* **additional_renders/exp3_selected_configurations**: the final selection rules of Experiments 2 and 3 choose
  1,698 distinct placement–light–configuration combinations; 1,650 are in the original rendering
  (`data/exp3/exp3_results_c5.json`). The other 48 were rendered with the Experiment 3 engine
  (`experiments/exp3/c5_exp3_run.py`, same scene, target material and settings) by the session drivers in
  `code/`: session A (2026-12-06, G1/S1, 6 used combinations), session B (2026-12-07, G2/S2, 8) and session C
  (2026-12-12, 34; `make_keys_session_C.py` holds that fixed list of 34 keys and the stored lights). Only the
  rows used by the selections are distributed (`data/exp3/exp3_additional_observations.csv`, with the session
  of each row); sessions A and B also measured keys for analyses that are not part of the manuscript.
* **geometry_representation**: `t4_geometry_validation.py` evaluates the capsule and mesh models with 4 and
  81 rays for the 200 Experiment 4 postures → `t4_scores.json`. `t4_analyze.py` → `t4_confusion.csv`.
  `t4_control.py` → `t4_control_v2.json`, which holds the same-link attribution of the capsule false
  positives and negatives and the single-pose ray-test times of App. A.2 (0.20 / 3.97 / 24.4 / 410.9 ms).
  `table_5.py` scores sight obstruction against V < 0.99 over all 200 postures and darkening against D > 0.05
  over the 368 measurable observations. It reproduces Table 5 exactly.
* **threshold_sensitivity**: one repeat rendering of all 400 Experiment 4 observations (`t9_render_exp4_pixels.py`),
  re-scored with adaptive τ, τ = 0.03, τ = 0.05 on R and with adaptive τ on the common region C
  (`t9_covis_corrected.py`). `t9_observations.csv` holds the per-observation D values. `table_A9.py` applies the
  mesh-based selections of `results/exp4/` (Occ uses the mesh sight measure, as the caption states) and reproduces
  all 15 cells of Table A9, the two G1 configurations that cross D = 0.05 between renders (h006 br0, h020 br4) and
  the 258 / 120 / 120 common-region counts. The archived scripts in `code/` scored the picks of the original
  capsule-based evaluation; the per-observation values they produced cover every configuration.
* **photometric_discrepancy**: `t15g_dense_grids.py` re-tests the three configurations with V ≥ 0.99, S = 0 and
  D > 0.05 with 9 × 9 … 65 × 65 light-ray grids and the segment–mesh clearance (`points_*.csv`).
  `t15p_analyze.py` attributes the darkened pixels of h020 G1 br6 to the top face and side and to the predicted
  shadow region, with br3 as a positive control (`pilot_rerun_h020_G1/`). The h022 pixel counts and the
  projected-mask IoU (0.99969) of Table A10 come from a capture that is not in this archive; the h020 capture
  distributed here registers with IoU 1.0.
* **computational_cost**: stage means on the i9-14900KF / RTX 4070 Ti workstation (`stage_timing/`), the
  cached-mesh evaluation of this repository (`cached_mesh_i9/`, 150 timed runs) and the continuous geometric
  selection under G1 and S1 (`cached_mesh_i9_end_to_end/`, 75 placements). `table_6_A11_A12.py` rebuilds
  Table A11, Table 6 (IK and collision queries 4.03 s in both columns; optical evaluation 1.05 s vs 125.41 s; totals 5.08 s vs 129.45 s; speed-up 25.5) and Table A12 (7.252 s per placement).
  The renders were made with NVIDIA driver 595.99.02, the geometry timings with 595.112.07.
