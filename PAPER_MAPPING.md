# Manuscript tables and figures → code and data

Numbering follows the submitted version of the manuscript (December 2026). **Check** gives the result of re-running the
package and comparing it with the printed values (see [VERIFICATION.md](VERIFICATION.md);
`scripts/check_manuscript_values.py` and the `table_*.py` scripts print every comparison):

* ✓ reproduced exactly (at the precision printed in the manuscript)
* ≈ reproduced up to the resampling stream of a bootstrap interval or a last-digit rounding
* ○ data included but not recomputed by a script (settings, illustrations, image captures)
* ✗ source not contained in this archive

¹ Not included in this repository: the mesh cache is prepared from the NVIDIA Isaac Sim UR5 asset ([README](README.md#ur5-robot-asset-not-included)).
Without it, the ray tests (`exp1_mesh_measures.py`; the recomputation of O and S in `exp23_mesh_selection.py`,
`exp4_mesh_selection.py` and `exp4_rvis_light_sweep.py`) cannot run, and the check uses their archived outputs in `results/`.

## Tables

| Item | Content | Produced by | Data / result files | Check |
|---|---|---|---|---|
| Table 1 | Parameters of the inspection environment | (settings) | `configs/experiment_settings.json`, `configs/scene/`, `configs/c5_target_spec.json` | ○ |
| Table 2 | Overview of the experiments and lights | (settings) | `configs/experiment_settings.json`, `data/exp3/exp3_cases.json`, `data/exp4/finalval2_cases.json` | ○ |
| Table 3 | Selection strategies | `experiments/exp2/exp23_mesh_selection.py` (Pose, Collision, Occ, Occ+Collision), `experiments/exp4/exp4_mesh_selection.py` (Pose, Occ, Shadow, Full, Oracle) | – | ○ |
| Table 4 | h004, light 325°/5°: configurations A, B, C | `supplementary/additional_renders/h004_light_direction/table_4.py` (O, S also from `experiments/exp4/exp4_rvis_light_sweep.py`) | `supplementary/additional_renders/h004_light_direction/data/` | ✓ |
| Table 5 | Capsule vs mesh, 4 vs 81 rays | `supplementary/geometry_representation/table_5.py` | `supplementary/geometry_representation/data/t4_scores.json`, `data/exp4/c5_finalval2_render.json` | ✓ |
| Table 6 | Cost per placement and light | `supplementary/computational_cost/table_6_A11_A12.py` | `supplementary/computational_cost/data/` | ✓ |
| Table A1 | Capsule parameters | `src/ur5_inspection/case1_solver_np.py` (`world_capsules`) | – | ○ |
| Table A2 | Sampling ranges | `experiments/exp2/generate_exp2_cases.py`, `experiments/exp4/gen_finalval2.py` | `data/exp2/exp2_cases.json`, `data/exp4/finalval2_cases.json` | ✓ (generation reproduced) |
| Table A3 | Directional lights | `experiments/exp3/exp3_generate.py`, `exp3_hotspot.py`, `experiments/exp4/gen_finalval2.py` | `data/exp3/exp3_cases.json`, `data/exp4/finalval2_cases.json` | ✓ (generation reproduced) |
| Table A4 | Exp. 1: O, S, V, D, feasibility per branch (values of Fig. 3(d)) | `experiments/exp1/c5_exp1_darkening_fix.py`, `experiments/exp1/exp1_mesh_measures.py` | `data/exp1/runs/…/result.json` → `results/exp1/exp1_darkening_corrected_c5.json`, `results/exp1/exp1_mesh_measures.csv` | ✓ |
| Table A5 | Exp. 2 visibility success, all / hard | `experiments/exp2/exp23_mesh_selection.py` | `results/exp2/exp23_mesh_selection.json` (`table_A5`) | ✓ |
| Table A6 | Exp. 3 paired ΔD, gains/losses, Holm p | `experiments/exp2/exp23_mesh_selection.py` | `results/exp2/exp23_mesh_selection.json` (`table_A6`) | ✓ |
| Table A7 | Exp. 4 success and mean D per rule | `experiments/exp4/exp4_mesh_selection.py` | `results/exp4/exp4_mesh_selection.json` (`per_light`) | ✓ |
| Table A8 | S as predictor of D > 0.05, ranking, regret | `experiments/exp4/exp4_mesh_selection.py` | `results/exp4/exp4_mesh_selection.json` (`prediction_*`, `ranking`) | point values ✓; bootstrap intervals ≈ |
| Table A9 | Sensitivity to rendering, threshold, region | `supplementary/threshold_sensitivity/table_A9.py` | `supplementary/threshold_sensitivity/data/`, `results/exp4/exp4_mesh_*.csv` | ✓ (15/15 cells) |
| Table A10 | Checks of V ≥ 0.99, S = 0, D > 0.05 cases | `supplementary/photometric_discrepancy/table_A10.py` | `supplementary/photometric_discrepancy/data/` | grids, clearances, h020 pixels, br3 control, τ dependence ✓; h022 pixel counts and IoU 0.99969 ✗ |
| Table A11 | Stage times per placement and light | `supplementary/computational_cost/table_6_A11_A12.py` | `supplementary/computational_cost/data/stage_timing/`, `cached_mesh_i9/` | ✓ (one total 125.41288 vs 125.41289, rounding) |
| Table A12 | Continuous geometric selection under G1 and S1 | `supplementary/computational_cost/table_6_A11_A12.py` | `supplementary/computational_cost/data/cached_mesh_i9_end_to_end/` | ✓ |

## Numbers in the text

| Location | Numbers | Result file | Check |
|---|---|---|---|
| Sec. 4.1, Fig. 2, App. A.1, A.3 | camera deviation 0.0273 mm / 0.00325°; 23,570 / 6,385 / 17,185 / 17,022 px, D 0.9905 (original 17,024 px, 0.9906); C4 23,570 and C8 15,397 px; 4 and 7 darkened px (br0, br3); ≥ 16,327 and ≥ 16,040 px (br2, br4); τ bounds | `results/exp1/exp1_appendix_checks.json` | ✓ |
| Fig. 1(c) | br5: 52 light paths first intercepted by the upper arm, 29 by the forearm (traced from the target) | `results/exp1/exp1_mesh_measures.csv` (`S_first_hit_from_target`) | ✓ |
| Sec. 4.2, App. A.3, A.5 | 980 candidates, 960 eligible; 30.8 pp (interval 23.3–39.2); 2,952 / 2,880 observations; 1,698 combinations, 1,664 + 34 rendered; Occ mean D 35.1 / 33.8 / 34.7 %; only S2 significant; seven η > 0.02 combinations; 99 common-region pairs per light | `results/exp2/exp23_mesh_selection.json` | ✓ (bootstrap interval ≈: 22.5–39.2) |
| Sec. 4.3, App. A.4, A.5 | R_vis 0.907–1, mean 0.977; 580 / 8,100 (7.2 %); four placements 94 %; 0.934 / 0.988 / 0.998 at 5° / 30° / 40°; az labels 25–215 at 20–30°; h004 four S = 0, two obstructed; h014 12/21/21 vs 17/34/38; Shadow ≠ Full 12; joint-distance tie-break obstructed 55 | `results/exp4/exp4_rvis_summary.json`, `exp4_rvis_S_sweep.csv` | ✓ |
| Sec. 4.4, 4.5, App. A.2, A.5, Abstract | Full vs Pose +16 / +15, vs Occ +10 / +12, Holm p 0.000183 / 0.000305 / 0.003906 / 0.001953; Wilson intervals; regret 0.00133; Full = Shadow 50/50; ties 48/50; joint-distance tie-break 20 changed, 24/24; Occ ≠ Shadow 26/50; ρ(O,S) 0.622; 136/400 sight-obstructed; O > 0 ⇔ V < 0.99 for 400/400; mesh sight test 68/0/0/132; median D 0.0010 / 0.0006; D ≤ 0.01 23 / 22; h023 0.7423, S1 mean without h023 0.0046; h020 0.0499; feasibility 196 / 49 / 12 / 12 / 123, 13 placements, median 0.25 | `results/exp4/exp4_mesh_selection.json`, `exp4_mesh_candidates.csv`, `exp4_mesh_placement_light.csv` | ✓ |
| App. A.2 | S of the 400 Exp. 4 observations recomputed: 394/400 in the manuscript (meshes exported at Exp. 1 br5); 398/400 with the mesh cache of this repository, the other two differ by one grazing ray. Selections use the archived S in both cases | `results/exp4/exp4_mesh_selection.json` (`S_recomputed_equal_archived`) | ≈ (the br5-exported meshes are not archived) |
| App. A.2 | sight-ray timings at h000 br0: 0.20 / 3.97 ms (capsule), 24.4 / 410.9 ms (mesh) | `supplementary/geometry_representation/data/t4_control_v2.json` | ✓ |
| App. A.2 | Exp. 1 replay timings 0.18 / 3.46 / 44.5 / 906.2 ms | – | ✗ (measured in a separate replay whose files are not in this archive) |
| App. A.7 | mesh load 0.0083 s; 150 runs mean 1.050 s, median 1.037 s, sd 0.124 s; 398/400 S, 200/200 O | `supplementary/computational_cost/data/cached_mesh_i9/` | ✓ |
| Sec. 3.1 | 95,694 triangles in the seven link meshes | `data/geometry/ur5_mesh_cache.npz` ¹ | ✓ |

## Figures

| Item | Content | Produced by | Data | Check |
|---|---|---|---|---|
| Fig. 1(a,d) | br0 / br2 renders, inspection cell | `experiments/exp1/c5_run_exp1.py` | `data/exp1/runs/…/images/` | data ○, drawing ✗ |
| Fig. 1(b,c) | br5 sight and light paths | `experiments/exp1/exp1_mesh_measures.py`, `src/ur5_inspection/cached_geometry.py` | `results/exp1/exp1_mesh_measures.csv`, `data/geometry/ur5_mesh_cache.npz`¹ | counts ✓, drawing ✗ |
| Fig. 1(e) | target positions and yaw of the placements | `experiments/exp2/generate_exp2_cases.py`, `experiments/exp4/gen_finalval2.py` | `data/exp2/exp2_cases.json`, `data/exp4/finalval2_cases.json` | data ○ |
| Fig. 2 | Paired images of Exp. 1 br5 | `experiments/exp1/fig2_capture_br5.py`; numbers `experiments/exp1/exp1_appendix_checks.py` | `data/exp1/fig2_br5_capture/` | numbers ✓, images ○ |
| Fig. 3(a–c) | Exp. 1 br0 / br2 / br5 | `experiments/exp1/c5_run_exp1.py`, `exp1_mesh_measures.py` | `data/exp1/runs/…/images/`, `results/exp1/exp1_mesh_measures.csv` | ○ |
| Fig. 3(d) | O, S, 1 − V, D of the eight branches | see Table A4 | `results/exp1/` | ✓ |
| Fig. 4(a–c) | Exp. 2/3: visibility success, paired ΔD, D ≤ d curves | `scripts/make_figures.py` | `results/exp2/exp23_mesh_selection.json`, `exp23_observations.csv` | ✓ |
| Fig. 4(d) | Exp. 4 illumination-dependent feasibility | `scripts/make_figures.py` | `results/exp4/exp4_mesh_candidates.csv` | ✓ (49 / 12 / 12 / 123 / 4; 13 placements) |
| Fig. 5 | R_vis over 324 light directions | `experiments/exp4/exp4_rvis_light_sweep.py`, `scripts/make_figures.py` | `results/exp4/exp4_rvis_S_sweep.csv` | ✓ |
| Fig. 6(a,b) | 1 − V by O; D by blocked light rays | `scripts/make_figures.py` | `results/exp4/exp4_mesh_candidates.csv` | ✓ (132 / 6 / 30 / 27 / 5; 184 / 184) |
| Fig. 6(c,d) | success with Wilson intervals; mean D per rule | `scripts/make_figures.py` | `results/exp4/exp4_mesh_selection.json` | ✓ |
| Fig. 7(a) | ordered D per rule | `scripts/make_figures.py` | `results/exp4/exp4_mesh_placement_light.csv`, `exp4_mesh_candidates.csv` | ✓ |
| Fig. 7(b) | wrist images h000 G1 (Pose, Full), h023 S1 (Full, Oracle) | `experiments/exp4/c5_images.py` (h000), `experiments/exp4/fig7_capture_h023_s1.py` (h023) | `data/exp4/c5_images/`, `data/exp4/fig7_h023_s1_capture/` | h023 labels ✓ (0.7486 / 0.7439); h000 Pose ✓; h000 Full D printed 0.0023, the archived evaluation gives 0.00236 (≈) |
| Fig. A1 | joint frames of br5 | `src/ur5_inspection/cached_geometry.py` | `data/exp1/offline_branches.json` | drawing ✗ |
| Fig. A2 | light directions of Exp. 3 | – | `data/exp3/exp3_cases.json` (`conditions`) | data ○ |

`scripts/make_figures.py` draws the plotted quantities as reference plots. The camera-ready layout is produced
with the manuscript sources, which are not part of this repository.
