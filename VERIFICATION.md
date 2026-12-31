# Verification of the reproduction package

Dates: 2026-12-30 (all steps, with the archived mesh cache) and 2026-12-31 (this repository without the UR5 asset,
and after preparing the asset from Isaac Sim). Machine: the workstation that ran all four experiments.
Isaac Sim 6.0.1-rc.7, Python 3.12, numpy 2.3.1, scipy 1.17.0. NVIDIA driver 595.112.07; the archived renders were
made with 595.99.02.
Reference manuscript: the submitted version (December 2026). Every numbered result of Experiments 1–4 was compared
with it; the values that could not be reproduced from this archive are listed under
[Known discrepancies and limitations](#known-discrepancies-and-limitations).

## 1. Files of the repository

* `data/`, `results/`, `configs/`: 128 files. 115 are copies of archived research files; 108 of them are
  byte-identical. In the other 7, only workstation paths were changed: provenance strings in six JSON files now
  read `<archive>/…`, and the sublayer of `configs/scene/c5_target_override.usda` is now the relative `./0521_1.usda`. `data/exp3/exp3_additional_observations.csv` joins the 48 rows of three later render sessions that
  the selection rules of Experiments 2 and 3 use (Section 2). The other files were produced by the repository scripts
  (`results/exp1`, `results/exp2`, `results/exp4/exp4_*`) or written as documentation (`configs/experiment_settings.json`).
* Not included: the UR5 robot layer `configs/scene/ur5_base.usd` (NVIDIA Isaac Sim asset) and the link-mesh cache
  `data/geometry/ur5_mesh_cache.npz` derived from it. `experiments/exp4/build_mesh_cache.py --fetch-asset --install`
  prepares both from an Isaac Sim installation (README, "UR5 robot asset").
* `supplementary/*/data/`: 55 files, 50 byte-identical, 5 with paths replaced and host names removed.
* Code: 57 archived scripts. Each has a header that lists its changes: repository paths, an output location under
  `outputs/`, and neutral wording in comments. The comments of `src/ur5_inspection/case1_solver_np.py` were
  translated to English. Scripts written for this repository: `exp1_mesh_measures.py`, `exp1_appendix_checks.py`,
  `exp23_mesh_selection.py`, `exp4_mesh_selection.py`, `exp4_rvis_light_sweep.py`, `build_mesh_cache.py`,
  `cached_geometry.py`, `paths.py`, the `table_*.py` scripts in `supplementary/`, and everything in `scripts/`.
* The research archive itself was only read. It was hashed before the repository was built and checked again after
  the last change (2,964 files, all unchanged).

## 2. Experiments 2 and 3: selection inputs

* Experiments 2 and 3 select over the eligible set E (960 of 980 candidates) with the mesh sight measure O, and
  Experiment 2 takes V from the Experiment 3 renders. `experiments/exp2/exp23_mesh_selection.py` reproduces
  Tables A5 and A6, Sec. 4.2 and the sensitivity checks of App. A.5. Its eligibility input
  (`data/exp2/exp23_geom_checks.json`) and producer (`experiments/exp2/exp23_geometry_checks.py`) come from the
  ablation stage of the study.
* Of the 1,698 selected combinations, 1,650 are in the original rendering of Experiment 3 and 48 come from three
  later sessions with the same engine and settings (`supplementary/additional_renders/exp3_selected_configurations/`).

## 3. Re-run of every step that needs no rendering

`python scripts/verify_reproduction.py` re-runs each step into a fresh folder and compares the result with the
archived file value by value. It was run in three settings:

* **A. With the archived mesh cache** (2026-12-30, before the UR5 asset was removed from the distributed files),
  about 75 s.
* **B. Without the UR5 asset** (2026-12-31, this repository as distributed), about 5 s. The selections use the
  archived O and S of each configuration (`--no-recompute`), and the step that consists only of ray tests is skipped.
  The run was repeated with a plain Python (numpy 2.5.4, scipy 1.18.1, matplotlib 3.10.9, Pillow 12.3) instead of
  Isaac Sim's interpreter, with the same results.
* **C. After preparing the asset** (2026-12-31, this repository): `build_mesh_cache.py --fetch-asset --install`
  copied the UR5 layer from the Isaac Sim 6.0 asset library. Its SHA-256 matched, and all 24 arrays of the rebuilt
  cache were bit-identical to the archived cache. Every step then gave the same result as in A.

| Step | Archived reference | A, C: with the mesh cache | B: without the UR5 asset |
|---|---|---|---|
| Exp. 1 V and D on R (`c5_exp1_darkening_fix.py`) | `results/exp1/exp1_darkening_corrected_c5.json` | identical | identical |
| Exp. 1 mesh O and S, Fig. 1(c) attribution (`exp1_mesh_measures.py`) | `results/exp1/exp1_mesh_measures.csv` | identical | skipped (ray tests only); the archived file is checked against the manuscript |
| Exp. 1 checks of Fig. 2, A.1, A.3 (`exp1_appendix_checks.py`) | `results/exp1/exp1_appendix_checks.json` | identical | identical |
| Exp. 2/3 selection and evaluation (`exp23_mesh_selection.py`) | `results/exp2/*` | identical (O recomputed) | identical (archived O) |
| Exp. 4 evaluation bookkeeping (`c5_eval.py`) | `results/exp4/c5_finalval2_eval.json` | identical values¹ | identical values¹ |
| Exp. 4 selection and validation (`exp4_mesh_selection.py`) | `results/exp4/exp4_mesh_*` | identical (O and the S recheck recomputed) | identical (archived O and S recheck) |
| Exp. 4 R_vis summary of the archived sweep (`exp4_rvis_light_sweep.py --no-recompute`) | `results/exp4/exp4_rvis_summary.json` | identical | identical |
| Table 4, 5, 6, A9, A10, A11, A12 rebuild scripts | manuscript tables | match (Section 5) | match |
| `scripts/check_manuscript_values.py` | 188 printed values | 176 match, 12 bootstrap end points approximate, 0 differ | same |

`python scripts/verify_reproduction.py --full` additionally regenerates the IK branches, the placements and IK
candidates of Experiments 2–4 and the S2 light directions, and, with the mesh cache, the 324-direction sweep
(`exp4_rvis_S_sweep.csv`). In A (about 23 min; the sweep took 794 s on 24 cores) and C all were identical to the
archived files. In B (about 8.5 min) the generation steps were identical and the sweep was skipped.

¹ The archived JSON file has descriptive text fields that were added by hand after the run (`scope`, `c5_render`,
`geometry_provenance`). These fields carry no numbers; every numeric field is identical.

"Identical" means every number and every string except stored file locations and timestamps.

## 4. Rendering check

`experiments/exp4/c5_render.py 0 1` rendered placement h000 (8 configurations × G1, S1) from this code, with the
paper's scene, override layer and settings. Its UR5 layer is byte-identical to the file that
`build_mesh_cache.py --fetch-asset` copies from the Isaac Sim asset library. V was identical to the archived values for all 16 observations. D
differed by at most 0.0026 (path-tracing noise; the GPU driver has also changed since the original runs). The
success outcome was the same for all 16. The run took 5.5 min.

## 5. Comparison with the manuscript

| Item | Result |
|---|---|
| Fig. 1(c) | br5: 52 light paths first intercepted by the upper arm, 29 by the forearm ✓ |
| Fig. 2, App. A.1, A.3 | 23,570 / 6,385 / 17,185 / 17,022 px, D 0.9905, original 17,024; camera deviation 0.0273 mm / 0.00325°; C4 23,570 and C8 15,397 px; 4 and 7 darkened px; ≥ 16,327 and ≥ 16,040 px; τ bounds ✓ |
| Table A4 / Fig. 3(d) | all O, S, V, D values and outcomes ✓ |
| Table A5 | 86 / 120 / 123 / 123 and 83 / 117 / 120 / 120 ✓; paired 30.8 pp ✓, interval 22.5–39.2 vs printed 23.3–39.2 (≈) |
| Table A6 | ΔD, intervals, gains/losses and Holm p for all six lights ✓; 2,952 / 2,880 observations; only S2 significant |
| App. A.3, A.5 (Exp. 2/3) | 1,698 combinations = 1,664 + 34; seven η > 0.02 combinations, classes retained, S2 still significant without them; 99 common-region pairs per light, all mean reductions positive; Occ mean D 35.1 / 33.8 / 34.7 % ✓ |
| Sec. 4.3, Fig. 5 | R_vis 0.907–1, mean 0.977; 580 / 8,100 (7.2 %); 94 %; 0.934 / 0.988 / 0.998; 25°–215°; G1/S1 all clear; h004 and h014 examples; 12 and 55 (App. A.5) ✓ |
| Table 4 | A br2 3/4 0/81 0.2072 0.0016; B br0 0/4 44/81 0.9999 0.4574; C br3 0/4 0/81 1.0000 0.0001; selections; 17,738 px, 11.7 % ✓ |
| Table 5 | capsule 89.0 % (FP 16, FN 6), 60.9 %; mesh 100 %, 90.2 %; ρ 0.850 / 0.919 ✓ |
| Table A7, Sec. 4.5 | success and mean D of all rules, random 7.8, Wilson intervals, McNemar gains and Holm p, regret 0.00133, 136/400, ρ(O,S) 0.622, Occ ≠ Shadow 26, Full = Shadow 50, ties 48, joint-distance tie-break 20 / 24 / 24, median D 0.0010 / 0.0006, D ≤ 0.01 23 / 22, h023 0.7423, 0.0046, h020 0.0499 ✓ |
| Table A8 | TP/FP/FN/TN, recall, precision, ROC area, ρ, 23/50, 47/50, τ_b 0.841 / 0.840, regret ✓; percentile intervals ≈ (end points within 0.007, or one 1/50 step for the fixed-order fraction: .30–.60 vs .32–.60) |
| Fig. 4(d), 6(a,b) | 196 eligible, 49 / 12 / 12 / 123 / 4, 13 placements; O counts 132 / 6 / 30 / 27 / 5; 184 / 184 measurable ✓ |
| Fig. 7(b) | h023 capture 0.7486 / 0.7439 ✓; h000 Pose 0.5232 / 0.9843 ✓; h000 Full V 0.9999 ✓, D printed 0.0023 vs archived 0.00236 (≈) |
| Table A9 | all 15 cells ✓; two G1 crossings (h006 br0, h020 br4); 258 / 120 / 120 ✓ |
| Table A10, App. A.6 | 0/4,225 rays; 22.2–75.3 mm; 1.13 mm; h020 br6 5,255 of 5,570 (315 on the sides), none in the predicted shadow; br3 29,766; D 0.274 / 0.180 ✓; h022 counts and IoU 0.99969 ✗ |
| Table 6, A11, A12, App. A.7 | 4.03 / 1.05 / 125.41 / 5.08 / 129.45 s, speed-up 25.5; all stage rows; 7.252 s; mesh load 0.0083 s; 1.050 / 1.037 / 0.124 s ✓ (one total 125.41288 vs 125.41289) |
| App. A.2 | ray-test times at h000 br0 0.20 / 3.97 / 24.4 / 410.9 ms ✓; mesh sight test 68 / 0 / 0 / 132 ✓; 95,694 triangles ✓; S recomputed 398/400 with the mesh cache of this repository vs 394/400 printed (≈); Exp. 1 replay times ✗ |

## Known discrepancies and limitations

1. **Table A10**: the h022 pixel counts (13,079 of 13,122; 10,404 of 10,432) and the projected-mask IoU 0.99969 come
   from a capture that is not in this archive. The h020 capture distributed here registers with IoU 1.0.
2. **App. A.2**: the "separate Experiment 1 replay" times (0.18 / 3.46 / 44.5 / 906.2 ms) and the statement that
   meshes exported at br5 reproduce S for 394 of 400 observations have no data file in this archive. The package
   mesh cache reproduces S for 398 of 400 (the other two differ by one grazing ray; both have no measurable D).
3. **Bootstrap intervals** (Table A8, Exp. 2 interval in App. A.5): the point values are exact; the interval end
   points depend on the resampling stream, which the original computation did not archive.
4. **Fig. 7(b)** prints D = 0.0023 for h000 Full; the archived evaluation gives 0.00236 (0.0024 when rounded).
5. **Camera-ready figure sources** (layouts of Figs. 1–7, A1, A2) are not in this archive. The package provides
   the data of every figure, the capture scripts of the image panels and reference plots of the data panels.
6. **UR5 asset**: the UR5 robot layer and its mesh cache are not redistributed (NVIDIA Isaac Sim asset). Without
   them the ray tests and every step that opens the scene in Isaac Sim cannot be re-run, and the analyses use the
   archived O and S of each configuration (Section 3). Prepared as described in the README, the asset gave a cache
   that is bit-identical to the one used for the paper.
