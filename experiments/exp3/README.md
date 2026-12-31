# Experiment 3: robot-induced darkening under six lighting conditions

The 123 placements of Experiment 2 are rendered under six lighting conditions (Table A3). **G1**: fixed distant
light. **G2**: random distant direction. **G3**: sampled sphere light. **G4**: G1 plus two sphere lights. **S1**:
random distant light near G1. **S2**: per-placement directional hot spot chosen with a geometric obstruction proxy.
The configurations chosen by the four selection rules of Experiment 2 are evaluated by the darkened fraction D and
compared with Pose by a paired analysis (bootstrap interval of ΔD, exact McNemar tests with Holm correction).

Paper: **Fig. 4(b,c)** and **Table A6**, Sec. 4.2, **Fig. A2** (light directions), Appendices A.3 and A.5.
Selection and analysis: `experiments/exp2/exp23_mesh_selection.py` (see [../exp2/README.md](../exp2/README.md)).

## Steps

| # | Command | Needs | Output (`outputs/exp3/…`) | Archived copy |
|---|---|---|---|---|
| 1 | `$ISAAC_SIM/python.sh experiments/exp3/exp3_measure_target.py` | Isaac Sim | `results/exp3_target_bbox.json` (target half extents) | `data/exp3/exp3_target_bbox.json` |
| 2 | `$ISAAC_SIM/python.sh experiments/exp3/exp3_fk_readout.py` | Isaac Sim | `results/exp3_fk.json` (link poses, target corners) | `data/exp3/exp3_fk.json` |
| 3 | `python experiments/exp3/exp3_generate.py` | CPU | `results/exp3_cases.json` (G1–G4, S1) | – |
| 4 | `python experiments/exp3/exp3_hotspot.py` | CPU | `results/exp3_cases.json` with S2 filled | `data/exp3/exp3_cases.json` |
| 5 | `$ISAAC_SIM/python.sh experiments/exp3/c5_exp3_run.py G1,G2,G3,G4,S1,S2 0 123 c5` | Isaac Sim + GPU | `results/exp3_results_c5.json` | `data/exp3/exp3_results_c5.json` |
| 5b | `supplementary/additional_renders/exp3_selected_configurations/code/` | Isaac Sim + GPU | the 48 selected combinations missing from step 5 | `data/exp3/exp3_additional_observations.csv` |
| 6 | `$ISAAC_SIM/python.sh experiments/exp3/c5_exp3_remeasure.py <conds> <start> <end> remeasure_c5` | Isaac Sim + GPU | three-repeat re-measurement of selected records | `data/exp3/exp3_remeasure_c5.json` |
| 7 | `python experiments/exp2/exp23_mesh_selection.py` | CPU | Tables A5, A6 and App. A.5 | `results/exp2/` |

Notes

* **UR5 asset.** Steps 1, 2, 5, 5b and 6 (Isaac Sim) need the UR5 robot layer `configs/scene/ur5_base.usd`,
  which is not included in this repository; see the main [README](../../README.md#ur5-robot-asset-not-included). Steps 3 and 4 run without it, and so does
  step 7 with `--no-recompute`.
* `exp3_proxy.py` is the capsule/box-corner obstruction proxy used by step 4 to choose the S2 directions.
  It is not used for selection or evaluation.
* Step 5 renders the target with the paper's painted-steel material, which it applies at run time, with 2 repeats
  of 256 subframes per state. It renders the configurations listed in `exp3_cases.json` (the capsule-measure
  selections of the original study and their pose-only counterparts). A full run (123 placements × 6 lights)
  takes several hours. Step 5b rendered, with the same engine, scene and settings, the combinations that the final
  selection rules choose and that step 5 does not contain (14 in two sessions of 2026-12-06/07, 34 on 2026-12-12).
* The repeat-noise flag η > 0.02 applies to seven selected combinations; step 6 re-rendered them with three repeats
  and all kept their D ≤ 0.05 classification (App. A.5).
* Results (step 7): 111 paired placements per light; ΔD = D_Pose − D_Occ from 0.028 (G3) to 0.135 (G4), with
  bootstrap intervals that exclude zero except under G3; after Holm correction over 18 binary tests, only the S2
  contrasts are significant (Table A6). The common co-visible region check (τ = 0.05, stored in
  `exp3_results_c5.json` → `common_region`) gives a positive mean reduction under all six lights for 99 pairs per light.
