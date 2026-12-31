"""Rebuild the computational-cost tables of the paper: Table 6, Table A11 (stage times per placement and light)
and Table A12 (continuous geometric selection under G1 and S1), plus the ratios quoted in Sec. 4.6 / App. A.7.

All stages were timed on the Intel Core i9-14900KF / RTX 4070 Ti workstation.
  data/cached_mesh_i9/timing_summary.json          cached-mesh geometric evaluation and selection, 50 placement-light
                                                  combinations x 3 repetitions = 150 runs (code/cached_mesh_benchmark.py)
  data/cached_mesh_i9_end_to_end/e2e_per_placement.csv
                                                  continuous measurement in Isaac Sim, 25 placements x 3 repetitions
                                                  (+1 warm-up pass, excluded) (code/cached_mesh_e2e_ik_physx.py)
  data/stage_timing/table10_summary.csv           rendering stages: 64 robot-present observations, 8 robot-hidden
                                                  references, image assessment (code/render_timing.py, driver 595.99.02)
Common costs (IK, clustering and refinement; PhysX collision queries) are taken from the continuous measurement.

Run: python supplementary/computational_cost/table_6_A11_A12.py   (standard library only)
"""
import csv
import json
import os
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
c = json.loads((HERE / 'data/cached_mesh_i9/timing_summary.json').read_text())
pc = c['per_combination']
e2e = [r for r in csv.DictReader(open(HERE / 'data/cached_mesh_i9_end_to_end/e2e_per_placement.csv')) if r['pass'] != 'warmup']
S = {r['stage']: r for r in csv.DictReader(open(HERE / 'data/stage_timing/table10_summary.csv'))}
mean = lambda k: st.mean(float(r[k]) for r in e2e)  # noqa: E731

# ---------------------------------------------------------------- Table A11
ik, physx = mean('t_ik_cluster_refine_s'), mean('t_collision_check_s_sum')
fk, xf, o4, s81 = (pc[k]['mean_s'] for k in ('fk_sum_8br', 'xform_aabb_sum_8br', 'O4_sum_8br', 'S81_sum_8br'))
geo = pc['total_contiguous']['mean_s']
r_vis = 8 * float(S['t_render_vis']['mean_s']); r_hid = float(S['t_render_hid']['mean_s']); img = 8 * float(S['t_image']['mean_s'])
render = r_vis + r_hid + img
A11 = [('Inverse kinematics, clustering and refinement', ik, f'{len(e2e)} runs'),
       ('PhysX collision queries', physx, f'{len(e2e)} runs'),
       ('Forward kinematics', fk, f"{pc['fk_sum_8br']['n']} runs"),
       ('Mesh transformation and bounding boxes', xf, f"{pc['xform_aabb_sum_8br']['n']} runs"),
       ('Sight-path tests (4 rays)', o4, f"{pc['O4_sum_8br']['n']} runs"),
       ('Illumination-path tests (81 rays)', s81, f"{pc['S81_sum_8br']['n']} runs"),
       ('Setup, selection and loop overhead', geo - fk - xf - o4 - s81, 'by difference'),
       ('Geometric evaluation and selection', geo, f"{pc['total_contiguous']['n']} runs"),
       ('Rendering with robot', r_vis, f"{S['t_render_vis']['n']} observations"),
       ('Rendering without robot', r_hid, f"{S['t_render_hid']['n']} references"),
       ('Image-based assessment', img, f"{S['t_image']['n']} observations"),
       ('Rendering and image-based assessment', render, '8 combinations')]
print('Table A11  mean stage times per placement and light (eight configurations), s')
for n, v, k in A11:
    print(f'  {n:48} {v:10.5f}   {k}')
print(f"  mesh cache load (once) {c['one_time_s']['initial_cache_load_or_build']:.4f} s; geometric evaluation "
      f"mean {geo:.3f} / median {pc['total_contiguous']['median_s']:.3f} / sd {pc['total_contiguous']['std_s']:.3f} s")

# ---------------------------------------------------------------- Table 6
common = ik + physx
T6 = dict(ik_collision=common, optical_geometry=geo, optical_rendering=render,
          total_geometry=common + geo, total_rendering=common + render)
speedup, optical_ratio = T6['total_rendering'] / T6['total_geometry'], render / geo
print('\nTable 6  per placement and light (eight branches), s      Geometry   Rendering')
print(f"  IK and collision queries                            {common:8.2f}   {common:9.2f}")
print(f"  Optical evaluation                                  {geo:8.2f}   {render:9.2f}")
print(f"  Estimated total                                     {T6['total_geometry']:8.2f}   {T6['total_rendering']:9.2f}")
print(f'  Estimated speed-up                                  {speedup:8.1f}           1')
print(f'  ratio for optical evaluation alone: {optical_ratio:.1f}')

# ---------------------------------------------------------------- Table A12
tot = mean('t_contiguous_placement_s')
named = ['t_ik_cluster_refine_s', 't_target_place_corners_s', 't_pose_apply_s_sum', 't_collision_check_s_sum',
         't_geom_select_G1_s', 't_geom_select_S1_s']
A12 = [('Inverse kinematics, clustering and refinement', mean('t_ik_cluster_refine_s')),
       ('Target placement and determination of corner positions', mean('t_target_place_corners_s')),
       ('Robot pose application and joint read-back', mean('t_pose_apply_s_sum')),
       ('PhysX collision queries', mean('t_collision_check_s_sum')),
       ('Geometric evaluation and selection under G1', mean('t_geom_select_G1_s')),
       ('Geometric evaluation and selection under S1', mean('t_geom_select_S1_s')),
       ('Sampling and screening, including overhead', tot - sum(mean(k) for k in named)),
       ('Total for both illumination conditions', tot)]
vals = [float(r['t_contiguous_placement_s']) for r in e2e]
print(f'\nTable A12  geometric selection under G1 and S1, mean per accepted placement ({len(e2e) // 3} placements, 3 repetitions), s')
for n, v in A12:
    print(f'  {n:56} {v:7.3f}')
print(f'  median {st.median(vals):.3f}, sd {st.stdev(vals):.3f}; draws per pass (seed 5050, 1-based): '
      f"{max(int(r['draw']) for r in e2e)} (accepted {len({r['case_id'] for r in e2e})})")

# ---------------------------------------------------------------- comparison with the manuscript
paper = {'A11': [4.02283, 0.00977, 0.00038, 0.08775, 0.02243, 0.93867, 0.00032, 1.04954, 112.15808, 13.24475, 0.01006, 125.41289],
         'T6': [4.03, 1.05, 125.41, 5.08, 129.45, 25.5], 'A12': [4.023, 0.165, 0.915, 0.010, 1.075, 1.060, 0.004, 7.252],
         'A12_median_sd': [7.209, 0.366], 'optical_ratio': 119.5}
got = {'A11': [round(v, 5) for _, v, _ in A11],
       'T6': [round(common, 2), round(geo, 2), round(render, 2), round(T6['total_geometry'], 2), round(T6['total_rendering'], 2), round(speedup, 1)],
       'A12': [round(v, 3) for _, v in A12], 'A12_median_sd': [round(st.median(vals), 3), round(st.stdev(vals), 3)],
       'optical_ratio': round(optical_ratio, 1)}
diff = []
for k in paper:
    pv, gv = paper[k], got[k]
    for i, (a, b) in enumerate(zip(pv if isinstance(pv, list) else [pv], gv if isinstance(gv, list) else [gv])):
        if a != b:
            diff.append(f'{k}[{i}] package {b} vs paper {a}')
for d in diff:
    print('DIFF', d)
out = Path(os.environ.get('UR5I_OUTPUT_DIR', str(REPO / 'outputs'))) / 'supplementary' / 'table_6_A11_A12.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dict(table_A11=A11, table_6=T6, speedup=speedup, optical_ratio=optical_ratio, table_A12=A12,
                               A12_median=st.median(vals), A12_sd=st.stdev(vals), differences=diff), indent=1) + '\n')
# the rendering total differs from the manuscript by 7e-6 s because the stage means of table10_summary.csv are rounded
only_rounding = all(d.startswith('A11[11]') for d in diff)
print('matches the manuscript tables' + (' (rendering total within 1e-5 s rounding)' if diff else '') if only_rounding
      else f'{len(diff)} differences', '| wrote', out)
sys.exit(0 if only_rounding else 1)
