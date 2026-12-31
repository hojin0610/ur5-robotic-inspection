"""Re-run every step of the package that needs no GPU rendering and compare it with the archived results.

All steps write into a fresh output folder (default outputs/verify/, via UR5I_OUTPUT_DIR), so the
archived files in data/ and results/ are only read. JSON files are compared value by value
(scripts/compare_json.py; file locations and timestamps are reported as metadata), CSV files cell by cell.

  python scripts/verify_reproduction.py            # analysis + geometry steps (~75 s; ~5 s without the mesh cache)
  python scripts/verify_reproduction.py --full     # + IK enumeration, placement generation and the 324-direction
                                                   #   light sweep (~21 min more on 24 CPU cores)

Run it with the Isaac Sim interpreter ($ISAAC_SIM/python.sh) or any Python with numpy, scipy, matplotlib, Pillow.
Rendering steps (Isaac Sim + RTX GPU) are listed in README.md and are not part of this check.

The ray tests of the geometric evaluation need the UR5 link-mesh cache data/geometry/ur5_mesh_cache.npz, which is
derived from an NVIDIA Isaac Sim asset and is not redistributed (README.md, "UR5 robot asset"). Without it the
check runs the analyses on the archived per-configuration O and S values (--no-recompute) and skips the two steps
that consist of ray tests only (Exp. 1 mesh measures, 324-direction sweep). --without-asset forces this mode.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True  # keep the repository free of __pycache__
sys.path.insert(0, str(REPO / 'scripts'))
from compare_json import compare  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--full', action='store_true', help='also regenerate IK branches, placements and the light sweep (CPU)')
ap.add_argument('--out', default=str(REPO / 'outputs' / 'verify'))
ap.add_argument('--without-asset', action='store_true',
                help='run as if the UR5 mesh cache were absent (archived O and S values, no ray tests)')
args = ap.parse_args()
OUT = Path(args.out).resolve()
MESH_CACHE = REPO / 'data' / 'geometry' / 'ur5_mesh_cache.npz'
HAVE_CACHE = MESH_CACHE.exists() and not args.without_asset
SKIP = None  # 4th tuple element: command to run instead when the mesh cache is absent; SKIP = no alternative
ENV = dict(os.environ, UR5I_OUTPUT_DIR=str(OUT), PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')

# Descriptive text fields that were added to the two archived Exp4 JSON files by hand after the run
# (render bookkeeping and provenance notes); they carry no numbers and are reported as metadata.
ANNOT = {'scope', 'c5_render', 'geometry_provenance', 'c5_render_history', 'reused_geometry_provenance',
         'planned_vs_completed'}

# (label, script, [(regenerated file relative to OUT, archived file relative to REPO[, annotation keys])][, no-cache])
STEPS = []
if args.full:
    STEPS += [
        ('Exp1 IK branches', 'experiments/exp1/enumerate_branches.py',
         [('exp1/results/offline_branches.json', 'data/exp1/offline_branches.json')]),
        ('Exp2/3 placements + IK candidates', 'experiments/exp2/generate_exp2_cases.py',
         [('exp2/results/exp2_cases.json', 'data/exp2/exp2_cases.json')]),
        ('Exp3 light conditions', 'experiments/exp3/exp3_generate.py', []),
        ('Exp3 S2 stress lights', 'experiments/exp3/exp3_hotspot.py',
         [('exp3/results/exp3_cases.json', 'data/exp3/exp3_cases.json')]),
        ('Exp4 held-out placements', 'experiments/exp4/gen_finalval2.py',
         [('exp4/results/finalval2_cases.json', 'data/exp4/finalval2_cases.json')]),
        ('Exp4 R_vis: 324-direction light-path sweep (Fig. 5)', 'experiments/exp4/exp4_rvis_light_sweep.py',
         [('exp4/results/exp4_rvis_S_sweep.csv', 'results/exp4/exp4_rvis_S_sweep.csv'),
          ('exp4/results/exp4_rvis_summary.json', 'results/exp4/exp4_rvis_summary.json')], SKIP),
    ]
STEPS += [
    ('Exp1 V/D on R (Fig. 3, Table A4)', 'experiments/exp1/c5_exp1_darkening_fix.py',
     [('exp1/results/exp1_darkening_corrected_c5.json', 'results/exp1/exp1_darkening_corrected_c5.json')]),
    ('Exp1 mesh O/S, Fig. 1(c) ray attribution', 'experiments/exp1/exp1_mesh_measures.py',
     [('exp1/results/exp1_mesh_measures.csv', 'results/exp1/exp1_mesh_measures.csv')], SKIP),
    ('Exp1 checks (Fig. 2, App. A.1/A.3)', 'experiments/exp1/exp1_appendix_checks.py',
     [('exp1/results/exp1_appendix_checks.json', 'results/exp1/exp1_appendix_checks.json')]),
    ('Exp2/3 selection + evaluation (Tables A5, A6; Fig. 4a-c)', 'experiments/exp2/exp23_mesh_selection.py',
     [('exp2/results/exp23_mesh_candidates.csv', 'results/exp2/exp23_mesh_candidates.csv'),
      ('exp2/results/exp23_selections.csv', 'results/exp2/exp23_selections.csv'),
      ('exp2/results/exp23_observations.csv', 'results/exp2/exp23_observations.csv'),
      ('exp2/results/exp23_mesh_selection.json', 'results/exp2/exp23_mesh_selection.json')],
     'experiments/exp2/exp23_mesh_selection.py --no-recompute'),
    ('Exp4 render bookkeeping of the original evaluation', 'experiments/exp4/c5_eval.py',
     [('exp4/results/c5_finalval2_eval.json', 'results/exp4/c5_finalval2_eval.json', ANNOT)]),
    ('Exp4 selection + validation (Tables A7, A8; Figs. 4d, 6, 7)', 'experiments/exp4/exp4_mesh_selection.py',
     [('exp4/results/exp4_mesh_selection.json', 'results/exp4/exp4_mesh_selection.json'),
      ('exp4/results/exp4_mesh_candidates.csv', 'results/exp4/exp4_mesh_candidates.csv'),
      ('exp4/results/exp4_mesh_placement_light.csv', 'results/exp4/exp4_mesh_placement_light.csv')],
     'experiments/exp4/exp4_mesh_selection.py --no-recompute'),
]
if not args.full or not HAVE_CACHE:
    STEPS += [('Exp4 R_vis summary from the archived sweep (Fig. 5, Sec. 4.3)', 'experiments/exp4/exp4_rvis_light_sweep.py --no-recompute',
               [('exp4/results/exp4_rvis_summary.json', 'results/exp4/exp4_rvis_summary.json')])]
STEPS += [
    ('Table 4 (h004, light 325/5)', 'supplementary/additional_renders/h004_light_direction/table_4.py', []),
    ('Table 5 (capsule vs mesh)', 'supplementary/geometry_representation/table_5.py', []),
    ('Table A9 (sensitivity)', 'supplementary/threshold_sensitivity/table_A9.py', []),
    ('Table A10 (dense grids, App. A.6)', 'supplementary/photometric_discrepancy/table_A10.py', []),
    ('Tables 6 / A11 / A12 (computational cost)', 'supplementary/computational_cost/table_6_A11_A12.py', []),
    ('Manuscript values (all numbered results)', 'scripts/check_manuscript_values.py', []),
    ('Figure data panels', 'scripts/make_figures.py', []),
]


def csv_diff(a, b):
    ra, rb = list(csv.reader(open(a))), list(csv.reader(open(b)))
    if len(ra) != len(rb):
        return [f'rows {len(ra)} vs {len(rb)}']
    out = []
    for i, (x, y) in enumerate(zip(ra, rb)):
        for j, (u, v) in enumerate(zip(x, y)):
            if u != v:
                try:
                    if abs(float(u) - float(v)) <= 1e-12:
                        continue
                except ValueError:
                    pass
                out.append(f'row {i} col {j}: {u} vs {v}')
    return out


print('UR5 mesh cache:', 'found, ray tests are recomputed' if HAVE_CACHE else
      'not used, analyses run on the archived O and S values and the ray-test-only steps are skipped', flush=True)
summary, failed, skipped = [], 0, 0
for label, script, checks, *no_cache in STEPS:
    note = ''
    if no_cache and not HAVE_CACHE:
        if no_cache[0] is SKIP:
            skipped += 1
            summary.append((label, 'SKIPPED: needs the UR5 mesh cache (README, "UR5 robot asset")', 0.0))
            print(f'[   0.0 s] {label}: {summary[-1][1]}', flush=True)
            continue
        script, note = no_cache[0], ' [archived O/S, no ray tests]'
    t0 = time.time()
    cmd = script.split(); p = subprocess.run([sys.executable, str(REPO / cmd[0]), *cmd[1:]], cwd=REPO, env=ENV, capture_output=True, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        failed += 1
        summary.append((label, f'FAILED (exit {p.returncode})', dt))
        print(p.stdout[-1500:], p.stderr[-1500:])
        continue
    status = 'ran'
    if 'matches the manuscript' in p.stdout:
        line = next(x for x in p.stdout.splitlines() if 'matches the manuscript' in x)
        status = line[line.index('matches'):].split(' | ')[0] + (' (see NOTE)' if 'NOTE:' in p.stdout else '')
    for new, old, *annot in checks:
        nf, of = OUT / new, REPO / old
        if not nf.exists():
            status = f'MISSING {new}'; failed += 1; break
        if nf.suffix == '.json':
            d, m = compare(nf, of)
            if annot:
                m += [x for x in d if x[0].count('.') == 1 and x[0][2:] in annot[0]]
                d = [x for x in d if not (x[0].count('.') == 1 and x[0][2:] in annot[0])]
            if d:
                status = f'DIFFERS {new}: {len(d)} values (first: {d[0]})'; failed += 1; break
            status = 'identical' + (f' (+{len(m)} metadata)' if m else '')
        else:
            d = csv_diff(nf, of)
            if d:
                status = f'DIFFERS {new}: {d[:2]}'; failed += 1; break
            status = 'identical'
    status += note
    summary.append((label, status, dt))
    print(f'[{dt:6.1f} s] {label}: {status}', flush=True)

print('\n' + '=' * 100)
for label, status, dt in summary:
    print(f'{label:62} {status}')
print('=' * 100)
if failed:
    print(f'{failed} step(s) failed or differ', f'| outputs in {OUT}')
elif skipped or not HAVE_CACHE:
    print(f'ALL RUNNABLE STEPS REPRODUCE THE ARCHIVED RESULTS | {skipped} step(s) skipped and the ray tests not '
          f'recomputed: they need the UR5 mesh cache (README, "UR5 robot asset") | outputs in {OUT}')
else:
    print('ALL STEPS REPRODUCE THE ARCHIVED RESULTS', f'| outputs in {OUT}')
sys.exit(1 if failed else 0)
