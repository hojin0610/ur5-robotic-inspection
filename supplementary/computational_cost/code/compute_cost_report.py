# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: compute_cost_report.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""Combine geometry timing (all 200 configs) + render timing (pilot h000 repeats=2 + extra
placements) into the matched stage-cost table, A_optical / A_total (3 geometry tiers), with
placement-level bootstrap CIs. Writes COMPUTATIONAL_COST_REPORT.md + table10_summary.csv.
Pure CPU; reads JSON only. Run: python3 compute_cost_report.py  (plain python3 lacks numpy; use isaac python)
"""
import json, statistics, math
from pathlib import Path
HERE = Path(__file__).parent
geom = json.load(open(HERE / 'geom_timing_all.json'))
pilot = json.load(open(HERE / 'pilot_timing_h000.json'))
extra = json.load(open(HERE / 'render_timing_extra.json')) if (HERE / 'render_timing_extra.json').exists() else None

def mean(v): return statistics.mean(v)
def pstd(v): return statistics.pstdev(v) if len(v) > 1 else 0.0
def med(v): return statistics.median(v)
def iqr(v):
    if len(v) < 4: return (min(v), max(v))
    q = statistics.quantiles(v, n=4); return (q[0], q[2])

# ---------- GEOMETRY (per config, 200) ----------
grecs = geom['records']
t_coll = [r['t_elig_collision']['mean'] for r in grecs]
t_S = [r['t_raytest_S']['G1']['mean'] for r in grecs] + [r['t_raytest_S']['S1']['mean'] for r in grecs]
t_capO = geom['t_capsule_O_per_config']
dec = geom['mesh_prep_decomposition_subset']
usd = mean([x['t_usd_read']['mean'] for x in dec]); py = mean([x['t_py_xform']['mean'] for x in dec]); npx = mean([x['t_np_xform']['mean'] for x in dec])
S = mean(t_S)
geo_frozen = t_capO + usd + py + S
geo_opt = t_capO + usd + npx + S
geo_ray = t_capO + S

# ---------- IK / FILTER (per placement; from pilot numpy stages) ----------
t_ik = pilot['timings']['t_ik_multistart']['mean']        # 181 starts, per placement
t_cluster = pilot['timings']['t_cluster_refine']['mean']  # per placement
t_sel = pilot['timings']['t_selection']['mean']           # per placement (4-way argmin)
NB = 8
t_ik_per_branch = (t_ik + t_cluster) / NB
t_filter_per_branch = mean(t_coll)  # eligibility collision, per branch

# ---------- RENDER (per branch; pool pilot h000 + extra placements) ----------
def pilot_render_rows():
    rows = []  # (placement, cond, branch, t_vis, t_hid_shared, t_image)
    for cond in pilot['conds']:
        R = pilot['timings']['render'][cond]
        hid = R['t_render_hid_shared']['mean']
        for bi in range(pilot['n_branches']):
            rows.append(('h000', cond, bi, R['t_render_vis_per_branch'][str(bi)]['mean'], hid, R['t_image_per_branch'][str(bi)]['mean']))
    return rows
def extra_render_rows():
    rows = []
    if not extra: return rows
    for c in extra['results']:
        for cond, cd in c['conds'].items():
            hid = cd['t_render_hid_shared']
            for bi, tv in cd['t_render_vis_per_branch'].items():
                rows.append((c['case'], cond, int(bi), tv, hid, cd['t_image_per_branch'][str(bi)]))
    return rows
rrows = pilot_render_rows() + extra_render_rows()
t_vis = [r[3] for r in rrows]
t_hid = list({(r[0], r[1]): r[4] for r in rrows}.values())  # unique per (placement,cond)
t_img = [r[5] for r in rrows]
t_render_per_branch = mean(t_vis) + mean(t_hid) / NB   # hid shared across 8 branches
t_image_per_branch = mean(t_img)

# ---------- A ratios (per branch, per cond standalone; conservative: no cross-cond mesh-prep amortization) ----------
def A_optical(geo): return (t_render_per_branch + t_image_per_branch) / geo
def A_total(geo): return (t_ik_per_branch + t_filter_per_branch + t_render_per_branch + t_image_per_branch) / (t_ik_per_branch + t_filter_per_branch + geo)
tiers = {'frozen_as_implemented': geo_frozen, 'optimized_numpy_xform': geo_opt, 'raytest_only': geo_ray}

# ---------- placement-level bootstrap CI for A (resample placements) ----------
# build per-placement render means
place_render = {}
for p, cond, bi, tv, hid, im in rrows:
    place_render.setdefault(p, []).append(tv)
placements = sorted(place_render)
import random
random.seed(5050)
def boot_A(geo, which='optical', B=5000):
    pr = {p: mean(v) for p, v in place_render.items()}
    base_hid = mean(t_hid)
    vals = []
    for _ in range(B):
        samp = [pr[random.choice(placements)] for _ in placements]
        rvis = mean(samp); rend = rvis + base_hid / NB
        if which == 'optical':
            vals.append((rend + t_image_per_branch) / geo)
        else:
            vals.append((t_ik_per_branch + t_filter_per_branch + rend + t_image_per_branch) / (t_ik_per_branch + t_filter_per_branch + geo))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B)]

report = {}
for name, geo in tiers.items():
    report[name] = {'t_geometry_s': geo, 'A_optical': A_optical(geo), 'A_total': A_total(geo),
                    'A_optical_CI95_placement': boot_A(geo, 'optical'), 'A_total_CI95_placement': boot_A(geo, 'total')}

# ---------- write CSV ----------
csv = HERE / 'table10_summary.csv'
with open(csv, 'w') as f:
    f.write('stage,level,mean_s,median_s,sd_s,min_s,max_s,n,note\n')
    def row(name, v, note=''):
        f.write(f'{name},per_branch,{mean(v):.6f},{med(v):.6f},{pstd(v):.6f},{min(v):.6f},{max(v):.6f},{len(v)},{note}\n')
    f.write(f't_IK_181starts,per_placement,{t_ik:.6f},,,,,1,numpy multi-start\n')
    f.write(f't_cluster_refine,per_placement,{t_cluster:.6f},,,,,1,numpy\n')
    f.write(f't_selection_4way,per_placement,{t_sel:.8f},,,,,1,numpy argmin\n')
    row('t_elig_collision', t_coll, 'PhysX overlap, per branch')
    f.write(f't_capsule_O,per_branch,{t_capO:.8f},,,,,200,numpy sight proxy\n')
    row('t_raytest_S', t_S, 'mesh 9x9 shadow, per branch per cond')
    f.write(f't_mesh_usd_read,per_branch,{usd:.6f},,,,,{len(dec)},config-independent\n')
    f.write(f't_mesh_py_xform,per_branch,{py:.6f},,,,,{len(dec)},FROZEN per-vertex Python\n')
    f.write(f't_mesh_np_xform,per_branch,{npx:.6f},,,,,{len(dec)},optimized numpy (identical tris)\n')
    row('t_render_vis', t_vis, 'robot-visible 256subframes x2, per branch')
    row('t_render_hid', t_hid, 'robot-hidden ref, shared per placement-cond')
    row('t_image', t_img, 'V/D combine, per branch')
    for name, r in report.items():
        f.write(f't_geometry[{name}],per_branch,{r["t_geometry_s"]:.6f},,,,,200,A_opt={r["A_optical"]:.2f} A_tot={r["A_total"]:.2f}\n')

# ---------- write MD ----------
md = HERE / 'COMPUTATIONAL_COST_REPORT.md'
with open(md, 'w') as f:
    f.write('# T20/T21 PERF-MATCHED — Computational Cost Report (measured)\n\n')
    f.write('Hardware: Intel i9-14900KF, RTX 4070 Ti (driver 595.99.02), Ubuntu 24.04.4. Renderer: RealTimePathTracing, wrist 512x512, external 480x360, 256 subframes, REPEATS=2. CPU governor intel_pstate "powersave" (reaches 5.7 GHz turbo under load).\n\n')
    f.write('Matched on the frozen finalval2 set (25 placements x 8 branches; G1/S1). Geometry stages timed with NO render (separate pass) to avoid contamination; render stages timed separately. Functions copied verbatim from the original scripts; O/S/V reproduce exactly, D reproduces up to RTPT path-tracing noise near threshold.\n\n')
    f.write('## Per-stage wall-clock\n\n')
    f.write('| Stage | Scope | Mean | Median | SD | n | Notes |\n|---|---|---|---|---|---|---|\n')
    f.write(f'| t_IK (181 multi-start) | per placement | {t_ik*1000:.0f} ms | | | 1 | numpy least_squares |\n')
    f.write(f'| t_cluster+refine | per placement | {t_cluster*1000:.1f} ms | | | 1 | numpy |\n')
    f.write(f'| t_eligibility (collision) | per branch | {mean(t_coll)*1000:.3f} ms | {med(t_coll)*1000:.3f} ms | {pstd(t_coll)*1000:.3f} | 200 | PhysX overlap |\n')
    f.write(f'| t_capsule_O (sight) | per branch | {t_capO*1000:.3f} ms | | | 200 | numpy |\n')
    f.write(f'| t_mesh USD-read | per branch | {usd*1000:.0f} ms | | {pstd([x["t_usd_read"]["mean"] for x in dec])*1000:.0f} | {len(dec)} | config-independent |\n')
    f.write(f'| t_mesh transform (FROZEN py) | per branch | {py*1000:.0f} ms | | | {len(dec)} | per-vertex Python loop (bottleneck) |\n')
    f.write(f'| t_mesh transform (numpy opt) | per branch | {npx*1000:.1f} ms | | | {len(dec)} | identical triangles (max|diff| {max(x["py_vs_np_max_vert_absdiff"] for x in dec):.0e}) |\n')
    f.write(f'| t_mesh_S raytest (9x9) | per branch/cond | {mean(t_S)*1000:.0f} ms | {med(t_S)*1000:.0f} ms | {pstd(t_S)*1000:.1f} | 400 | seg-tri intersect |\n')
    f.write(f'| t_selection (4-way) | per placement | {t_sel*1e6:.1f} us | | | 1 | numpy argmin |\n')
    f.write(f'| t_render_vis (robot-visible) | per branch | {mean(t_vis):.2f} s | {med(t_vis):.2f} s | {pstd(t_vis):.2f} | {len(t_vis)} | 256 subframes x2 |\n')
    f.write(f'| t_render_hid (robot-hidden ref) | shared/placement-cond | {mean(t_hid):.2f} s | {med(t_hid):.2f} s | {pstd(t_hid):.2f} | {len(t_hid)} | reused across 8 branches |\n')
    f.write(f'| t_image (V/D) | per branch | {mean(t_img)*1000:.2f} ms | | {pstd(t_img)*1000:.2f} | {len(t_img)} | luminance+mask |\n\n')
    f.write(f'Render per branch = render_vis + render_hid/8 (hidden reference shared across the 8 branches of a placement-cond) = **{t_render_per_branch:.2f} s**.\n\n')
    f.write('## t_geometry — three tiers (honest decomposition)\n\n')
    f.write('The frozen selector computes the arm mesh per branch via a per-vertex Python transform that dominates t_geometry; a numpy batch transform gives byte-identical triangles. We report all three so the claim can be chosen transparently.\n\n')
    f.write('| Tier | t_geometry/branch | A_optical | A_total |\n|---|---|---|---|\n')
    for name, r in report.items():
        f.write(f'| {name} | {r["t_geometry_s"]:.3f} s | {r["A_optical"]:.1f}x [{r["A_optical_CI95_placement"][0]:.1f}, {r["A_optical_CI95_placement"][1]:.1f}] | {r["A_total"]:.1f}x [{r["A_total_CI95_placement"][0]:.1f}, {r["A_total_CI95_placement"][1]:.1f}] |\n')
    f.write('\nCI95 = placement-level nonparametric bootstrap (5000 resamples of the {} render placements). A_optical=(t_render+t_image)/t_geometry; A_total=(t_IK+t_filter+t_render+t_image)/(t_IK+t_filter+t_geometry). Per-cond standalone (mesh prep NOT amortized across G1/S1 — conservative, does not favor geometry).\n'.format(len(placements)))
    f.write('\n## Limits\n- Single machine; governor "powersave" (turbo active). Render cost fixed by 256-subframe budget, so placement variance is small.\n- t_IK/t_cluster measured on one placement (h000); 181-start cost is placement-stable but not distributed here.\n- D reproduces only up to RTPT noise near threshold; V/O/S reproduce exactly.\n- Frozen-tier t_geometry reflects an unoptimized Python mesh transform, not fundamental geometric compute.\n')
print('wrote', md, 'and', csv)
for name, r in report.items():
    print(f'{name}: t_geo={r["t_geometry_s"]:.3f}s  A_opt={r["A_optical"]:.1f}x {r["A_optical_CI95_placement"]}  A_tot={r["A_total"]:.1f}x {r["A_total_CI95_placement"]}')
print(f'render placements pooled: {placements}')
