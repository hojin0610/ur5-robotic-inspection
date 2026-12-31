"""Reference plots of the data panels of Figs. 4, 5, 6 and 7(a) from the package results.

These regenerate the plotted quantities (not the camera-ready layout of the manuscript) so that every plotted
number can be traced to a file in results/. Image panels (Figs. 2, 7(b)) come from the capture scripts in
experiments/ (data/exp1/fig2_br5_capture/, data/exp4/c5_images/, data/exp4/fig7_h023_s1_capture/);
Figs. 1, 3 and A1-A2 are illustrations whose numbers are listed in Table A4 and PAPER_MAPPING.md.

Inputs : results/exp2/exp23_mesh_selection.json, results/exp2/exp23_observations.csv,
         results/exp4/exp4_mesh_candidates.csv, results/exp4/exp4_mesh_placement_light.csv,
         results/exp4/exp4_mesh_selection.json, results/exp4/exp4_rvis_S_sweep.csv, data/exp4/finalval2_cases.json
Outputs: outputs/figures/fig4_visibility_illumination_feasibility.png, fig5_rvis_direction.png,
         fig6_validation_selection.png, fig7a_darkening_distribution.png
Run    : python scripts/make_figures.py      (numpy + matplotlib)
"""
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUTROOT = Path(os.environ.get('UR5I_OUTPUT_DIR', str(REPO / 'outputs')))
RES = REPO / 'results'
OUT = OUTROOT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, LIGHT = '#257de0', '#f47230', '#00b894', '#8a8a8a', '#e3e3e3'
INK, TEXT2 = '#191919', '#666666'
LIGHTS = ['G1', 'G2', 'G3', 'G4', 'S1', 'S2']
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': TEXT2, 'axes.labelcolor': INK, 'xtick.color': TEXT2,
                     'ytick.color': TEXT2, 'axes.grid': True, 'grid.color': '#eeeeee', 'grid.linewidth': 0.6,
                     'legend.frameon': False, 'savefig.dpi': 200})


def rows(p):
    return list(csv.DictReader(open(p)))


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print('wrote', OUT / name)


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ================================================================ Fig. 4: Experiments 2/3 (a-c) and 4 (d)
e23 = json.loads((RES / 'exp2/exp23_mesh_selection.json').read_text())
obs = rows(RES / 'exp2/exp23_observations.csv')
cand = rows(RES / 'exp4/exp4_mesh_candidates.csv')
fig = plt.figure(figsize=(11, 7.2))
gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 1.2], hspace=0.75, wspace=0.35)
a = fig.add_subplot(gs[0, :3])
rules = ['Pose', 'Collision', 'Occ', 'Occ+Collision']
v = [e23['table_A5'][m]['all'] for m in rules]
a.barh(range(4), [100 * x / e23['placements'] for x in v], color=BLUE, height=0.6)
for i, x in enumerate(v):
    a.text(100 * x / e23['placements'] + 1, i, f'{x}/{e23["placements"]}', va='center', color=INK)
a.set_yticks(range(4), rules); a.invert_yaxis(); a.set_xlim(0, 112); a.grid(axis='y', visible=False)
a.set_xlabel('placements with V >= 0.99 (%)'); a.set_title('(a) visibility success, Experiment 2', loc='left', fontsize=8)
b = fig.add_subplot(gs[0, 3:])
for i, L in enumerate(LIGHTS):
    t = e23['table_A6'][L]
    b.plot(t['ci95'], [i, i], color=BLUE, lw=2, solid_capstyle='round'); b.plot(t['mean_delta_D'], i, 'o', color=BLUE, ms=6, mec='white', mew=1.5)
b.axvline(0, color=GRAY, lw=0.8)
b.set_yticks(range(6), LIGHTS); b.invert_yaxis(); b.grid(axis='y', visible=False)
b.set_xlabel('mean D (Pose) - mean D (Occ), 95% bootstrap interval')
b.set_title(f"(b) paired reduction in darkening ({e23['table_A6']['G1']['n_pairs']} placements per light)", loc='left', fontsize=8)
d = np.linspace(0, 1, 201)
for k, L in enumerate(LIGHTS):
    ax = fig.add_subplot(gs[1, k])
    D = {m: {r['case']: float(r['D']) for r in obs if r['light'] == L and r['rule'] == m and r['measurable'] == 'True'} for m in ('Pose', 'Occ')}
    pairs = sorted(set(D['Pose']) & set(D['Occ']))
    for m, col in (('Pose', ORANGE), ('Occ', BLUE)):
        x = np.array([D[m][c] for c in pairs])
        ax.plot(d, [100 * np.mean(x <= t) for t in d], color=col, lw=2, label=m)
    ax.axvline(0.05, color=GRAY, lw=0.8, ls='--'); ax.set_ylim(0, 102)
    ax.set_title(f'{L} (n = {len(pairs)})', fontsize=8); ax.set_xlabel('d')
    if k == 0:
        ax.set_ylabel('placements with D <= d (%)'); ax.legend(loc='lower right')
        ax.text(0, 1.22, '(c) distribution of darkening, Experiment 3', transform=ax.transAxes, fontsize=8)
    else:
        ax.set_yticklabels([])
ok = {}
for r in cand:
    feas = r['measurable'] == 'True' and float(r['V']) >= 0.99 and float(r['D']) <= 0.05
    ok[(r['case'], int(r['b']), r['light'])] = (r['eligible'] == 'True', feas)
cases = sorted({r['case'] for r in cand})
cat = np.zeros((8, len(cases)), int)          # 0 ineligible, 1 neither, 2 S1 only, 3 G1 only, 4 both
for j, c in enumerate(cases):
    for bb in range(8):
        el, g = ok[(c, bb, 'G1')]; _, s = ok[(c, bb, 'S1')]
        cat[bb, j] = 0 if not el else (4 if g and s else 3 if g else 2 if s else 1)
cmap = matplotlib.colors.ListedColormap(['white', LIGHT, AQUA, ORANGE, BLUE])
a = fig.add_subplot(gs[2, :5])
a.imshow(cat, cmap=cmap, vmin=0, vmax=4, aspect='auto', origin='lower')
a.set_xticks(range(len(cases)), range(len(cases)), fontsize=6); a.set_yticks(range(8), [f'br{x}' for x in range(8)])
a.set_xticks(np.arange(-.5, len(cases)), minor=True); a.set_yticks(np.arange(-.5, 8), minor=True)
a.grid(which='minor', color='white', lw=2); a.grid(which='major', visible=False); a.tick_params(which='minor', length=0)
changed = [j for j in range(len(cases)) if any(cat[x, j] in (2, 3) for x in range(8))]
a.plot(changed, [8.0] * len(changed), 'v', color=INK, ms=5, clip_on=False)
a.set_xlabel('held-out placement index')
a.set_title(f'(d) optical feasibility under G1 and S1, Experiment 4 (triangles: feasible set changes, {len(changed)} placements)',
            loc='left', fontsize=8)
bx = fig.add_subplot(gs[2, 5])
names = ['both lights', 'G1 only', 'S1 only', 'neither', 'ineligible']
vals = [int((cat == k).sum()) for k in (4, 3, 2, 1, 0)]
bx.barh(range(5), vals, color=[BLUE, ORANGE, AQUA, LIGHT, 'white'], edgecolor=[BLUE, ORANGE, AQUA, GRAY, GRAY], height=0.7)
for i, x in enumerate(vals):
    bx.text(x + 3, i, str(x), va='center', color=INK)
bx.set_yticks(range(5), names); bx.yaxis.tick_right(); bx.invert_yaxis(); bx.set_xlim(0, 175); bx.grid(axis='y', visible=False)
bx.spines['right'].set_visible(True); bx.spines['left'].set_visible(False); bx.set_xlabel('configurations')
save(fig, 'fig4_visibility_illumination_feasibility.png')

# ================================================================ Fig. 5: R_vis over illumination directions
g1 = {(r['case'], int(r['b'])): r for r in cand if r['light'] == 'G1'}
sweep = {}
for r in rows(RES / 'exp4/exp4_rvis_S_sweep.csv'):
    sweep.setdefault((r['case'], int(r['az_label']), int(r['el'])), []).append((int(r['b']), int(r['S_hits'])))
AZ = sorted({k[1] for k in sweep}); EL = sorted({k[2] for k in sweep})
R = np.zeros((len(EL), len(AZ)))
for i, el in enumerate(EL):
    for j, az in enumerate(AZ):
        vals = []
        for c in cases:
            E = [(bb, s) for bb, s in sweep[(c, az, el)] if g1[(c, bb)]['eligible'] == 'True']
            m = min(s for _, s in E); M = [bb for bb, s in E if s == m]
            vals.append(sum(int(g1[(c, bb)]['O_mesh_hits']) == 0 for bb in M) / len(M))
        R[i, j] = np.mean(vals)
fig, ax = plt.subplots(figsize=(8, 3.2))
im = ax.imshow(R, cmap='Blues_r', vmin=0.90, vmax=1.0, aspect='auto', origin='lower',
               extent=[AZ[0] - 5, AZ[-1] + 5, -0.5, len(EL) - 0.5])
ax.set_yticks(range(len(EL)), EL); ax.set_xticks(range(0, 361, 45)); ax.grid(False)
ax.set_xlabel('light azimuth label (deg)'); ax.set_ylabel('light elevation (deg)')
fig.colorbar(im, ax=ax, label='mean R_vis', shrink=0.9)
ei = {el: i for i, el in enumerate(EL)}
yel = lambda e: np.interp(e, EL, range(len(EL)))  # noqa: E731
cs = json.loads((REPO / 'data/exp4/finalval2_cases.json').read_text())['cases']
g1l = cs[0]['conditions']['G1']['lights'][0]
s1 = [c['conditions']['S1']['lights'][0] for c in cs]
ax.plot(g1l['az'], yel(g1l['el']), 'o', mfc='none', mec=INK, ms=9, mew=1.5)
ax.text(g1l['az'] + 6, yel(g1l['el']) - 0.25, 'G1', color=INK)
az0, az1 = min(s['az'] for s in s1), max(s['az'] for s in s1); e0, e1 = min(s['el'] for s in s1), max(s['el'] for s in s1)
ax.add_patch(plt.Rectangle((az0, yel(e0)), az1 - az0, yel(e1) - yel(e0), fill=False, ls='--', ec=INK, lw=1))
ax.text(az0, yel(e1) + 0.15, 'S1 range', color=INK)
ax.plot(325, ei[5], 'D', mfc='none', mec=ORANGE, ms=8, mew=1.5); ax.text(325 - 30, ei[5] + 0.3, 'h004', color=INK)
for az, el in ((265, 50), (275, 50), (275, 60)):
    ax.plot(az, ei[el], '^', mfc='none', mec=ORANGE, ms=7, mew=1.5)
ax.text(285, ei[60] - 0.1, 'h014', color=INK)
ax.set_title(f'Fig. 5  mean R_vis over {len(cases)} placements: min {R.min():.3f}, overall mean {R.mean():.3f}', loc='left', fontsize=8)
save(fig, 'fig5_rvis_direction.png')

# ================================================================ Fig. 6: validation (a, b) and selection (c, d)
sel = json.loads((RES / 'exp4/exp4_mesh_selection.json').read_text())
pl = rows(RES / 'exp4/exp4_mesh_placement_light.csv')
idx = {(r['case'], r['light'], int(r['b'])): r for r in cand}
fig, axs = plt.subplots(1, 4, figsize=(13, 3.1), gridspec_kw={'width_ratios': [1, 1.3, 1.1, 1.1], 'wspace': 0.6})
a = axs[0]
post = [r for r in cand if r['light'] == 'G1']
for k in range(5):
    occ = np.array([1 - float(r['V']) for r in post if int(r['O_mesh_hits']) == k])
    if len(occ):
        a.plot(np.maximum(occ, 1e-4), k + np.random.default_rng(k).uniform(-.15, .15, len(occ)), 'o', ms=3, color=BLUE, alpha=.7)
a.set_xscale('symlog', linthresh=1e-3); a.set_xlim(0, 1.4); a.axvline(0.01, color=GRAY, ls='--', lw=0.8)
a.set_yticks(range(5), [f"{k}/4 ({sum(int(r['O_mesh_hits']) == k for r in post)})" for k in range(5)]); a.set_ylabel('O (blocked sight rays), n'); a.set_xlabel('obscured fraction 1 - V')
a.set_title('(a) sight path, 200 configurations', loc='left', fontsize=8)
bx = axs[1]
bins = [(0, 0), (1, 20), (21, 40), (41, 60), (61, 80), (81, 81)]
for k, (L, col) in enumerate((('G1', BLUE), ('S1', ORANGE))):
    m = [r for r in cand if r['light'] == L and r['measurable'] == 'True']
    for i, (lo, hi) in enumerate(bins):
        Dv = np.array([float(r['D']) for r in m if lo <= round(81 * float(r['S'])) <= hi])
        if not len(Dv):
            continue
        y = i + (k - .5) * .3
        bx.plot([Dv.min(), Dv.max()], [y, y], color=col, lw=0.8); bx.plot(np.percentile(Dv, [25, 75]), [y, y], color=col, lw=3)
        bx.plot(np.median(Dv), y, 'o', color=col, ms=5, mec='white', mew=1, label=f'{L} ({len(m)})' if i == 0 else None)
bx.axvline(0.05, color=GRAY, ls='--', lw=0.8)
bx.set_yticks(range(len(bins)), ['0' if lo == hi == 0 else '81' if lo == 81 else f'{lo}-{hi}' for lo, hi in bins])
bx.set_ylabel('blocked light rays (81 S)'); bx.set_xlabel('darkened fraction D'); bx.legend(loc='lower right')
bx.set_title('(b) illumination path, measurable observations', loc='left', fontsize=8)
R5 = ['Pose', 'Occ', 'Shadow', 'Full', 'Oracle']; x = np.arange(5)
c_ = axs[2]
for k, (L, col) in enumerate((('G1', BLUE), ('S1', ORANGE))):
    s = np.array([sel['per_light'][L]['success'][r] for r in R5]); lo, hi = wilson(s, 25)
    c_.bar(x + (k - .5) * .36, 100 * s / 25, .34, color=col, label=L)
    c_.errorbar(x + (k - .5) * .36, 100 * s / 25, yerr=[100 * (s / 25 - lo), 100 * (hi - s / 25)], fmt='none', ecolor=INK, lw=0.8, capsize=2)
c_.axhline(100 * sel['per_light']['G1']['random_branch_expected_success'] / 25, color=GRAY, ls='--', lw=0.8)
c_.set_xticks(x, R5, rotation=30); c_.set_ylabel('optical success (%)'); c_.set_ylim(0, 105); c_.legend(loc='upper left')
c_.set_title('(c) success, Wilson 95% intervals', loc='left', fontsize=8)
d_ = axs[3]
for k, (L, col) in enumerate((('G1', BLUE), ('S1', ORANGE))):
    md = [sel['per_light'][L]['mean_D_measurable'][r] for r in R5]
    d_.bar(x + (k - .5) * .36, [m[0] for m in md], .34, color=col, label=L)
d_.set_xticks(x, R5, rotation=30); d_.set_ylabel('mean measurable D'); d_.legend(loc='upper right')
d_.set_title("(d) mean D (n = %d for Pose, 25 otherwise)" % sel['per_light']['G1']['mean_D_measurable']['Pose'][1], loc='left', fontsize=8)
save(fig, 'fig6_validation_selection.png')

# ================================================================ Fig. 7(a): ordered D per rule
fig, axs = plt.subplots(1, 5, figsize=(11, 2.6), sharey=True)
for ax, r in zip(axs, R5):
    for L, col in (('G1', BLUE), ('S1', ORANGE)):
        Dv, Vbad = [], []
        for p in pl:
            if p['light'] != L:
                continue
            o = idx[(p['case'], L, int(p[f'pick_{r}']))]
            if o['measurable'] == 'True':
                Dv.append(float(o['D'])); Vbad.append(float(o['V']) < 0.99)
        order = np.argsort(Dv); Dv = np.maximum(np.array(Dv)[order], 3e-4); Vbad = np.array(Vbad)[order]
        q = 100 * (np.arange(len(Dv)) + 0.5) / len(Dv)
        ax.step(q, Dv, where='mid', color=col, lw=1.8, label=f'{L} (n={len(Dv)})')
        ax.plot(q[Vbad], np.full(Vbad.sum(), 1.6), '|', color=col, ms=6)
    ax.axhspan(3e-4, 0.05, color=LIGHT, zorder=0); ax.set_yscale('log'); ax.set_ylim(2.5e-4, 2.2)
    ax.set_title(r, fontsize=8)
axs[0].set_ylabel('darkened fraction D (floor 0.0003)'); axs[0].legend(loc='upper left', fontsize=6)
fig.supxlabel('percentile of measurable placements (%); ticks at top: V < 0.99', fontsize=8)
save(fig, 'fig7a_darkening_distribution.png')
