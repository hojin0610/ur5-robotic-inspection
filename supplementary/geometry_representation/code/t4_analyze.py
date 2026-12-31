# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t4_analyze.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T4 analysis: join geometric variant predictions (t4_scores.json) with rendered ground
truth (V for sight, D for shadow), build confusion matrices per variant, count interior
obstructions the 4-corner rays miss, and bootstrap accuracy over placements.
Writes GEOMETRY_VALIDATION_REPORT.md + t4_confusion.csv. Run: python3 t4_analyze.py
"""
import json, statistics, random
from pathlib import Path
HERE = Path(__file__).parent
E4G = Path(ARCHIVE + '/inspection_exp4geom_20261105')
scores = json.load(open(HERE / 't4_scores.json'))
rendj = {(r['case_id'], r['condition'], r['branch_index']): r for r in json.load(open(E4G / 'results/c5_finalval2_render.json'))['results']}
V_PASS = 0.99; D_DELTA = 0.05
CONDS = scores['conds']
recs = scores['records']

def Vof(cid, bi):
    # V is light-independent; use measurable cond(s), average
    vs = [rendj[(cid, c, bi)]['V'] for c in CONDS if (cid, c, bi) in rendj and rendj[(cid, c, bi)].get('V') is not None and rendj[(cid, c, bi)]['measurable']]
    return (sum(vs) / len(vs)) if vs else None

def Dof(cid, cond, bi):
    r = rendj.get((cid, cond, bi))
    return r['darkening'] if (r and r.get('measurable') and r.get('darkening') is not None) else None

def confusion(pred_truth):
    tp = fp = tn = fn = 0
    for pred, truth in pred_truth:
        if truth is None: continue
        if pred and truth: tp += 1
        elif pred and not truth: fp += 1
        elif not pred and truth: fn += 1
        else: tn += 1
    n = tp + fp + tn + fn
    acc = (tp + tn) / n if n else None
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    spec = tn / (tn + fp) if (tn + fp) else None
    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn, 'n': n, 'acc': acc, 'precision': prec, 'recall': rec, 'specificity': spec}

# ---------- SIGHT: predict occlusion; truth = V<0.99 ----------
sight_variants = {'capsule_4': 'capsule_4_blocked', 'capsule_81': 'capsule_81_blocked', 'mesh_4': 'mesh_4_blocked', 'mesh_81': 'mesh_81_blocked'}
sight_pt = {k: [] for k in sight_variants}
sight_rows = []  # per config for bootstrap + interior analysis
for r in recs:
    cid, bi = r['case'], r['branch']; V = Vof(cid, bi)
    truth = (V < V_PASS) if V is not None else None
    row = {'case': cid, 'branch': bi, 'V': V, 'truth_occluded': truth}
    for k, fld in sight_variants.items():
        p = bool(r['sight'][fld]); sight_pt[k].append((p, truth)); row[k] = p
    row['cap4_hits'] = r['sight']['capsule_4_hits']; row['cap81_hits'] = r['sight']['capsule_81_hits']
    row['mesh4_hits'] = r['sight']['mesh_4_hits']; row['mesh81_hits'] = r['sight']['mesh_81_hits']
    sight_rows.append(row)
sight_conf = {k: confusion(v) for k, v in sight_pt.items()}

# interior obstruction: 4-corner clear but denser/mesh blocked
interior = [r for r in sight_rows if (not r['capsule_4']) and (r['capsule_81'] or r['mesh_4'] or r['mesh_81'])]
interior_realoccl = [r for r in interior if r['truth_occluded'] is True]
# the specific T4 question: 4-corner-ray (mesh) misses interior hit present in 81-sample mesh
mesh4clear_mesh81blocked = [r for r in sight_rows if (r['mesh4_hits'] == 0 and r['mesh81_hits'] > 0)]
mesh4clear_81_realoccl = [r for r in mesh4clear_mesh81blocked if r['truth_occluded'] is True]

# ---------- SHADOW: predict shadow; truth = D>0.05 (per cond) ----------
shadow_variants = {'capsule_4': 'capsule_4_blocked', 'capsule_81': 'capsule_81_blocked', 'mesh_4': 'mesh_4_blocked', 'mesh_81': 'mesh_81_blocked'}
shadow_pt = {k: [] for k in shadow_variants}
shadow_ratio_D = []  # (mesh_81_ratio, D) for correlation
for r in recs:
    cid, bi = r['case'], r['branch']
    for cond in CONDS:
        D = Dof(cid, cond, bi); truth = (D > D_DELTA) if D is not None else None
        sh = r['shadow'][cond]
        for k, fld in shadow_variants.items():
            shadow_pt[k].append((bool(sh[fld]), truth))
        if D is not None:
            shadow_ratio_D.append((sh['mesh_81_ratio'], D))
shadow_conf = {k: confusion(v) for k, v in shadow_pt.items()}

def pearson(xy):
    if len(xy) < 3: return None
    xs = [a for a, b in xy]; ys = [b for a, b in xy]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in xy)
    den = (sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) ** 0.5
    return num / den if den else None
rho = pearson(shadow_ratio_D)

# ---------- placement bootstrap of accuracy (sight capsule_4 vs mesh_81) ----------
placements = sorted({r['case'] for r in sight_rows})
by_place = {}
for r in sight_rows:
    by_place.setdefault(r['case'], []).append(r)
random.seed(5050)
def boot_acc(variant, B=5000):
    vals = []
    for _ in range(B):
        samp = []
        for _ in placements:
            samp += by_place[random.choice(placements)]
        pt = [(r[variant], r['truth_occluded']) for r in samp]
        c = confusion(pt)
        if c['acc'] is not None: vals.append(c['acc'])
    vals.sort(); return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]) if vals else (None, None)
sight_boot = {k: boot_acc(k) for k in sight_variants}

# ---------- write CSV ----------
with open(HERE / 't4_confusion.csv', 'w') as f:
    f.write('role,variant,tp,fp,tn,fn,n,accuracy,precision,recall,specificity\n')
    for k, c in sight_conf.items():
        f.write(f"sight,{k},{c['tp']},{c['fp']},{c['tn']},{c['fn']},{c['n']},{c['acc']},{c['precision']},{c['recall']},{c['specificity']}\n")
    for k, c in shadow_conf.items():
        f.write(f"shadow,{k},{c['tp']},{c['fp']},{c['tn']},{c['fn']},{c['n']},{c['acc']},{c['precision']},{c['recall']},{c['specificity']}\n")

# ---------- write MD ----------
with open(HERE / 'GEOMETRY_VALIDATION_REPORT.md', 'w') as f:
    f.write('# T4 — Capsule vs Mesh x 4-corner vs 81-sample: geometric validation\n\n')
    f.write(f"finalval2 {len(recs)} configs (25 placements x 8 branches). Ground truth: rendered V (sight, occluded if V<{V_PASS}) and D (shadow, shadowed if D>{D_DELTA}). Geometry only, no new RGB.\n\n")
    fc = scores['frame_coincidence_numpy_vs_isaac_m']
    f.write(f"Frame coincidence numpy-vs-Isaac: camera max {fc['cam_max']*1000:.3f} mm, target-corner max {fc['corner_max']*1000:.3f} mm (ray endpoints shared across primitive/sampling).\n\n")
    f.write('## Sight (does the arm occlude the wrist camera view of the target?)\n\n')
    f.write('| Variant | acc | precision | recall | specificity | TP | FP | FN | TN |\n|---|---|---|---|---|---|---|---|---|\n')
    for k in sight_variants:
        c = sight_conf[k]; b = sight_boot[k]
        f.write(f"| {k} | {c['acc']:.3f} [{b[0]:.3f},{b[1]:.3f}] | {c['precision'] if c['precision'] is not None else '-'} | {c['recall'] if c['recall'] is not None else '-'} | {c['specificity'] if c['specificity'] is not None else '-'} | {c['tp']} | {c['fp']} | {c['fn']} | {c['tn']} |\n")
    f.write(f"\n(acc CI95 = placement bootstrap, 5000 resamples. precision/recall formatted raw.)\n\n")
    f.write('### Interior obstruction missed by 4 corner rays\n')
    f.write(f"- configs where 4-corner sight = CLEAR but a denser/mesh test = BLOCKED: **{len(interior)}**\n")
    f.write(f"  - of those, truly occluded (V<{V_PASS}): **{len(interior_realoccl)}**\n")
    f.write(f"- mesh 4-corner=0 hits but mesh 9x9=>0 hits (pure sampling-density miss): **{len(mesh4clear_mesh81blocked)}**; of those truly occluded: **{len(mesh4clear_81_realoccl)}**\n\n")
    if interior_realoccl:
        f.write('  real-occlusion cases missed by 4 corners: ' + ', '.join(f"{r['case']}/b{r['branch']}(V={r['V']:.3f})" for r in interior_realoccl[:20]) + '\n\n')
    f.write('## Shadow (does the arm cast shadow on the target?)\n\n')
    f.write('| Variant | acc | precision | recall | specificity | TP | FP | FN | TN |\n|---|---|---|---|---|---|---|---|---|\n')
    for k in shadow_variants:
        c = shadow_conf[k]
        f.write(f"| {k} | {c['acc']:.3f} | {c['precision'] if c['precision'] is not None else '-'} | {c['recall'] if c['recall'] is not None else '-'} | {c['specificity'] if c['specificity'] is not None else '-'} | {c['tp']} | {c['fp']} | {c['fn']} | {c['tn']} |\n")
    f.write(f"\nShadow continuous: Pearson(mesh_9x9 blocking ratio, D) = {rho:.3f} over {len(shadow_ratio_D)} measurable obs.\n\n")
    f.write('## Takeaway\n')
    f.write('- O uses capsule+4-corner, S uses mesh+9x9; this table quantifies accuracy vs rendered V/D for all 4 combinations in each role, justifying the frozen choice beyond cost.\n')
    f.write('- Frozen reproduction: sight capsule_4 == occ_proxy sign and mesh_9x9 == stored shadow_mesh_ratio (see t4_scores.json xcheck).\n')
    f.write('- CI = placement-level (configs within a placement are dependent; 400 sight/shadow obs are NOT independent).\n')
print('wrote GEOMETRY_VALIDATION_REPORT.md and t4_confusion.csv')
print('SIGHT:')
for k in sight_variants:
    c = sight_conf[k]; print(f"  {k:11s} acc={c['acc']:.3f} prec={c['precision']} rec={c['recall']} spec={c['specificity']} (TP{c['tp']} FP{c['fp']} FN{c['fn']} TN{c['tn']})")
print(f"interior missed by 4-corner: {len(interior)} (real-occl {len(interior_realoccl)}); mesh4=0&mesh81>0: {len(mesh4clear_mesh81blocked)} (real-occl {len(mesh4clear_81_realoccl)})")
print('SHADOW:')
for k in shadow_variants:
    c = shadow_conf[k]; print(f"  {k:11s} acc={c['acc']:.3f} prec={c['precision']} rec={c['recall']} spec={c['specificity']} (TP{c['tp']} FP{c['fp']} FN{c['fn']} TN{c['tn']})")
print(f"Pearson(mesh_9x9 ratio, D) = {rho:.3f}")
