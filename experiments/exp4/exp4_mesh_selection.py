"""Experiment 4 - mesh-based selection rules and validation statistics (paper Sec. 4.4/4.5, Figs. 4(d), 6, 7(a),
Tables A7 and A8, Appendices A.2 and A.5; geometry only for selection).

Inputs (all archived): data/exp4/finalval2_cases.json (placements, IK branches, q_start, lights),
data/exp4/finalval2_geom.json (eligibility checks, capsule sight score, archived mesh S with 81 light rays,
oriented target corners), data/exp4/c5_finalval2_render.json (rendered V and D; evaluation only) and the
mesh cache. Steps:

 1. mesh sight measure O (4 corner rays; base..wrist_1) for the 200 postures and a recomputation of the
    81-ray illumination measure S for the 400 branch-light observations (compared with the archived S;
    the archived S is used for all statistics, as in the paper);
 2. selection over the common eligible set E (pose_ok, collision_free, no target contact):
    Pose = min ||q - q_start||, Occ = min O, Shadow = min S, Full = min S over {O = 0},
    ties -> lowest stored branch index; Oracle (evaluation only) = min rendered D over measurable V >= 0.99;
 3. optical success (V >= 0.99 and D <= 0.05, measurable), McNemar exact tests with Holm correction,
    candidate-level prediction of D > 0.05 by S > 0, within-placement ranking and regret, each with percentile
    95% intervals from 2,000 placement bootstrap samples (seed 2026), feasibility counts.

Writes outputs/exp4/results/{exp4_mesh_candidates.csv, exp4_mesh_placement_light.csv, exp4_mesh_selection.json}.
Run: python experiments/exp4/exp4_mesh_selection.py  [--no-recompute]   (numpy + scipy)
"""
import argparse
import csv
import json
import sys
from math import comb
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import kendalltau, rankdata, spearmanr  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--no-recompute', action='store_true', help='skip the mesh ray tests (use archived mesh O csv)')
ap.add_argument('--boot', type=int, default=2000)
ap.add_argument('--seed', type=int, default=2026)
args = ap.parse_args()

V_MIN, D_MAX, LIGHTS = 0.99, 0.05, ('G1', 'S1')
cases = json.loads(P.data('exp4', 'finalval2_cases.json').read_text())['cases']
geom = json.loads(P.data('exp4', 'finalval2_geom.json').read_text())
rend = {(r['case_id'], r['condition'], r['branch_index']): r
        for r in json.loads(P.upstream('exp4', 'results/c5_finalval2_render.json',
                                       P.data('exp4', 'c5_finalval2_render.json')).read_text())['results']}

# ------------------------------------------------------------------ 1. mesh measures
rows = []
if not args.no_recompute:
    import cached_geometry as UG
    ev = UG.Evaluator(UG.load_cache(P.MESH_CACHE))
for c in cases:
    cid = c['case_id']; g = geom[cid]
    corners = np.array(g['oriented_top_corners_world'], float)
    for bi, br in enumerate(c['branches']):
        gb = g['branches'][str(bi)]
        if not args.no_recompute:
            W, Wc = ev.fk(br['q_rad']); T = ev.transform(W)
            o_hits, _ = ev.O(Wc[:3, 3], corners, T)
            grid = UG.grid_pts(corners)
        for L in LIGHTS:
            r = rend[(cid, L, bi)]
            row = dict(case=cid, light=L, b=bi, eligible=bool(gb['pose_ok'] and gb['collision_free'] and not gb['target_overlap_shapes']),
                       pose_ok=bool(gb['pose_ok']), collision_free=bool(gb['collision_free']),
                       target_contact=int(gb['target_overlap_shapes']), dist_start=float(gb['dist_start_rad']),
                       O_capsule=float(gb['occ_proxy']), S=float(gb['shadow_mesh_ratio'][L]),
                       V=float(r['V']) if r.get('V') is not None else np.nan,
                       D=float(r['darkening']) if r.get('measurable') and r.get('darkening') is not None else np.nan,
                       measurable=bool(r.get('measurable')))
            if not args.no_recompute:
                lt = c['conditions'][L]['lights'][0]
                s_hits, _ = ev.S(grid, UG.emission(lt['az'], lt['el'], ev.c['R_parent']), T)
                row.update(O_mesh_hits=int(o_hits), S_recomputed=round(s_hits / 81, 4))
            rows.append(row)

out_dir = P.workdir('exp4') / 'results'
cand_csv = out_dir / 'exp4_mesh_candidates.csv'
if args.no_recompute:
    old = {(r['case'], r['light'], int(r['b'])): r for r in csv.DictReader(open(P.upstream('exp4', 'results/exp4_mesh_candidates.csv', P.results('exp4', 'exp4_mesh_candidates.csv'))))}
    for r in rows:
        o = old[(r['case'], r['light'], r['b'])]
        r.update(O_mesh_hits=int(o['O_mesh_hits']), S_recomputed=float(o['S_recomputed']))
with cand_csv.open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

S_match = sum(abs(r['S'] - r['S_recomputed']) < 1e-4 for r in rows)
print(f'S recomputed == archived for {S_match}/{len(rows)} branch-light observations')

# ------------------------------------------------------------------ 2. selection
def pick(E, key):
    return min(E, key=lambda r: (key(r), r['b'])) if E else None


groups = {}
for r in rows:
    groups.setdefault((r['case'], r['light']), []).append(r)
ok = lambda r: bool(r is not None and r['measurable'] and r['V'] >= V_MIN and r['D'] <= D_MAX)  # noqa: E731
sel, pl = {}, []
for (cid, L), g in sorted(groups.items()):
    E = [r for r in g if r['eligible']]
    clear = [r for r in E if r['O_mesh_hits'] == 0]
    meas = [r for r in E if r['measurable'] and r['V'] >= V_MIN]
    s = dict(Pose=pick(E, lambda r: r['dist_start']), Occ=pick(E, lambda r: r['O_mesh_hits']),
             Shadow=pick(E, lambda r: r['S']), Full=pick(clear, lambda r: r['S']),
             Oracle=pick(meas, lambda r: r['D']),
             Full_qtie=min(clear, key=lambda r: (r['S'], r['dist_start'], r['b'])) if clear else None)
    sel[(cid, L)] = s
    m = [r for r in E if r['measurable']]
    minS = min(r['S'] for r in m); tied = [r for r in m if r['S'] == minS]; minD = min(r['D'] for r in m)
    fixed = min(tied, key=lambda r: r['b'])
    def _tau(ms):
        Sv = np.array([r['S'] for r in ms]); Dv = np.array([r['D'] for r in ms])
        return kendalltau(Sv, Dv).statistic if np.ptp(Sv) > 0 and np.ptp(Dv) > 0 else np.nan
    tau = _tau(m)                                             # eligible, measurable configurations
    tau_gen = _tau([r for r in g if r['measurable']])          # all generated, measurable configurations
    full_ties = [r for r in clear if r['S'] == s['Full']['S']] if s['Full'] else []
    pl.append(dict(case=cid, light=L, n_eligible=len(E), n_feasible=sum(ok(r) for r in E),
                   frac_feasible=sum(ok(r) for r in E) / len(E), min_S_clear=min((r['S'] for r in clear), default=np.nan),
                   full_tied=len(full_ties) > 1, min_D_fixed_order=fixed['D'] == minD,
                   min_D_any_tied=any(r['D'] == minD for r in tied), kendall_tau_b=tau, kendall_tau_b_generated=tau_gen,
                   regret=(s['Full']['D'] - s['Oracle']['D']) if (ok(s['Full']) or (s['Full']['measurable'] and s['Full']['V'] >= V_MIN)) and s['Oracle'] else np.nan,
                   **{f'pick_{k}': (v['b'] if v else None) for k, v in s.items()},
                   **{f'ok_{k}': ok(v) for k, v in s.items()}))
with (out_dir / 'exp4_mesh_placement_light.csv').open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(pl[0])); w.writeheader(); w.writerows(pl)

# ------------------------------------------------------------------ 3. statistics
def mcnemar(a, b):
    """exact two-sided McNemar on paired booleans; returns (gains a-only, losses b-only, p)."""
    bb = sum(x and not y for x, y in zip(a, b)); cc = sum(y and not x for x, y in zip(a, b)); n = bb + cc
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(bb, cc) + 1)) / 2 ** n) if n else 1.0
    return bb, cc, p


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj


rules = ['Pose', 'Occ', 'Shadow', 'Full', 'Oracle']
res = {'n_observations': len(rows), 'n_measurable': sum(r['measurable'] for r in rows),
       'n_eligible_observations': sum(r['eligible'] for r in rows),
       'n_eligible_measurable': sum(r['eligible'] and r['measurable'] for r in rows),
       'S_recomputed_equal_archived': f'{S_match}/{len(rows)}', 'per_light': {}}
contr = []
for L in LIGHTS:
    keys = sorted(k for k in sel if k[1] == L)
    succ = {k_: [ok(sel[k][k_]) for k in keys] for k_ in rules + ['Full_qtie']}
    meanD = {k_: [sel[k][k_]['D'] for k in keys if sel[k][k_]['measurable']] for k_ in rules}
    rand = sum(sum(ok(r) for r in groups[k] if r['eligible']) / sum(r['eligible'] for r in groups[k]) for k in keys)
    res['per_light'][L] = {'success': {k_: int(sum(v)) for k_, v in succ.items()},
                           'mean_D_measurable': {k_: [round(float(np.mean(v)), 4), len(v)] for k_, v in meanD.items()},
                           'random_branch_expected_success': round(rand, 2),
                           'full_equals_shadow': sum(sel[k]['Full']['b'] == sel[k]['Shadow']['b'] for k in keys),
                           'occ_differs_from_shadow': sum(sel[k]['Occ']['b'] != sel[k]['Shadow']['b'] for k in keys),
                           'full_qtie_changed': sum(sel[k]['Full']['b'] != sel[k]['Full_qtie']['b'] for k in keys)}
    for ref in ('Pose', 'Occ'):
        contr.append((f'Full_vs_{ref}', L, *mcnemar(succ['Full'], succ[ref])))
    contr.append(('Shadow_vs_Occ', L, *mcnemar(succ['Shadow'], succ['Occ'])))
adj = holm([c[4] for c in contr])
res['mcnemar_holm'] = [dict(contrast=c[0], light=c[1], gains=c[2], losses=c[3], p_exact=c[4], p_holm=a) for c, a in zip(contr, adj)]

# candidate-level prediction of D > 0.05 by S > 0 and ranking statistics, placement bootstrap
cids = sorted({r['case'] for r in rows})


def pred_stats(rs):
    m = [r for r in rs if r['measurable']]
    y = np.array([r['D'] > D_MAX for r in m]); s = np.array([r['S'] for r in m]); p = s > 0
    tp, fp, fn, tn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum()), int((~y & ~p).sum())
    rk = rankdata(s); auc = (rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
    return dict(n=len(rs), n_measurable=len(m), TP=tp, FP=fp, FN=fn, TN=tn, recall=tp / (tp + fn), precision=tp / (tp + fp),
                roc_auc=float(auc), spearman_S_D=float(spearmanr(s, [r['D'] for r in m]).statistic))


def boot(rs, fn, keys):
    rng = np.random.default_rng(args.seed); by = {c: [r for r in rs if r['case'] == c] for c in cids}; out = []
    for _ in range(args.boot):
        pick_ = rng.integers(len(cids), size=len(cids))
        st = fn([r for j in pick_ for r in by[cids[j]]]); out.append([st[k] for k in keys])
    return {k: [round(float(x), 4) for x in np.nanpercentile(np.array(out)[:, i], [2.5, 97.5])] for i, k in enumerate(keys)}


bk = ['recall', 'precision', 'roc_auc', 'spearman_S_D']
res['prediction_generated'] = pred_stats(rows); res['prediction_generated']['ci95'] = boot(rows, pred_stats, bk)
el = [r for r in rows if r['eligible']]
res['prediction_eligible'] = pred_stats(el); res['prediction_eligible']['ci95'] = boot(el, pred_stats, bk)
res['ranking'] = {'min_D_fixed_order': int(sum(x['min_D_fixed_order'] for x in pl)),
                  'min_D_any_tied_min_S': int(sum(x['min_D_any_tied'] for x in pl)),
                  'mean_kendall_tau_b_eligible': round(float(np.nanmean([x['kendall_tau_b'] for x in pl])), 4),
                  'mean_kendall_tau_b_generated': round(float(np.nanmean([x['kendall_tau_b_generated'] for x in pl])), 4),
                  'undefined_tau': int(sum(np.isnan(x['kendall_tau_b']) for x in pl)),
                  'mean_regret_full_vs_oracle': round(float(np.nanmean([x['regret'] for x in pl])), 5),
                  'mean_regret_full_vs_oracle_note': 'mesh-based Full; the archived capsule-based Full pick differs only at h016/S1',
                  'full_key_ties': int(sum(x['full_tied'] for x in pl))}


def boot_pl(fns):
    """percentile 95% intervals of placement-light statistics under the same placement bootstrap."""
    rng = np.random.default_rng(args.seed); by = {c: [x for x in pl if x['case'] == c] for c in cids}; out = []
    for _ in range(args.boot):
        pick_ = rng.integers(len(cids), size=len(cids)); sub = [x for j in pick_ for x in by[cids[j]]]
        out.append([f(sub) for f in fns.values()])
    return {k: [round(float(x), 5) for x in np.nanpercentile(np.array(out, float)[:, i], [2.5, 97.5])] for i, k in enumerate(fns)}


res['ranking']['ci95'] = boot_pl({
    'min_D_fixed_order_fraction': lambda s: np.mean([x['min_D_fixed_order'] for x in s]),
    'min_D_any_tied_min_S_fraction': lambda s: np.mean([x['min_D_any_tied'] for x in s]),
    'mean_kendall_tau_b_eligible': lambda s: np.nanmean([x['kendall_tau_b'] for x in s]),
    'mean_kendall_tau_b_generated': lambda s: np.nanmean([x['kendall_tau_b_generated'] for x in s]),
    'mean_regret_full_vs_oracle': lambda s: np.nanmean([x['regret'] for x in s])})

# sight-path validation at the 200 postures (rendered V is light independent; G1 rows used)
post = [r for r in rows if r['light'] == 'G1']
occl = np.array([r['V'] < V_MIN for r in post]); pm = np.array([r['O_mesh_hits'] > 0 for r in post])
res['sight_mesh_4rays'] = dict(n_postures=len(post), occluded=int(occl.sum()), visible=int((~occl).sum()),
                               TP=int((occl & pm).sum()), FP=int((~occl & pm).sum()), FN=int((occl & ~pm).sum()), TN=int((~occl & ~pm).sum()))
res['sight_obstructed_observations'] = int(sum(r['O_mesh_hits'] > 0 for r in rows))
res['spearman_O_S'] = round(float(spearmanr([r['O_mesh_hits'] for r in rows], [r['S'] for r in rows]).statistic), 4)

# illumination-dependent feasibility of the eligible configurations (Fig. 4(d))
conf = {}
for r in rows:
    if r['eligible']:
        conf.setdefault((r['case'], r['b']), {})[r['light']] = ok(r)
both = sum(v['G1'] and v['S1'] for v in conf.values()); g_only = sum(v['G1'] and not v['S1'] for v in conf.values())
s_only = sum(v['S1'] and not v['G1'] for v in conf.values()); neither = len(conf) - both - g_only - s_only
changed = len({c for (c, b), v in conf.items() if v['G1'] != v['S1']})
res['feasibility'] = dict(eligible_configurations=len(conf), both=both, G1_only=g_only, S1_only=s_only, neither=neither,
                          placements_feasible_set_changes=changed,
                          median_feasible_fraction={L: float(np.median([x['frac_feasible'] for x in pl if x['light'] == L])) for L in LIGHTS},
                          combos_without_feasible=[f"{x['case']}/{x['light']}" for x in pl if x['n_feasible'] == 0])

(out_dir / 'exp4_mesh_selection.json').write_text(json.dumps(res, indent=2, default=float) + '\n')
for L in LIGHTS:
    d = res['per_light'][L]
    print(L, 'success', d['success'], 'random', d['random_branch_expected_success'])
    print('   mean D', d['mean_D_measurable'])
for c in res['mcnemar_holm']:
    print(f"  {c['contrast']:15} {c['light']}: +{c['gains']}/-{c['losses']}  p_holm={c['p_holm']:.6f}")
print('prediction (generated):', {k: res['prediction_generated'][k] for k in ('TP', 'FP', 'FN', 'TN', 'recall', 'precision', 'roc_auc', 'spearman_S_D')})
print('ranking:', res['ranking']); print('sight:', res['sight_mesh_4rays'], 'rho(O,S)=', res['spearman_O_S'])
print('feasibility:', res['feasibility'])
print('wrote', P.rel(out_dir / 'exp4_mesh_selection.json'))
