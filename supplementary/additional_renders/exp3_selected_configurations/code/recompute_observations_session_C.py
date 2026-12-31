# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: recompute_observations.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""Recompute V, D, tau, overlap from the SAVED raw arrays (RGB + target masks + external robot pixel counts) with the
original combine() logic (copied verbatim below: E3 c5_exp3_run.py for session C, E4 c5_render.py for h004), compare
with the values the render session computed in memory, and write observations.csv (one row per unique key).
Also writes the h004 A/B/C table and hidden-reference luminance diagnostics. Numpy only (+PIL for QA images).
"""
import csv, json, sys, hashlib
from pathlib import Path
import numpy as np
W = Path(sys.argv[1]); RES = W / 'results'; RES.mkdir(exist_ok=True)
DARKEN_FLOOR = 0.03; MIN_OVERLAP_PX = 500; MIN_ROBOT_PX = 200


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lum(rgb):  # identical in both engines
    x = np.asarray(rgb, np.float32)[:, :, :3] / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)


# ---------------- E3 combine (c5_exp3_run.py, verbatim body)
def combine_e3(m0, y0, y0s, ext_hid, hseg, m1, y1, y1s, ext_vis, vseg):
    seg_ok = hseg and vseg
    overlap = (m0 & m1) if (m0 is not None and m1 is not None) else None
    opx = int(overlap.sum()) if overlap is not None else 0
    gchange = float(np.mean(np.abs(y1 - y0)))
    status = 'ok'
    if not seg_ok:
        status = 'bad_segmentation'
    elif ext_hid is None or ext_vis is None:
        status = 'no_external'
    elif ext_vis < MIN_ROBOT_PX:
        status = 'robot_not_in_external_view'
    elif ext_hid > 0:
        status = 'stale_or_toggle_failed'
    elif opx < MIN_OVERLAP_PX:
        status = 'insufficient_overlap'
    elif m1 is not None and int(m1.sum()) > MIN_OVERLAP_PX and opx < 0.8 * int(m1.sum()):
        status = 'stale_target_mismatch'
    valid = status == 'ok'
    V = float(opx / m0.sum()) if (m0 is not None and m0.any()) else None
    res = {'measurable': valid, 'status': status, 'V': V, 'overlap_px': opx, 'measured_area_frac': V,
           'm0_px': int(m0.sum()) if m0 is not None else None, 'm1_px': int(m1.sum()) if m1 is not None else None,
           'ext_robot_vis': ext_vis, 'ext_robot_hid': ext_hid, 'global_change': gchange}
    if valid:
        noise = float(np.percentile(np.maximum(np.max(np.abs(y0s - y0), 0), np.max(np.abs(y1s - y1), 0))[overlap], 99))
        tau = max(DARKEN_FLOOR, 3.0 * noise); diff = y0 - y1
        res.update({'noise_p99': noise, 'tau': tau, 'darkening': float((overlap & (diff > tau)).sum() / opx),
                    'mean_luminance_drop': float(np.mean(diff[overlap]))})
    else:
        res.update({'noise_p99': None, 'tau': None, 'darkening': None, 'mean_luminance_drop': None})
    return res


# ---------------- E4 combine (c5_render.py, verbatim body)
def combine_e4(m0, y0, y0s, eh, hs, m1, y1, y1s, ev, vs):
    seg_ok = hs and vs; ov = (m0 & m1) if (m0 is not None and m1 is not None) else None; opx = int(ov.sum()) if ov is not None else 0
    st = 'ok'
    if not seg_ok:
        st = 'bad_seg'
    elif ev is None or ev < MIN_ROBOT_PX:
        st = 'robot_not_in_ext'
    elif eh != 0:
        st = 'stale_toggle'
    elif opx < MIN_OVERLAP_PX:
        st = 'insufficient_overlap'
    elif m1 is not None and int(m1.sum()) > MIN_OVERLAP_PX and opx < 0.8 * int(m1.sum()):
        st = 'stale_target_mismatch'
    V = float(opx / m0.sum()) if (m0 is not None and m0.any()) else None
    res = {'measurable': st == 'ok', 'status': st, 'V': V, 'overlap_px': opx, 'm1_px': int(m1.sum()) if m1 is not None else None}
    if st == 'ok':
        noise = float(np.percentile(np.maximum(np.max(np.abs(y0s - y0), 0), np.max(np.abs(y1s - y1), 0))[ov], 99)); tau = max(DARKEN_FLOOR, 3 * noise)
        res.update({'tau': tau, 'darkening': float((ov & ((y0 - y1) > tau)).sum() / opx), 'noise_p99': noise})
    else:
        res.update({'tau': None, 'darkening': None})
    return res


def load_state(p):
    z = np.load(p)
    tm = z['target_mask']; pres = z['target_mask_present']; ext = z['ext_robot_px']; rgb = z['rgb']
    ys = np.stack([lum(r) for r in rgb])
    assert np.array_equal(ys, z['Y_reps']), 'Y_reps != lum(rgb)'
    m = tm[0] if pres[0] else None
    e = None if ext[0] < 0 else int(ext[0])
    seg_ok = bool(pres.all() and (ext >= 0).all())
    return m, ys.mean(0), ys, e, seg_ok, rgb, tm, ext


def cmp_vals(a, b):
    bad = []
    for k in ('status', 'measurable', 'V', 'overlap_px', 'm1_px', 'tau', 'darkening'):
        x, y = a.get(k), b.get(k)
        if isinstance(x, float) or isinstance(y, float):
            if (x is None) != (y is None) or (x is not None and abs(x - y) > 1e-12):
                bad.append((k, x, y))
        elif x != y:
            bad.append((k, x, y))
    return bad


rows = []; checks = []; diag = {}
# ================================================================ h004 light direction
g6 = json.loads((W / 'raw/todo6/groups/h004_X1/group.json').read_text())
hp = W / g6['hidden']['data']['file']; assert sha(hp) == g6['hidden']['data']['sha256']
m0, y0, y0s, eh, hs, hrgb, htm, hext = load_state(hp)
yt = y0[m0]
diag['todo6_hidden_reference_luminance'] = {'m0_px': int(m0.sum()), 'mean_Y_linear_on_M0': float(yt.mean()), 'median': float(np.median(yt)),
                                            'p5': float(np.percentile(yt, 5)), 'p95': float(np.percentile(yt, 95)),
                                            'frac_M0_Y0_le_0.03': float((yt <= 0.03).mean()), 'frac_M0_rgb_saturated_255': float((hrgb[0][m0] >= 255).any(-1).mean()),
                                            'frac_M0_rgb_all_zero': float((hrgb[0][m0] == 0).all(-1).mean()),
                                            'note': 'X1 el=5 deg: top-face irradiance ~ sin(5)/sin(30) = 0.174 of G1 for a Lambertian face; recorded as measured, light not changed'}
abc = []
for b in g6['branches']:
    v = g6['visible'][f'br{b}']; vp = W / v['data']['file']; assert sha(vp) == v['data']['sha256']
    m1, y1, y1s, ev, vs, vrgb, vtm, vext = load_state(vp)
    r = combine_e4(m0, y0, y0s, eh, hs, m1, y1, y1s, ev, vs); r['m0_px'] = int(m0.sum())
    sess = g6['combine'][f'br{b}']; bad = cmp_vals(r, sess)
    checks.append({'key': f'h004/X1/br{b}', 'recomputed_equals_session': not bad, 'diffs': bad})
    ps = v['pose']; fin = sess['final']
    status = r['status'] if fin != 'TECH_FAILURE' else 'TECH_FAILURE'
    rows.append({'case_id': 'h004', 'condition': 'X1', 'branch_index': b, 'status': status, 'measurable': r['measurable'] and fin != 'TECH_FAILURE',
                 'V': r['V'], 'darkening': r['darkening'], 'tau': r['tau'], 'overlap_px': r['overlap_px'], 'm0_px': r['m0_px'], 'm1_px': r['m1_px'],
                 'pose_ok': ps['pose_ok'], 'light_ok': g6['light_check']['light_ok'], 'session_id': g6['session_id'],
                 'provenance': 'NEW_CAPTURE (UR5 TODO 6, h004 X1 geometry-based example; E4 c5_render.py engine, c5_target_override.usda)',
                 'visible_file': v['data']['file'], 'hidden_file': g6['hidden']['data']['file'], 'visible_sha256': v['data']['sha256'], 'hidden_sha256': g6['hidden']['data']['sha256'],
                 '_ext_vis': ev, '_ext_hid': eh, '_jerr': ps['max_joint_err_rad'], '_cam_mm': ps['camera_err_position_m'] * 1e3, '_cam_deg': ps['camera_err_rotation_deg'],
                 '_noise_p99': r.get('noise_p99'), '_role': {2: 'A', 0: 'B', 3: 'C'}[b]})
    ov = m0 & m1; yv = y0[ov]
    abc.append({'role': {2: 'A', 0: 'B', 3: 'C'}[b], 'branch_index': b, 'V': r['V'], 'D': r['darkening'], 'tau': r['tau'], 'overlap_px': r['overlap_px'],
                'm0_px': int(m0.sum()), 'm1_px': r['m1_px'], 'frac_overlap_Y0_le_tau': float((yv <= r['tau']).mean()) if r['tau'] else None,
                'mean_luminance_drop_on_R': float((y0 - y1)[ov].mean())})
# ================================================================ session C keys
ck = json.loads((W / 'raw/todo7/todo7_results.json').read_text())
keys = json.loads((W / 'search/keys_34.json').read_text())
for k in keys:
    key = f'{k["case_id"]}/{k["condition"]}/br{k["branch_index"]}'; rec = ck['records'].get(key)
    if rec is None:
        rows.append({'case_id': k['case_id'], 'condition': k['condition'], 'branch_index': k['branch_index'], 'status': 'NOT_RUN', 'measurable': False}); continue
    if rec['final'] == 'TECH_FAILURE' and 'visible_file' not in rec:
        rows.append({'case_id': k['case_id'], 'condition': k['condition'], 'branch_index': k['branch_index'], 'status': 'TECH_FAILURE', 'measurable': False,
                     'session_id': rec.get('session_id'), 'provenance': 'TECH_FAILURE: ' + str(rec.get('cause'))}); continue
    gj = json.loads((W / 'raw/todo7/groups' / rec['group'] / 'group.json').read_text())
    hp = W / rec['hidden_file']; vp = W / rec['visible_file']
    assert sha(hp) == rec['hidden_sha256'] and sha(vp) == rec['visible_sha256']
    m0, y0, y0s, eh, hs, *_ = load_state(hp); m1, y1, y1s, ev, vs, *_ = load_state(vp)
    r = combine_e3(m0, y0, y0s, eh, hs, m1, y1, y1s, ev, vs)
    bad = cmp_vals(r, rec); checks.append({'key': key, 'recomputed_equals_session': not bad, 'diffs': bad})
    status = r['status'] if rec['final'] != 'TECH_FAILURE' else 'TECH_FAILURE'
    rows.append({'case_id': k['case_id'], 'condition': k['condition'], 'branch_index': k['branch_index'], 'status': status,
                 'measurable': bool(r['measurable'] and rec['final'] != 'TECH_FAILURE'), 'V': r['V'], 'darkening': r['darkening'], 'tau': r['tau'],
                 'overlap_px': r['overlap_px'], 'm0_px': r['m0_px'], 'm1_px': r['m1_px'], 'pose_ok': rec['pose_ok'], 'light_ok': rec['light_ok'],
                 'session_id': rec['session_id'], 'provenance': rec['provenance'] + ('' if rec['final'] != 'TECH_FAILURE' else ' ; TECH_FAILURE: ' + str(rec['cause'])),
                 'visible_file': rec['visible_file'], 'hidden_file': rec['hidden_file'], 'visible_sha256': rec['visible_sha256'], 'hidden_sha256': rec['hidden_sha256'],
                 '_ext_vis': ev, '_ext_hid': eh, '_jerr': rec['max_joint_err_rad'], '_cam_mm': rec['camera_err_position_m'] * 1e3, '_cam_deg': rec['camera_err_rotation_deg'],
                 '_noise_p99': r.get('noise_p99'), '_role': '', '_light_items': rec.get('light_items')})
COLS = ['case_id', 'condition', 'branch_index', 'status', 'measurable', 'V', 'darkening', 'tau', 'overlap_px', 'm0_px', 'm1_px', 'pose_ok', 'light_ok',
        'session_id', 'provenance', 'visible_file', 'hidden_file', 'visible_sha256', 'hidden_sha256']
with open(RES / 'observations.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction='ignore'); w.writeheader()
    for r in rows:
        w.writerow({c: ('' if r.get(c) is None else r.get(c)) for c in COLS})
XC = ['_ext_vis', '_ext_hid', '_jerr', '_cam_mm', '_cam_deg', '_noise_p99', '_role']
with open(RES / 'observations_qc_extra.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['case_id', 'condition', 'branch_index', 'ext_robot_px_visible', 'ext_robot_px_hidden', 'max_joint_err_rad', 'camera_err_mm', 'camera_err_deg', 'noise_p99', 'todo6_role'])
    for r in rows:
        w.writerow([r['case_id'], r['condition'], r['branch_index'], *[r.get(c, '') for c in XC]])
(RES / 'recompute_check.json').write_text(json.dumps({'n_keys': len(rows), 'n_checked': len(checks), 'n_identical': sum(c['recomputed_equals_session'] for c in checks),
                                                      'checks': checks, 'diagnostics': diag, 'todo6_ABC': abc}, indent=1, default=str) + '\n')
with open(RES / 'todo6_h004_X1_ABC.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(abc[0].keys())); w.writeheader(); [w.writerow(a) for a in sorted(abc, key=lambda a: a['role'])]
from collections import Counter
print('rows', len(rows), Counter(r['status'] for r in rows), '| recompute identical', sum(c['recomputed_equals_session'] for c in checks), '/', len(checks))
print(json.dumps(diag, indent=1)); print(json.dumps(abc, indent=1))
