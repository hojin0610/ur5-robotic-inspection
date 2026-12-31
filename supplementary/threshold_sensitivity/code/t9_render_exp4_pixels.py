# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: t9_render_exp4_pixels.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""T9 (+T15 control variants, +render-stage timing for T20/T21): re-render Exp4 observations in
Isaac Sim and SAVE the pixels. NOT EXECUTED (prepared on a PC without Isaac Sim; storage/resume
logic in t9_store.py was tested beforehand with synthetic arrays).

Pipeline = inspection_exp4geom_20261105/code/c5_render.py, unchanged in substance: stage
c5_target_override.usda, RealTimePathTracing, 256 subframes (4 x 64), 2 repeats, exposure 0.02 s / f5,
wrist 512x512, external 480x360, per placement-light one no-robot (hidden) render shared by 8 branches,
per branch: set joints, settle 30+6+6 updates, one discarded capture, then `repeats` captures.

Saved per placement-light (t9_store.py): <case>_<light>.npz
  hid_rgb (R,512,512,3) uint8, m0 bool, ext_hid int, hid_seg_ok bool,
  b<i>_rgb (R,512,512,3) uint8, b<i>_m1 bool, b<i>_ext int, b<i>_seg_ok bool    i = 0..7
and <case>_<light>.json: per-branch recomputed V, D, tau, noise_p99, status, the stored values from
c5_finalval2_render.json, and timings.

Timings (ms, perf_counter_ns; render calls block until frames are produced and annotator.get_data()
copies them to the host, so wall clock includes GPU work):
  per placement   placement_move_warm_ms      (stored in the first light's json of that placement)
  per placement-light  light_set_warm_ms, hidden_ms, hidden_lum_ms, save_npz_ms, write_json_ms
  per branch      pose_settle_ms, visible_capture_ms, image_eval_ms (luminance + V/D)
  A_optical (main.tex Eq. speedup) uses t_rendering = light_set_warm + sum(pose_settle + visible_capture)
  + hidden, and t_image = hidden_lum + sum(image_eval); save_npz/write_json are NOT part of either.
  first_in_session marks the first unit of every process start (shader/cache warm-up), to be excluded.

Resume: rerun the same command; DONE units are skipped, everything else is redone (t9_store.py).

Run on the Isaac Sim workstation:
  export C5_ROOT=<home>/Downloads
  # 1) pilot (V/D reproduction + timers + storage) -- must pass before 2)
  $ISAAC_SIM/python.sh t9_render_exp4_pixels.py --cases h023 --conds S1 --tag t9_pilot_h023
  # 2) full T9: 25 placements x {G1,S1} = 50 units = 400 visible + 50 hidden renders
  $ISAAC_SIM/python.sh t9_render_exp4_pixels.py --tag t9_full
  # 3) T15 control variants (base condition = the h020/h022 units of t9_full, not re-rendered)
  $ISAAC_SIM/python.sh t9_render_exp4_pixels.py --cases h020,h022 --light-angle 0.0 --tag t15_angle0
  $ISAAC_SIM/python.sh t9_render_exp4_pixels.py --cases h020,h022 --direct-only     --tag t15_direct
  $ISAAC_SIM/python.sh t9_render_exp4_pixels.py --cases h020,h022 --repeats 6       --tag t15_rep6
  # summary only (no Isaac needed):
  python t9_render_exp4_pixels.py --tag t9_full --collect-only
"""
import argparse
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c5common as C  # noqa: E402  (numpy, scipy; no Isaac, no pxr)
import t9_store as ST  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--cases', default='', help='comma list of case ids (default: all 25)')
ap.add_argument('--conds', default='G1,S1')
ap.add_argument('--budget', type=int, default=256)
ap.add_argument('--repeats', type=int, default=2)
ap.add_argument('--light-angle', type=float, default=None, help='override /ur5/DistantLight inputs:angle (scene value 1 deg)')
ap.add_argument('--direct-only', action='store_true', help='maxBounces=0, indirect diffuse off (toggle not validated)')
ap.add_argument('--stage', default=str(C.EXP4 / 'scene' / 'c5_target_override.usda'))
ap.add_argument('--max-crashes', type=int, default=2)
ap.add_argument('--tag', required=True)
ap.add_argument('--collect-only', action='store_true')
a = ap.parse_args()

RUN = C.OUT_ROOT / 'isaac' / a.tag
cases_all = C.read_json(C.E4_CASES)['cases']
cases = [c for c in cases_all if not a.cases or c['case_id'] in a.cases.split(',')]
conds = a.conds.split(',')
NB = {c['case_id']: len(c['branches']) for c in cases_all}
variant = a.light_angle is not None or a.direct_only or a.repeats != 2 or a.budget != 256
if variant and not a.cases:
    raise SystemExit('variant settings (light angle, direct-only, repeats, budget) need an explicit --cases list')


def collect():
    import numpy as np
    units = ST.completed_units(RUN)
    recs = [r for _, _, d in units for r in d['records']]
    ok = [r for r in recs if r['status'] == 'ok' and r.get('stored_D') is not None and r.get('darkening') is not None]
    first = {(c, l) for c, l, d in units if d.get('first_in_session')}
    br = [r for c, l, d in units if (c, l) not in first for r in d['records']]
    unit_rows = [d['timing'] for c, l, d in units if (c, l) not in first]
    crashes = (RUN / 'crashes.jsonl').read_text(encoding='utf8').splitlines() if (RUN / 'crashes.jsonl').is_file() else []
    expected = {(c['case_id'], L) for c in cases for L in conds}
    have = {(c, l) for c, l, _ in units}
    summary = {
        'run': str(RUN), 'units_done': len(units), 'units_expected_for_args': len(expected), 'units_missing': sorted(map(list, expected - have)),
        'crash_log_lines': len(crashes), 'n_records': len(recs),
        'status_equal_stored': sum(r['status'] == r.get('stored_status') for r in recs),
        'absdiff_D_vs_stored': C.summarise([abs(r['darkening'] - r['stored_D']) for r in ok]),
        'absdiff_V_vs_stored': C.summarise([abs(r['V'] - r['stored_V']) for r in recs if r.get('V') is not None and r.get('stored_V') is not None]),
        'timing_excluding_first_in_session': {
            'per_branch': {k: C.summarise([r['timing'][k] for r in br]) for k in ('pose_settle_ms', 'visible_capture_ms', 'image_eval_ms')},
            'per_unit': {k: C.summarise([u[k] for u in unit_rows if u.get(k) is not None]) for k in
                         ('light_set_warm_ms', 'hidden_ms', 'hidden_lum_ms', 'save_npz_ms', 'write_json_ms', 'placement_move_warm_ms',
                          't_rendering_ms', 't_image_ms')},
        },
        'sessions': C.read_jsonl(RUN / 'sessions.jsonl'),
    }
    C.write_json(RUN / 'summary.json', summary)
    print({k: summary[k] for k in ('units_done', 'units_expected_for_args', 'crash_log_lines', 'n_records', 'status_equal_stored')})
    return summary


if a.collect_only:
    collect(); sys.exit(0)

cfg = {'budget': a.budget, 'repeats': a.repeats, 'light_angle': a.light_angle, 'direct_only': a.direct_only,
       'stage': str(a.stage), 'stage_sha256': C.sha256(Path(a.stage))}
ST.check_config(RUN, cfg)
session = time.strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:6]
skip, crash_counts = ST.crash_bookkeeping(RUN, lambda cid: NB[cid], session, a.max_crashes)

from isaacsim import SimulationApp  # noqa: E402
kit = SimulationApp({'headless': True})
import numpy as np  # noqa: E402
import isaac_c5_session as S  # noqa: E402  (imports pxr; after SimulationApp)

stored = {(r['case_id'], r['condition'], r['branch_index']): r for r in C.read_json(C.E4_RENDER)['results']}
sess = S.Session(kit, a.stage, render=True, budget=a.budget, repeats=a.repeats, light_angle=a.light_angle, direct_only=a.direct_only)
try:
    isaac_version = (Path(_os.environ.get('ISAAC_PATH', '.')) / 'VERSION').read_text().strip()
except Exception:
    isaac_version = None
C.append_jsonl(RUN / 'sessions.jsonl', {'session': session, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'args': vars(a), 'config': cfg,
                                        'host': C.host_info(), 'isaac_version': isaac_version, 'settings_mismatches': sess.mismatches,
                                        'skipped_after_crashes': sorted(map(list, skip)), 'crash_counts': {f'{k[0]}_{k[1]}': v for k, v in crash_counts.items()}})
if sess.mismatches:
    print('[t9] WARNING renderer settings not applied:', sess.mismatches, flush=True)

ms = lambda t0: (time.perf_counter_ns() - t0) / 1e6  # noqa: E731
first = True
try:
    for c in cases:
        cid = c['case_id']
        todo = [L for L in conds if not ST.is_done(RUN, cid, L, NB[cid]) and (cid, L) not in skip]
        if not todo:
            continue
        t0 = time.perf_counter_ns(); sess.move(c['target_xy'][0], c['target_xy'][1], c['target_z'], c['target_yaw_deg']); sess.settle(8); sess.warm()
        move_ms = ms(t0)
        for li, L in enumerate(todo):
            ST.begin_attempt(RUN, cid, L, session)
            t0 = time.perf_counter_ns(); sess.setlights(c['conditions'][L]['lights']); sess.settle(10); sess.warm(); light_ms = ms(t0)
            vis, btime = {}, {}
            for bi, br in enumerate(c['branches']):
                t0 = time.perf_counter_ns(); sess.set_q(np.asarray(br['q_rad'], float)); sess.settle(6); pose_ms = ms(t0)
                t0 = time.perf_counter_ns(); _ = sess.cap(); caps = [sess.cap() for _ in range(a.repeats)]; cap_ms = ms(t0)
                vis[bi] = (caps[0][1], np.stack([x[0] for x in caps]), caps[0][2], all(x[3] for x in caps))
                btime[bi] = {'pose_settle_ms': pose_ms, 'visible_capture_ms': cap_ms}
            t0 = time.perf_counter_ns(); m0, h_rgb, eh, hs = sess.render_hid(); hid_ms = ms(t0)
            t0 = time.perf_counter_ns(); y0s = np.stack([S.lum(x) for x in h_rgb]); hid_lum_ms = ms(t0)
            arrays = {'hid_rgb': h_rgb, 'm0': m0, 'ext_hid': np.int64(eh if eh is not None else -1), 'hid_seg_ok': np.bool_(hs)}
            records = []
            for bi, (m1, rgb, ev, vs) in vis.items():
                t0 = time.perf_counter_ns(); r = S.combine(m0, y0s, eh, hs, m1, np.stack([S.lum(x) for x in rgb]), ev, vs); btime[bi]['image_eval_ms'] = ms(t0)
                s0 = stored.get((cid, L, bi), {})
                r.update(case_id=cid, condition=L, branch_index=bi, stored_status=s0.get('status'), stored_V=s0.get('V'),
                         stored_D=s0.get('darkening'), stored_tau=s0.get('tau'), timing=btime[bi])
                records.append(r)
                arrays.update({f'b{bi}_rgb': rgb, f'b{bi}_m1': m1, f'b{bi}_ext': np.int64(ev if ev is not None else -1), f'b{bi}_seg_ok': np.bool_(vs)})
            t_render = light_ms + sum(b['pose_settle_ms'] + b['visible_capture_ms'] for b in btime.values()) + hid_ms
            t_image = hid_lum_ms + sum(b['image_eval_ms'] for b in btime.values())
            timing = {'placement_move_warm_ms': move_ms if li == 0 else None, 'light_set_warm_ms': light_ms, 'hidden_ms': hid_ms,
                      'hidden_lum_ms': hid_lum_ms, 't_rendering_ms': t_render, 't_image_ms': t_image}
            payload = {'case_id': cid, 'condition': L, 'n_branches': len(records), 'session': session, 'first_in_session': first,
                       'config': cfg, 'records': records, 'timing': timing}
            io = ST.save_unit(RUN, cid, L, arrays, payload)
            ST.add_io_timing(RUN, cid, L, io)   # json-only atomic rewrite; npz and its hash unchanged
            ST.end_attempt(RUN)
            first = False
            print(f'[t9] {cid} {L}: ' + ' '.join(f"b{r['branch_index']}={r['darkening']}" for r in records), flush=True)
finally:
    try:
        collect()
    except Exception as e:  # summary failure must not hide the render results
        print('[t9] collect failed:', e, flush=True)
    try:
        kit.close()
    except Exception:
        pass
