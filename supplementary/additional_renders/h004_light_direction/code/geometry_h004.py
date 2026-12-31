# --------------------------------------------------------------------------------------------------
# Supplementary analysis script, archived version (original file: todo6_geometry.py).
# It operates on the complete research archive (raw renders / pixel arrays), which is NOT part of this
# package because of its size; the derived data it produced are in ../data/. Workstation paths were
# replaced by UR5I_ARCHIVE (root of the research archive) and ISAAC_PATH (Isaac Sim install).
# Numerical logic unchanged.
# --------------------------------------------------------------------------------------------------
import os as _os  # noqa: E402
ARCHIVE = _os.environ.get('UR5I_ARCHIVE', 'UR5I_ARCHIVE-not-set')  # noqa: E402
"""h004 light-direction geometry + cached-geometry validation (CPU only, no Kit/GPU).
 A. build the cached mesh (pxr, offline) -> results/geometry/ur5_mesh_cache.npz (+ triangle counts / mesh paths)
 B. validate FK (25x8 stored link origins, camera pose), S (25x8x2 stored shadow_mesh_ratio), O (T4 sight mesh_4 hits),
    AABB-prefilter == brute force for every tested segment
 C. h004, X1 = one distant light az=325.0 (label, unmodified), el=5.0, I=5000; 8 eligible branches from
    finalval2_geom.json, oriented_top_corners_world as stored. O / S counts vs expected, Shadow / Full selection.
    Expected values are only COMPARED, never written over the computed ones.
Run: kit python3 with omni.usd.libs + pip_prebundle on PYTHONPATH (see run line in REPORT).
"""
import json, sys, time, hashlib
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
W = Path(sys.argv[1]); OUT = W / 'results/geometry'; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(W / 'code'))
import ur5_cached_geom as UG
E4G = UG.E4G
T4 = Path(ARCHIVE + '/remaining_experiments_20261203/T4_GEOMETRY_VALIDATION/t4_scores.json')
cases = {c['case_id']: c for c in json.loads((E4G / 'results/finalval2_cases.json').read_text())['cases']}
geo = json.loads((E4G / 'results/finalval2_geom.json').read_text())
fkst = {c['case_id']: c for c in json.loads((E4G / 'results/finalval2_fk.json').read_text())['cases']}
X1 = {'type': 'distant', 'az': 325.0, 'el': 5.0, 'intensity': 5000.0}
X1_EXPECTED_EMISSION = np.array([0.8160349430, 0.5713937769, -0.0871557427])
EXP_O = [0, 3, 3, 0, 3, 0, 0, 3]; EXP_S = [44, 51, 0, 0, 50, 0, 44, 0]; EXP_SHADOW = 2; EXP_FULL = 3


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def quat_xyzw(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def rot_err_deg(qa, qb):
    from scipy.spatial.transform import Rotation
    return float((Rotation.from_quat(qa).inv() * Rotation.from_quat(qb)).magnitude() * 180 / np.pi)


def eligible(cid):
    br = geo[cid]['branches']
    return [bool(br[str(b)]['collision_free'] and br[str(b)]['pose_ok'] and br[str(b)]['target_overlap_shapes'] == 0) for b in range(len(br))]


t0 = time.perf_counter(); cache = UG.build_cache(); t_build = time.perf_counter() - t0
UG.save_cache(cache, OUT / 'ur5_mesh_cache.npz')
ev = UG.Evaluator(cache)
log = {'stage': str(UG.GEOM_STAGE), 'stage_sha256': sha(UG.GEOM_STAGE), 'cache_build_s_untimed_reference': t_build,
       'n_tris_total': ev.n_tris(), 'n_tris_per_link': {l: int(len(t)) for l, t in zip(UG.LINKS, ev.tl)},
       'mesh_paths': [str(p) for p in cache['mesh_paths']], 'R_parent': cache['R_parent'].tolist(),
       'R_parent_stored_finalval2_geom': geo['_R_parent'], 'R_parent_maxdiff': float(np.abs(cache['R_parent'] - np.array(geo['_R_parent'])).max()),
       'cache_npz_sha256': sha(OUT / 'ur5_mesh_cache.npz')}
print('tris', log['n_tris_total'], log['n_tris_per_link'], 'Rp diff', log['R_parent_maxdiff'], flush=True)

# ------------------------------------------------------------------ B. validation over all 25 x 8 (x G1,S1)
t4 = {(r['case'], r['branch']): r for r in json.loads(T4.read_text())['records']}
fk_err = []; cam_pe = []; cam_re = []; s_rows = []; o_rows = []; nseg = 0; aabb_mismatch = []
for cid, c in cases.items():
    corners = geo[cid]['oriented_top_corners_world']; grid = UG.grid_pts(corners)
    for b in c['branches']:
        bi = int(b['branch'][1:]); q = np.array(b['q_rad'], float)
        Wl, camW = ev.fk(q); T = ev.transform(Wl)
        org = np.array([w[:3, 3] for w in Wl]); fk_err.append(float(np.abs(org - np.array(fkst[cid]['branch_link_origins'][str(bi)])).max()))
        cam = camW[:3, 3]; cp = c['camera_pose_world']
        cam_pe.append(float(np.linalg.norm(cam - np.array(cp['position_m']))))
        R = camW[:3, :3] / np.linalg.norm(camW[:3, :3], axis=0); cam_re.append(rot_err_deg(quat_xyzw(R), cp['rotation_xyzw']))
        on, oh = ev.O(cam, corners, T)
        for k, cn in enumerate(corners):
            nseg += 1
            if (oh[k] >= 0) != ev.brute(cam, np.asarray(cn, float), T, ev.sight_links):
                aabb_mismatch.append(('O', cid, bi, k))
        t4r = t4.get((cid, bi))
        o_rows.append({'case_id': cid, 'branch': bi, 'O_hits': on, 'O_first_link_per_corner': [UG.LINKS[h] if h >= 0 else None for h in oh],
                       'T4_mesh_4_hits': None if t4r is None else t4r['sight']['mesh_4_hits'],
                       'match_T4': None if t4r is None else bool(t4r['sight']['mesh_4_hits'] == on)})
        for cond in ('G1', 'S1'):
            lt = c['conditions'][cond]['lights'][0]; em = UG.emission(lt['az'], lt['el'], cache['R_parent'])
            sn, sh = ev.S(grid, em, T)
            for k, p in enumerate(grid):
                nseg += 1
                if (sh[k] >= 0) != ev.brute(p - UG.FAR * em, p, T, ev.all_links):
                    aabb_mismatch.append(('S', cid, bi, cond, k))
            stored = geo[cid]['branches'][str(bi)]['shadow_mesh_ratio'][cond]
            s_rows.append({'case_id': cid, 'branch': bi, 'condition': cond, 'S_hits': sn, 'S_ratio_4dp': round(sn / 81, 4), 'S_stored': stored,
                           'stored_hits_equiv': int(round(stored * 81)), 'delta_hits': sn - int(round(stored * 81)), 'match': bool(round(sn / 81, 4) == stored)})
    print('validated', cid, flush=True)
log['fk_validation'] = {'n_configs': len(fk_err), 'link_origin_max_abs_err_m_vs_finalval2_fk(PhysX)': max(fk_err),
                        'camera_pos_err_max_m_vs_case': max(cam_pe), 'camera_rot_err_max_deg_vs_case': max(cam_re)}
ns = sum(r['match'] for r in s_rows); no = sum(1 for r in o_rows if r['match_T4']); no_t = sum(1 for r in o_rows if r['match_T4'] is not None)
log['S_validation'] = {'n': len(s_rows), 'n_match_stored': ns, 'mismatches': [r for r in s_rows if not r['match']]}
log['O_validation_vs_T4_mesh_4'] = {'n_compared': no_t, 'n_match': no, 'mismatches': [r for r in o_rows if r['match_T4'] is False],
                                    'note': 'T4 used numpy target corners (G.top_corners) + PhysX-applied pose; here stored oriented_top_corners_world + FK of the stored joints'}
log['aabb_vs_bruteforce'] = {'n_segments': nseg, 'n_mismatch': len(aabb_mismatch), 'mismatches': aabb_mismatch}
print('FK', log['fk_validation'], '| S match', ns, '/', len(s_rows), '| O match T4', no, '/', no_t, '| AABB mismatches', len(aabb_mismatch), flush=True)

# ------------------------------------------------------------------ C. h004 X1
cid = 'h004'; c = cases[cid]; corners = geo[cid]['oriented_top_corners_world']; grid = UG.grid_pts(corners)
em = UG.emission(X1['az'], X1['el'], cache['R_parent'])
em_label_local = UG.az_el_to_dir(X1['az'], X1['el'])
elig = eligible(cid)
rows = []; Ocnt = []; Scnt = []; Scnt_G1 = []; Scnt_S1 = []
for b in c['branches']:
    bi = int(b['branch'][1:]); q = np.array(b['q_rad'], float); Wl, camW = ev.fk(q); T = ev.transform(Wl); cam = camW[:3, 3]
    on, oh = ev.O(cam, corners, T); sn, sh = ev.S(grid, em, T)
    sG1 = ev.S(grid, UG.emission(285.0, 30.0, cache['R_parent']), T)[0]
    l1 = c['conditions']['S1']['lights'][0]; sS1 = ev.S(grid, UG.emission(l1['az'], l1['el'], cache['R_parent']), T)[0]
    # boundary sensitivity (diagnostic only): re-test S with the emission tilted by +-0.05 deg about two axes
    pert = {}
    for name, ax in (('tilt_x', np.array([1.0, 0, 0])), ('tilt_z', np.array([0, 0, 1.0]))):
        for sgn in (+1, -1):
            from scipy.spatial.transform import Rotation
            e2 = Rotation.from_rotvec(sgn * np.radians(0.05) * ax).apply(em)
            pert[f'{name}{"+" if sgn > 0 else "-"}0.05deg'] = ev.S(grid, e2, T)[0]
    Ocnt.append(on); Scnt.append(sn); Scnt_G1.append(sG1); Scnt_S1.append(sS1)
    rows.append({'branch_index': bi, 'eligible': elig[bi], 'O_hits': on, 'O': on / 4, 'S_hits_X1': sn, 'S_X1': sn / 81,
                 'O_first_link_per_corner': [UG.LINKS[h] if h >= 0 else None for h in oh],
                 'S_blocking_links_X1': {UG.LINKS[i]: int(sum(1 for h in sh if h == i)) for i in range(7) if any(h == i for h in sh)},
                 'S_flags_X1_9x9_u_outer_v_inner': [int(h >= 0) for h in sh], 'S_hits_X1_boundary_tilts': pert,
                 'S_hits_G1_recomputed': sG1, 'S_hits_S1_recomputed': sS1,
                 'S_stored_G1': geo[cid]['branches'][str(bi)]['shadow_mesh_ratio']['G1'], 'S_stored_S1': geo[cid]['branches'][str(bi)]['shadow_mesh_ratio']['S1'],
                 'camera_world': cam.tolist(), 'q_rad': b['q_rad']})
sel = UG.select(elig, Ocnt, Scnt, len(rows))
todo6 = {'case_id': cid, 'condition': 'X1', 'light_label': X1, 'label_used_unmodified_no_plus90': True,
         'emission_local_az_el_to_dir': em_label_local.tolist(), 'R_parent': cache['R_parent'].tolist(),
         'emission_world_computed': em.tolist(), 'emission_world_expected_request': X1_EXPECTED_EMISSION.tolist(),
         'emission_angle_vs_expected_deg': float(np.degrees(np.arccos(np.clip(em @ X1_EXPECTED_EMISSION / np.linalg.norm(X1_EXPECTED_EMISSION), -1, 1)))),
         'oriented_top_corners_world': corners, 'grid': '9x9 bilinear on stored corners, u outer, v inner, FAR=5 m',
         'eligible': elig, 'n_eligible': int(sum(elig)), 'O_hits': Ocnt, 'S_hits_X1': Scnt,
         'expected_O_hits': EXP_O, 'expected_S_hits': EXP_S, 'O_match_expected': Ocnt == EXP_O, 'S_match_expected': Scnt == EXP_S,
         'selection_X1': sel, 'expected_selection': {'Shadow': EXP_SHADOW, 'Full': EXP_FULL},
         'selection_match_expected': bool(sel['Shadow'] == EXP_SHADOW and sel['Full'] == EXP_FULL),
         'render_plan_fixed_by_request': {'A': 2, 'B': 0, 'C': 3}, 'branches': rows,
         'stored_vs_recomputed_G1_S1_h004': {'G1_hits': Scnt_G1, 'S1_hits': Scnt_S1,
                                            'G1_stored_hits': [int(round(geo[cid]['branches'][str(b)]['shadow_mesh_ratio']['G1'] * 81)) for b in range(8)],
                                            'S1_stored_hits': [int(round(geo[cid]['branches'][str(b)]['shadow_mesh_ratio']['S1'] * 81)) for b in range(8)]}}
print('X1 emission', np.round(em, 10).tolist(), 'angle vs expected', todo6['emission_angle_vs_expected_deg'])
print('eligible', elig); print('O', Ocnt, 'expected', EXP_O, Ocnt == EXP_O); print('S', Scnt, 'expected', EXP_S, Scnt == EXP_S)
print('selection', sel, 'expected Shadow 2 / Full 3 ->', todo6['selection_match_expected'])
for r in rows:
    print(' br%d O=%d S=%d tilts=%s links=%s' % (r['branch_index'], r['O_hits'], r['S_hits_X1'], r['S_hits_X1_boundary_tilts'], r['S_blocking_links_X1']))
(OUT / 'todo6_h004_X1_geometry.json').write_text(json.dumps(todo6, indent=1) + '\n')
(OUT / 'geometry_validation.json').write_text(json.dumps({**log, 'S_rows': s_rows, 'O_rows': o_rows}, indent=1, default=str) + '\n')
import csv
with open(OUT / 'todo6_h004_X1_geometry.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['case_id', 'condition', 'branch_index', 'eligible', 'O_hits', 'O', 'S_hits', 'S', 'expected_O_hits', 'expected_S_hits', 'role'])
    role = {2: 'A (Shadow pick, request)', 0: 'B (request)', 3: 'C (Full pick, request)'}
    for r in rows:
        b = r['branch_index']; w.writerow([cid, 'X1', b, r['eligible'], r['O_hits'], r['O'], r['S_hits_X1'], round(r['S_X1'], 6), EXP_O[b], EXP_S[b], role.get(b, '')])
