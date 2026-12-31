# --------------------------------------------------------------------------------------------------
# Public reproduction-package copy of the archived experiment script `c5_exp1_darkening_fix.py`.
# Changes from the archived version (numerical logic unchanged):
#   * absolute workstation paths -> repository-relative paths (src/ur5_inspection/paths.py)
#   * inputs read from configs/ and data/; outputs written to outputs/<experiment>/
#     so that re-running never overwrites the archived files
# --------------------------------------------------------------------------------------------------
"""Exp1 C5 — STATIC darkening-denominator correction (no re-render).

Exp1's render code (run_exp1_standalone.py / c5_run_exp1.py, dark_ratio) divided the darkened-pixel count
by |M0| (m0_pixels), but eq (6) — and Exp3 (c5_exp3_run.py) / Exp4 (finalval2_render.py, c5_render.py) —
normalize by |R| = |M0 n M1| = common_pixels. For occluded branches (V<1) this DEFLATES D by a factor of V.
Both darkening_pixels and common_pixels are already stored, so the eq-(6) value D_R is recovered exactly
from the existing result.json with NO new render. Verdicts (shadow-free, inspection-valid) are unchanged.

Writes results/exp1_darkening_corrected_c5.json (both D|M0| as-stored and D_R=eq(6)).
"""
import json
from pathlib import Path

# --- repository bootstrap (added for the public package) ---
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
for _p in (_REPO / 'src', _REPO / 'src' / 'ur5_inspection'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from ur5_inspection import paths as P  # noqa: E402
# --- end bootstrap ---
E = P.workdir('exp1')  # write target
RUN = P.data('exp1', 'runs', 'exp1_c5_20261124_151644_38161604', 'results', 'result.json')
rec = json.loads(RUN.read_text())
SHADOW_FREE = 0.01  # eq-(6) threshold (unchanged)

out = {'source': P.rel(RUN), 'target_version': 'C5_painted_steel_blue',
       'note': 'D_R = darkening_pixels / common_pixels (|R|=|M0 n M1|), per eq (6) and Exp3/Exp4. '
               'D_over_M0 = darkening_pixels / m0_pixels is what Exp1 render code stored (deflated by V for V<1). '
               'No re-render; recomputed from stored pixel counts. Verdicts unchanged.',
       'branches': []}
for b in rec['branches']:
    dp = b.get('darkening_pixels'); cp = b.get('common_pixels'); m0 = b.get('m0_pixels')
    V = b.get('visible_ratio')
    D_m0 = b.get('darkening_ratio_adaptive')          # as stored (= dp/m0)
    D_R = (dp / cp) if cp else None                   # eq (6) correct
    out['branches'].append({
        'branch_id': b['branch_id'], 'V': round(V, 4) if V is not None else None,
        'darkening_pixels': dp, 'common_pixels_R': cp, 'm0_pixels': m0,
        'D_over_M0_as_stored': round(D_m0, 4) if D_m0 is not None else None,
        'D_R_eq6': round(D_R, 4) if D_R is not None else None,
        'shadow_free_eq6': bool(D_R is not None and D_R <= SHADOW_FREE),
        'shadow_free_asStored': bool(D_m0 is not None and D_m0 <= SHADOW_FREE),
        'verdict_changed': bool((D_R is not None and D_m0 is not None)
                                and ((D_R <= SHADOW_FREE) != (D_m0 <= SHADOW_FREE))),
        'inspection_valid': b.get('inspection_valid')})
(E / 'results/exp1_darkening_corrected_c5.json').write_text(json.dumps(out, indent=2) + '\n')
# console summary
print(f"{'br':4}{'V':>8}{'D|M0|(stored)':>14}{'D_R eq6':>10}{'SF eq6':>8}{'verdictΔ':>10}")
for e in out['branches']:
    print(f"{e['branch_id']:4}{(e['V'] or 0):8.4f}{(e['D_over_M0_as_stored'] or 0):14.4f}"
          f"{(e['D_R_eq6'] or 0):10.4f}{str(e['shadow_free_eq6']):>8}{str(e['verdict_changed']):>10}")
print(f"\nany verdict changed by the correction: {any(e['verdict_changed'] for e in out['branches'])}")
print('wrote results/exp1_darkening_corrected_c5.json')
