#!/usr/bin/env python3
"""The removed ruptures' rows for a run cleaned before preliminaries.py kept them (2026-11-30, the user's request: the
fit figures' references, such as NZSHM22's solution, predicted from all of their ruptures).

    python removed_columns.py RUN_DIR [--rupture-set DIR]

Rebuilds the inputs from the rupture set (rupture_set_inputs.build_inputs, with the run's bins, moment constant and
smallest magnitude from its workflow_config.json and cleaned problem), checks that every kept row of the cleaned problem is
that input row times one factor on the kept columns (cru_common.removed_columns), and writes RUN_DIR/cru_clean_removed.npz:
the columns of the ruptures the rupture filters removed (TURN_MAX, TRACE_JUMP_MAX; not those below the minimum magnitudes
or outside the CSEP region) on the kept rows, each row times its factor, as preliminaries.py now writes it. If the
check fails (a cleaning that is not one factor per row, or other inputs), nothing is written.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cru_common import find_rupture_set, load_problem, removed_columns, removed_path, save_removed  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='The removed ruptures\' rows for an older run (see the module docstring).')
    ap.add_argument('run', help='the run folder (with cru_clean.npz and workflow_config.json)')
    ap.add_argument('--rupture-set', default=None, help='the rupture set (default: the run\'s, from its config)')
    ap.add_argument('--lowest-bin', type=float, default=6.8)
    ap.add_argument('--bin-width', type=float, default=0.1)
    a = ap.parse_args()
    t0 = time.time()
    prob = os.path.join(a.run, 'cru_clean.npz')
    P = load_problem(prob)
    cfg_f = os.path.join(a.run, 'workflow_config.json')
    cfg = json.load(open(cfg_f)) if os.path.exists(cfg_f) else {}
    rd = find_rupture_set(a.rupture_set or cfg.get('rupture_dir') or cfg.get('data_dir') or a.run)
    if rd is None:
        raise SystemExit('no rupture set: give --rupture-set')
    from rupture_set_inputs import build_inputs
    kw = {} if P.get('mmin') is None else {'min_mag': float(P['mmin'])}
    A, _, _ = build_inputs(rd, a.lowest_bin, a.bin_width, moment_c=P.get('moment_constant'), **kw)
    if A.shape[1] != P['raw_shape'][1]:
        raise SystemExit(f'the rupture set {rd} has {A.shape[1]} ruptures; the run\'s inputs had {P["raw_shape"][1]}')
    # the ruptures the rupture filters removed (TURN_MAX, TRACE_JUMP_MAX), as preliminaries.py picks them: not those
    # penalised (below the minimum magnitudes) or outside the CSEP region, which every run leaves out
    n = A.shape[1]
    bad = np.zeros(n, bool)
    if P.get('turn_max') is not None:
        from rupture_turns import turn_filter
        bad |= turn_filter(rd, P['turn_max'])[0]
    if P.get('trace_jump_max') is not None:
        from rupture_jumps import max_jumps
        bad |= max_jumps(rd)[0] > P['trace_jump_max']
    Ao = A.tocoo()
    pen = np.unique(Ao.col[np.abs(Ao.data) > 1e10])      # the penalty row's ruptures (preliminaries.clean's huge)
    out = np.zeros(n, bool)
    out[np.flatnonzero(bad)] = True
    out[pen] = False
    if P.get('csep_region'):
        from csep_region import outside
        out[np.flatnonzero(outside(rd)['rup'])] = False
    out[np.asarray(P['keep_cols'])] = False
    print(f'the rupture filters removed {int(out.sum()):,} ruptures that cleaning would otherwise keep')
    try:
        G_out, out_cols = removed_columns(A, P['G'], P['keep_rows'], P['keep_cols'], np.flatnonzero(out))
    except ValueError as e:
        raise SystemExit(f'not written: {e}')
    f = removed_path(prob)
    save_removed(f, G_out, out_cols)
    print(f'wrote {f}: {len(out_cols):,} removed ruptures on {G_out.shape[0]} kept rows ({G_out.nnz:,} entries; '
          f'{time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
