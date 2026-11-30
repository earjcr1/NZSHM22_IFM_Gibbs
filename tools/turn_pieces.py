#!/usr/bin/env python3
"""Turn pieces (2026-12-01, the user's request): a copy of a rupture set in which every rupture TURN_MAX leaves out
(rupture_turns.turn_filter) is cut at its chokepoints, and every contiguous piece of the pieces is added as a rupture of
its own, so that the final set is all the unique ruptures out of that: the flagged ruptures themselves are still
discarded (cleaning's TURN_MAX removes them), but their pieces and the pieces' parts stay.

    python turn_pieces.py RUPTURE_DIR --out DIR [--limit 150] [--jmax 15] [--mmin M] [--workers 8]

The rules (the user's choices, 2026-12-01):
  - chokepoints: in each flagged rupture's listed order (indices.csv), every transition whose turn exceeds the limit
    (rupture_turns.max_turns' test 1: the turn between the subsections' directions and, for a jump over JAZ (5 km), the
    turns onto and off it), and every jump between faults longer than jmax (15 km, in 3D from end edge to end edge);
  - the pieces: the runs between chokepoints; their parts: every run of consecutive subsections of a piece, from one
    subsection to the whole piece, in the piece's listed order; those already in the set (the same subsections) are
    left out, each new one kept once; no magnitude floor by default (the user, 2026-12-01: cleaning's MMIN removes what
    lies below it at run time; --mmin M leaves parts below M out here);
  - the new ruptures go through the turn filter themselves (tests 1-3 at the limit) and those it leaves out are dropped.

The output, DIR: the rupture set's files with the new ruptures after the original ones (whose indices are unchanged), by
junction_cuts.write_augmented (NZSHM22's own formulas for area, length, rake, magnitude and average slip, checked to
reproduce the set's own files), and turn_pieces.json (the source, the rules, the original count, what was added), which
junction_cuts.marker reads: the sections' minimum magnitudes and the reference solutions (padded with zeros) are taken
over the original ruptures. Use DIR as the ruptures/ folder of a new data folder (with a link to the NZSHM22 solution
folder for the references), and clean it with TURN_MAX at the same limit.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MARKER = 'turn_pieces.json'


def candidates(rupture_dir, limit=150.0, jmax=15.0, mmin=None, bad=None, G_=None, workers=None, say=print):
    """The new ruptures before the turn filter's own test: a list of subsection arrays (in listed order), with the
    record's counts. bad: the flagged ruptures (turn_filter's mask), computed if None."""
    import rupture_turns as rt
    from junction_cuts import set_geometry
    G_ = G_ or set_geometry(rupture_dir)
    ptr, idx, n, Akm, a_, b_, ns = (G_[k] for k in ('ptr', 'idx', 'n', 'Akm', 'a', 'b', 'ns'))
    if bad is None:
        say(f'   the turn filter at {limit:g} on the original set ...')
        bad = rt.turn_filter(rupture_dir, limit, workers=workers)[0]
    tp = rt.max_turns(rupture_dir, per_pair=True)
    cut = np.zeros(len(idx), bool)                        # cut[q]: a chokepoint between entries q and q + 1
    cut[tp['pairs'][(tp['T'] > limit) | (~tp['same'] & (tp['D3'] > jmax))]] = True
    # the hash of each subsection set: a sum of random 64-bit keys (junction_cuts' and split_merge's rule)
    hk = np.random.default_rng(20261126).integers(0, np.iinfo(np.int64).max, ns, dtype=np.int64).astype(np.uint64)
    with np.errstate(over='ignore'):
        cs_all = np.concatenate([[np.uint64(0)], np.cumsum(hk[idx], dtype=np.uint64)])
        existing = np.unique(cs_all[ptr[1:]] - cs_all[ptr[:-1]])
    pieces = {}
    for r in np.flatnonzero(bad):
        s0, s1 = int(ptr[r]), int(ptr[r + 1])
        b_pts = [s0] + [int(q) + 1 for q in np.flatnonzero(cut[s0:s1 - 1]) + s0] + [s1]
        for u in range(len(b_pts) - 1):
            pc = idx[b_pts[u]:b_pts[u + 1]]
            pieces.setdefault(pc.tobytes(), pc)
    H, A, src = [], [], []
    for k, pc in enumerate(pieces.values()):
        with np.errstate(over='ignore'):
            ch = np.concatenate([[np.uint64(0)], np.cumsum(hk[pc], dtype=np.uint64)])
            hh = ch[None, :] - ch[:, None]
        ca = np.concatenate([[0.0], np.cumsum(Akm[pc])])
        aa = ca[None, :] - ca[:, None]
        i, j = np.nonzero(np.triu(np.ones((len(pc) + 1,) * 2, bool), 1))
        H.append(hh[i, j]); A.append(aa[i, j]); src.append(np.c_[np.full(len(i), k), i, j])
    H, A, src = np.concatenate(H), np.concatenate(A), np.concatenate(src)
    n_win = len(H)
    keep = ~np.isin(H, existing) if mmin is None else (a_ * np.log10(A) + b_ >= mmin) & ~np.isin(H, existing)
    H, src = H[keep], src[keep]
    _, first = np.unique(H, return_index=True)
    plist = list(pieces.values())
    new = [plist[k][i:j].copy() for k, i, j in src[np.sort(first)]]
    say(f'   {int(bad.sum()):,} flagged ruptures cut at {int(cut.sum()):,} chokepoints into {len(pieces):,} unique pieces; '
        f'{n_win:,} parts, {len(new):,} new (not in the set' + ('' if mmin is None else f', M >= {mmin:g}') + ')')
    return new, dict(flagged=int(bad.sum()), chokepoints=int(cut.sum()), pieces=len(pieces), parts=int(n_win),
                     candidates=len(new))


def make(rupture_dir, out, limit=150.0, jmax=15.0, mmin=None, workers=None, bad=None, say=print):
    """Write the augmented rupture set to out (see the module's description); returns its record."""
    import rupture_turns as rt
    from junction_cuts import marker, set_geometry, write_augmented
    t0 = time.time()
    if marker(rupture_dir):
        raise ValueError(f'{rupture_dir} already has pieces added: start from the original')
    G_ = set_geometry(rupture_dir)
    n = G_['n']
    new, rec = candidates(rupture_dir, limit, jmax, mmin, bad=bad, G_=G_, workers=workers, say=say)
    write_augmented(rupture_dir, out, new, G_)
    say(f'   the turn filter at {limit:g} on the {len(new):,} new ruptures ...')
    bad2 = rt.turn_filter(out, limit, workers=workers)[0]
    if bad is not None and not np.array_equal(bad2[:n], bad):
        raise ValueError('the turn filter judges the original ruptures differently in the augmented set')
    out_new = np.flatnonzero(bad2[n:])
    if len(out_new):
        drop = set(out_new.tolist())
        new = [s for k, s in enumerate(new) if k not in drop]
        write_augmented(rupture_dir, out, new, G_)
    mags = G_['a'] * np.log10(np.array([G_['Akm'][s].sum() for s in new])) + G_['b']
    rec.update(kind='turn_pieces', source=os.path.abspath(rupture_dir), limit=float(limit), jmax=float(jmax),
               jaz=float(rt.JAZ), mmin=None if mmin is None else float(mmin), base_ruptures=int(n), added=len(new),
               dropped_by_turn_filter=int(len(out_new)), made=time.strftime('%Y-%m-%d %H:%M'),
               rules='chokepoints: listed-order turns over limit (legs over jaz included) and jumps between faults over '
                     'jmax (3D, end edge to end edge); parts: every contiguous run of a piece; new ones only, M >= mmin if set; '
                     'then the turn filter at limit')
    json.dump(rec, open(os.path.join(out, MARKER), 'w'), indent=1)
    hist = ', '.join(f'M{m0:.1f} {int(((mags >= m0) & (mags < m0 + 0.1)).sum())}'
                     for m0 in np.round(np.arange(np.floor((mags.min() if mmin is None else mmin) * 10) / 10, 9.0, 0.1), 1)
                     if ((mags >= m0) & (mags < m0 + 0.1)).any())
    lines = [f'turn pieces: {os.path.abspath(rupture_dir)} -> {os.path.abspath(out)} ({time.time() - t0:.0f}s)',
             f'   {rec["flagged"]:,} ruptures over {limit:g} degrees; {rec["chokepoints"]:,} chokepoints (turns over {limit:g}, jumps '
             f'over {jmax:g} km); {rec["pieces"]:,} unique pieces, {rec["parts"]:,} parts',
             f'   {rec["candidates"]:,} new parts' + ('' if mmin is None else f' (M >= {mmin:g})') + f'; {len(out_new):,} left out by the turn filter; {len(new):,} '
             f'added after the original {n:,}: {hist}']
    open(os.path.join(out, 'turn_pieces_report.txt'), 'w').write('\n'.join(lines) + '\n')
    for ln in lines:
        say(ln)
    return rec


def main():
    ap = argparse.ArgumentParser(description='Turn pieces: a rupture set with the pieces of the ruptures TURN_MAX leaves '
                                 'out added (see the module docstring).')
    ap.add_argument('rupture_dir', help='the OpenSHA rupture set (its ruptures/ folder, or the folder holding it)')
    ap.add_argument('--out', required=True, help='the augmented rupture set\'s folder (written)')
    ap.add_argument('--limit', type=float, default=150.0, help='TURN_MAX, degrees (default 150)')
    ap.add_argument('--jmax', type=float, default=15.0, help='also cut at jumps between faults over this, km in 3D (default 15)')
    ap.add_argument('--mmin', type=float, default=None, help='leave out parts below this magnitude (default: none; cleaning\'s '
                    'MMIN removes them at run time)')
    ap.add_argument('--workers', type=int, default=None, help='the turn filter\'s processes (default min(8, CPUs))')
    ap.add_argument('--flagged', default=None, help='an .npz with the original set\'s turn-filter mask as "bad" (saves '
                    'running the filter on it; checked against the augmented set\'s)')
    a = ap.parse_args()
    from cru_common import find_rupture_set
    rd = find_rupture_set(a.rupture_dir)
    if rd is None:
        raise SystemExit(f'{a.rupture_dir}: no OpenSHA rupture set there')
    bad = np.load(a.flagged)['bad'] if a.flagged else None
    try:
        make(rd, a.out, a.limit, a.jmax, a.mmin, a.workers, bad=bad)
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == '__main__':
    main()
