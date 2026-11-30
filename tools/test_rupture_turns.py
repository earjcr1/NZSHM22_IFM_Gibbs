#!/usr/bin/env python3
"""Checks of the TURN_MAX filter (rupture_turns.py; 2026-11-30, the user's request: "are you sure that's right?").

    python tools/test_rupture_turns.py                         # A: synthetic geometries with known answers (seconds)
    python tools/test_rupture_turns.py --rupture-set DIR [--run D_RUN] [--reference RATES] [--out FOLDER]
                                                               # B and C on a real rupture set (minutes)

A. Synthetic geometries (km near 41S, 175E), each with its answer fixed in advance:
   A1 a straight fault listed in order: kept.
   A2 skip and return (three faults end to end, the middle one listed last: Wellington Hutt Valley 5 -> Tararua 2 ->
      Tararua 1): the listed order doubles back, an order of the pieces does not: kept.
   A3 a hairpin onto a parallel strand, run back: removed.
   A4 an en-echelon stepover onto a parallel strand, run on the same way: kept.
   A5 the limit itself: a turn of 120 and 149 kept, 151 and 160 removed.
   A6 the jump rule: A2 with the new jumps limited to 0.25 km (its new jump 0.3 km): removed.
   A7 invariance: every case's verdict unchanged by reversing its listing and by flipping every trace's direction.
B. The real rupture set:
   B1 order independence: shuffling each rupture's pieces (carrying the builder's jumps with them) leaves its verdict.
   B2 reversal: reversing each rupture's listing leaves its verdict.
   B3 consistency: every rupture whose listed order turns within the limit also passes path_ok (the fix only adds back).
   B4 nesting: left out at 170 within left out at 150 within left out at 120.
   B5 every rupture on one fault's run of subsections alone is kept.
   B6 known cases: Wellington rupture 893609 kept; the highest-rate South Wedge 5 -> Caswell High 4 zig-zag (by --run's
      posterior mean) left out.
C. For the eye (written to --out): maps of random ruptures left out, of ruptures the order test adds back, and of the
   highest-rate ruptures left out by --run's posterior and by --reference; and the faults losing the most of
   --reference's participation.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rupture_turns as rt  # noqa: E402

LAT0, LON0 = -41.0, 175.0


def ll(x, y):
    return (LON0 + x / (111.32 * math.cos(math.radians(LAT0))), LAT0 + y / 110.57)


def build(subs):
    """subs: list of (fault, (x0, y0), (x1, y1)) in km -> E (subsection x end x lon/lat), pid."""
    E = np.array([[ll(*a), ll(*b)] for _, a, b in subs])
    faults = {f: k for k, f in enumerate(dict.fromkeys(f for f, _, _ in subs))}
    return E, np.array([faults[f] for f, _, _ in subs])


def verdict(seq, E, pid, limit=150.0, **kw):
    return rt.path_ok(rt.pieces(np.asarray(seq), E, pid), limit, **kw)


def listed_ok(seq, E, pid, limit=150.0):
    """The listed order alone (each piece after the first entered at its end nearest the previous exit)."""
    pcs = rt.pieces(np.asarray(seq), E, pid)
    st = (pcs[0][0], pcs[0][1], pcs[0][2], pcs[0][3])
    for P0, P1, dF, dL, *_ in pcs[1:]:
        if rt._km(st[1], P0) <= rt._km(st[1], P1):
            nx = (P0, P1, dF, dL)
        else:
            nx = (P1, P0, (-dL[0], -dL[1]), (-dF[0], -dF[1]))
        if rt._turn(st[3], nx[2]) > limit:
            return False
        st = nx
    return True


def synthetic():
    res = []
    def check(name, got, want):
        res.append((name, got == want, got, want))
    cases = {}
    # A1 straight
    E, pid = build([('F', (0, 0), (5, 0)), ('F', (5, 0), (10, 0)), ('F', (10, 0), (15, 0)), ('F', (15, 0), (20, 0))])
    cases['A1'] = (E, pid, [0, 1, 2, 3], True)
    # A2 skip and return: A (0-10), B (10.3-12, the short middle fault, two subsections), C (12.2-22)
    E, pid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (10.3, 0), (11.2, 0)), ('B', (11.2, 0), (12, 0)),
                    ('C', (12.2, 0), (17, 0)), ('C', (17, 0), (22, 0))])
    cases['A2'] = (E, pid, [0, 1, 4, 3, 2], True)       # A, C's first subsection alone, then B from its far end
    check('A2 listed order doubles back', listed_ok([0, 1, 4, 3, 2], E, pid), False)
    check('A6 jump rule (new jumps <= 0.25 km)', verdict([0, 1, 4, 3, 2], E, pid, jmax=0.25), False)
    # A3 hairpin: A along +x, B parallel 2 km off, listed running back
    E, pid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (10, 2), (5, 2)), ('B', (5, 2), (0, 2))])
    cases['A3'] = (E, pid, [0, 1, 2, 3], False)
    # A4 en echelon, same way
    E, pid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (8, 2), (13, 2)), ('B', (13, 2), (18, 2))])
    cases['A4'] = (E, pid, [0, 1, 2, 3], True)
    # A5 the limit
    for th, want in ((120, True), (149, True), (151, False), (160, False)):
        t = math.radians(th)
        E, pid = build([('A', (0, 0), (10, 0)), ('B', (10, 0), (10 + 10 * math.cos(t), 10 * math.sin(t)))])
        cases[f'A5 turn {th}'] = (E, pid, [0, 1], want)
    for name, (E, pid, seq, want) in cases.items():
        check(name, verdict(seq, E, pid), want)
        check(name + ' reversed', verdict(seq[::-1], E, pid), want)               # A7
        check(name + ' traces flipped', verdict(seq, E[:, ::-1, :].copy(), pid), want)
    return res


def real(rd, run=None, reference=None, out=None, limit=150.0, n=20000, seed=1):
    from collections import Counter
    rng = np.random.default_rng(seed)
    E, pid, ptr, idx = rt._geometry(rd)
    nr = len(ptr) - 1
    tm, where = rt.max_turns(rd)
    print(f'filtering the whole set at {limit:g} (turn_filter) ...', flush=True)
    bad, inf = rt.turn_filter(rd, limit, turns=(tm, where))
    print(f'   listed order over {limit:g}: {inf["flagged"]:,}; added back by an order of the pieces: {inf["rescued"]:,}; '
          f'search gave up: {inf["gave_up"]:,}; left out: {int(bad.sum()):,} of {nr:,}')
    res = []
    flagged = np.flatnonzero(tm > limit)
    samp = np.unique(np.r_[rng.choice(flagged, min(n // 2, len(flagged)), replace=False),
                           rng.choice(np.flatnonzero(tm <= limit), n // 2, replace=False)])
    seqs = {r: idx[ptr[r]:ptr[r + 1]] for r in samp}
    base = {r: (not bad[r]) for r in samp}
    # B1 shuffle (the builder's jumps carried along) and B2 reversal
    mism1 = mism2 = 0
    for r in samp:
        pcs = rt.pieces(seqs[r], E, pid)
        k = len(pcs)
        if k == 1 or tm[r] <= limit:
            continue                                        # kept on its listed order: path_ok is the rescue only
        perm = rng.permutation(k)
        inv = np.argsort(perm)
        jumps = {(int(inv[i]), int(inv[i + 1])) for i in range(k - 1)}
        v1 = rt.path_ok([pcs[p] for p in perm], limit, jumps=jumps) is True
        mism1 += v1 != base[r]
        v2 = rt.path_ok(rt.pieces(seqs[r][::-1], E, pid), limit) is True
        mism2 += v2 != base[r]
    res.append(('B1 shuffled pieces, same verdict', mism1 == 0, f'{mism1} differ', 0))
    res.append(('B2 reversed listing, same verdict', mism2 == 0, f'{mism2} differ', 0))
    # B3 listed within the limit -> path_ok True
    ok_listed = [r for r in samp if tm[r] <= limit]
    viol = sum(rt.path_ok(rt.pieces(seqs[r], E, pid), limit) is not True for r in ok_listed)
    res.append(('B3 within the limit as listed -> path_ok passes', viol == 0, f'{viol} of {len(ok_listed)} fail', 0))
    # B4 nesting on the sample
    v = {}
    for L in (120.0, 150.0, 170.0):
        v[L] = {r: (tm[r] <= L) or (rt.path_ok(rt.pieces(seqs[r], E, pid), L) is True) for r in samp}
    nest = sum((not v[170.0][r] and v[150.0][r]) or (not v[150.0][r] and v[120.0][r]) for r in samp)
    res.append(('B4 nested: out at 170 within 150 within 120', nest == 0, f'{nest} not nested', 0))
    # B5 one fault's run alone
    one = np.array([len(np.unique(pid[idx[ptr[r]:ptr[r + 1]]])) == 1 for r in range(nr)])
    res.append(('B5 single-fault ruptures all kept', int((bad & one).sum()) == 0, f'{int((bad & one).sum())} left out', 0))
    # B6 known cases
    if nr > 893609:
        res.append(('B6 Wellington 893609 kept', not bad[893609], bool(not bad[893609]), True))
    par = np.array(rt._ends(rd)[2])
    mD = np.load(os.path.join(run, 'spikeslab', 'rate_vectors.npz'))['mean'] if run else None
    if mD is not None:
        zz = [r for r in flagged if par[where[r][0]] == 'South Wedge 5' and par[where[r][1]] == 'Caswell High 4']
        if zz:
            top = max(zz, key=lambda r: mD[r])
            res.append((f'B6 top South Wedge 5 -> Caswell High 4 zig-zag ({top}) left out', bool(bad[top]), bool(bad[top]), True))
    if out:
        eye(rd, out, E, pid, ptr, idx, par, tm, bad, mD, reference, rng, limit)
    return res, bad


def eye(rd, out, E, pid, ptr, idx, par, tm, bad, mD, reference, rng, limit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    rescued = np.flatnonzero((tm > limit) & ~bad)
    groups = {'left_out_random': rng.choice(np.flatnonzero(bad), 12, replace=False),
              'added_back_random': rng.choice(rescued, min(12, len(rescued)), replace=False)}
    if mD is not None:
        groups['left_out_top_run_rate'] = np.flatnonzero(bad)[np.argsort(-mD[bad])[:12]]
    mR = None
    if reference:
        from cru_common import load_rates
        mR = load_rates(reference)
        groups['left_out_top_reference_rate'] = np.flatnonzero(bad)[np.argsort(-mR[bad])[:12]]
        part = {}
        lost = {}
        for r in np.flatnonzero(mR > 0):
            for p_ in set(par[idx[ptr[r]:ptr[r + 1]]]):
                part[p_] = part.get(p_, 0) + mR[r]
                if bad[r]:
                    lost[p_] = lost.get(p_, 0) + mR[r]
        rows = sorted(((lost.get(p_, 0) / v, p_, v) for p_, v in part.items() if v > 1e-5), reverse=True)
        with open(os.path.join(out, 'faults_losing_reference_participation.txt'), 'w') as fh:
            fh.write('share of the reference\'s participation on ruptures TURN_MAX leaves out, per fault (participation > 1e-5/yr)\n')
            for sh, p_, v in rows:
                fh.write(f'{sh:6.1%}  {v:.3e}  {p_}\n')
    for name, rups in groups.items():
        fig, axs = plt.subplots(3, 4, figsize=(16, 12))
        for ax, r in zip(axs.ravel(), rups):
            seq = idx[ptr[r]:ptr[r + 1]]
            col = plt.cm.tab10(np.unique(pid[seq], return_inverse=True)[1] % 10)
            for k, s in enumerate(seq):
                a, b = E[s]
                ax.plot([a[0], b[0]], [a[1], b[1]], color=col[k], lw=2.2)
                ax.annotate(str(k), ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), fontsize=6)
            lab = ('rate ' + (f'{mD[r]:.1e}' if mD is not None else '') + (f' / ref {mR[r]:.1e}' if mR is not None else ''))
            ax.set_title(f'{r}: listed turn {tm[r]:.0f}, {"out" if bad[r] else "kept"}\n'
                         f'{", ".join(dict.fromkeys(par[seq]))[:60]}\n{lab}', fontsize=7)
            ax.set_aspect(1 / math.cos(math.radians(np.mean(E[seq][:, :, 1]))))
            ax.tick_params(labelsize=6)
        fig.suptitle(f'{name.replace("_", " ")}: subsections in listed order (numbers), one colour per fault', fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f'{name}.png'), dpi=110)
        plt.close(fig)
    print(f'wrote the maps and table to {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rupture-set', default=None)
    ap.add_argument('--run', default=None, help='a run folder whose posterior mean ranks the ruptures (B6, C)')
    ap.add_argument('--reference', default=None, help='a solution\'s rates.csv (C)')
    ap.add_argument('--out', default=None, help='folder for the maps (C)')
    ap.add_argument('--limit', type=float, default=150.0)
    a = ap.parse_args()
    res = synthetic()
    if a.rupture_set:
        r2, _ = real(a.rupture_set, a.run, a.reference, a.out, a.limit)
        res += r2
    for name, ok, got, want in res:
        print(f'{"PASS" if ok else "FAIL"}  {name}' + ('' if ok else f'  (got {got}, want {want})'))
    nf = sum(not ok for _, ok, _, _ in res)
    print(f'{len(res) - nf} of {len(res)} passed')
    sys.exit(1 if nf else 0)


if __name__ == '__main__':
    main()
