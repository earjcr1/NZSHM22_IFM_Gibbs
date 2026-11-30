#!/usr/bin/env python3
"""Checks of the TURN_MAX filter (rupture_turns.py; 2026-11-30, the user's request: "are you sure that's right?").

    python tools/test_rupture_turns.py                         # A: synthetic geometries with known answers (seconds)
    python tools/test_rupture_turns.py --rupture-set DIR [--run D_RUN] [--reference RATES] [--out FOLDER]
                                                               # B and C on a real rupture set (minutes)

The filter: a rupture is kept if its listed order passes (max_turns), or with its isolated subsections walked either
way (listed_ok), or else if its fault units (unit_name), each sorted along its own strike, walked in listed order (first
or last appearance) with each unit either way, pass (unit_ok): every turn within the limit, every gap over 5 km a leg
whose turns on and off are within it; in listed_ok and unit_ok every gap within 15 km (the listed order as read has no
jump limit: its jumps are the builder's own).

A. Synthetic geometries (km near 41S, 175E; unit_ok), each with its answer fixed in advance:
   A1 a straight fault: kept.
   A2 skip and return within one unit (Hutt Valley 5, then Tararua 2's first subsection, then Tararua 1 from its far
      end, Tararua 1 between them): the Tararua unit sorted along strike: kept.
   A3 the same with the three pieces on differently named faults: no reordering across units: out.
   A4 a hairpin onto a parallel strand: out. A5 an en-echelon stepover onto a parallel strand, the same way: kept.
   A6 the limit: a turn of 120 and 149 kept, 151 and 160 out.
   A7 every gap over 5 km a leg: 8.5 km back at 159, out; 1.25 km back at 164 and 4.2 km at 135, untested, kept.
   A8 the 15 km limit on every gap: two collinear faults 19 km apart, out; 14 km apart, kept.
   A9 an isolated subsection (a unit of its own) digitized against the rupture: kept.
   A10 a narrow fork, out; A11 a wide fork, kept as a walk of three 120-degree turns (the rules allow it).
   A12 a unit's segments listed out of order and against each other: sorted, kept.
   A13 invariance: every case's verdict unchanged by reversing its listing and by flipping every trace's direction.
   A14 the listed order with an isolated subsection walked against its trace (listed_ok): kept; a hairpin either way:
      out; a 16 km jump in the walk: out.
   A15 a unit split by another (C, A 1, B, A 2; on the ground C, B, A): the units in first-appearance order (C, A, B)
      fail, in last-appearance order (C, B, A) pass: kept, read either way.
B. The real rupture set:
   B1 shuffling each unit's subsections among the places in the listing it holds leaves every verdict.
   B2 reversing each rupture's listing leaves every verdict (listed_ok and unit_ok).
   B3 every rupture whose listed order passes is kept.
   B4 nesting: left out at 170 within left out at 150 within left out at 120.
   B5 every rupture on one fault's run of subsections alone is kept.
   B6 known cases: Wellington 893609 kept; the Gable End North triangle 421465 out; the highest-rate South Wedge 5 ->
      Caswell High 4 zig-zag (by --run's posterior mean) out.
C. For the eye (written to --out): maps of random ruptures left out, of ruptures kept by the unit walk, and of the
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


def build(subs, depth=15.0):
    """subs: list of (parent name, (x0, y0), (x1, y1)) in km -> E (subsection x end x km), uid (unit ids); the surfaces
    (vertical, 0 to depth km) in build.Q."""
    E = np.array([[a, b] for _, a, b in subs], float)
    units = {u: k for k, u in enumerate(dict.fromkeys(rt.unit_name(f) for f, _, _ in subs))}
    Q = np.zeros((len(subs), 4, 3))
    for k_ in range(len(subs)):
        Q[k_, 0, :2], Q[k_, 1, :2], Q[k_, 2, :2], Q[k_, 3, :2] = E[k_, 0], E[k_, 1], E[k_, 1], E[k_, 0]
        Q[k_, 2, 2] = Q[k_, 3, 2] = -depth
    build.Q = Q
    return E, np.array([units[rt.unit_name(f)] for f, _, _ in subs])


def verdict(seq, E, uid, limit=150.0, Q=None, **kw):
    return rt.unit_ok(np.asarray(seq), E, uid, limit, build.Q if Q is None else Q, **kw)


def synthetic():
    res = []
    def check(name, got, want):
        res.append((name, got == want, got, want))
    cases = {}
    E, uid = build([('F', (0, 0), (5, 0)), ('F', (5, 0), (10, 0)), ('F', (10, 0), (15, 0)), ('F', (15, 0), (20, 0))])
    cases['A1 straight'] = (E, uid, [0, 1, 2, 3], True, build.Q)
    wl = [('W HV: 5', (0, 0), (5, 0)), ('W HV: 5', (5, 0), (10, 0)), ('W: Tararua 1', (12, 0), (11, 0)),
          ('W: Tararua 1', (11, 0), (10.2, 0)), ('W: Tararua 2', (12.2, 0), (17, 0))]
    E, uid = build(wl)
    cases['A2 skip and return within a unit (Wellington)'] = (E, uid, [0, 1, 4, 2, 3], True, build.Q)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (12, 0), (11, 0)), ('B', (11, 0), (10.2, 0)),
                    ('C', (12.2, 0), (17, 0))])
    cases['A3 skip and return across units'] = (E, uid, [0, 1, 4, 2, 3], False, build.Q)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (10, 2), (5, 2)), ('B', (5, 2), (0, 2))])
    cases['A4 hairpin onto a parallel strand'] = (E, uid, [0, 1, 2, 3], False, build.Q)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (8, 2), (13, 2)), ('B', (13, 2), (18, 2))])
    cases['A5 en echelon, the same way'] = (E, uid, [0, 1, 2, 3], True, build.Q)
    for th, want in ((120, True), (149, True), (151, False), (160, False)):
        t = math.radians(th)
        E, uid = build([('A', (0, 0), (10, 0)), ('B', (10, 0), (10 + 10 * math.cos(t), 10 * math.sin(t)))])
        cases[f'A6 turn {th}'] = (E, uid, [0, 1], want, build.Q)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (2, 3), (12, 3))])
    cases['A7 gap back 8.5 km at 159'] = (E, uid, [0, 1, 2], False, build.Q)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (8.8, 0.35), (18, 0.35))])
    cases['A7 gap back 1.25 km at 164 (untested: 5 km or less)'] = (E, uid, [0, 1, 2], True, build.Q)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (7, 3), (17, 3))])
    cases['A7 gap 4.2 km at 135 (untested)'] = (E, uid, [0, 1, 2], True, build.Q)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (29, 0), (34, 0)), ('B', (34, 0), (39, 0))])
    cases['A8 a 19 km gap'] = (E, uid, [0, 1, 2, 3], False, build.Q)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('B', (24, 0), (29, 0)), ('B', (29, 0), (34, 0))])
    cases['A8 a 14 km gap'] = (E, uid, [0, 1, 2, 3], True, build.Q)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('S', (13, 0), (10.5, 0)), ('C', (13.5, 0), (18, 0)),
                    ('C', (18, 0), (23, 0))])
    cases['A9 isolated subsection against the trace'] = (E, uid, [0, 1, 2, 3, 4], True, build.Q)
    for nm, t_, want in (('A10 narrow fork', 10, False), ('A11 wide fork', 30, True)):
        t = math.radians(t_)
        E, uid = build([('A', (0, 0), (10, 0)), ('B', (10, 0), (10 + 10 * math.cos(t), 10 * math.sin(t))),
                        ('C', (10, 0), (10 + 10 * math.cos(t), -10 * math.sin(t)))])
        cases[nm] = (E, uid, [0, 1, 2], want, build.Q)
    E, uid = build([('G: 2', (20, 0), (15, 0)), ('G: 2', (15, 0), (10.3, 0)), ('G: 1', (0, 0), (5, 0)),
                    ('G: 1', (5, 0), (10, 0))])
    cases['A12 a unit listed out of order'] = (E, uid, [0, 1, 2, 3], True, build.Q)
    # A14 the listed order with an isolated subsection walked against its trace's direction (listed_ok, the builder's
    # jumps as made): A (+x), S digitized backwards, B (+x): kept; with S a hairpin away, out
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('S', (13, 0), (10.5, 0)), ('B', (13.5, 0), (18, 0)),
                    ('B', (18, 0), (23, 0))])
    pid_ = uid
    check('A14 listed order, isolated subsection either way', rt.listed_ok([0, 1, 2, 3, 4], E, pid_, 150.0, build.Q), True)
    check('A14 reversed', rt.listed_ok([4, 3, 2, 1, 0], E, pid_, 150.0, build.Q), True)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('S', (12, 1), (4, 1)), ('B', (13.5, 0), (18, 0))])
    check('A14 listed order, isolated subsection a hairpin either way: out', rt.listed_ok([0, 1, 2, 3], E, uid, 150.0, build.Q), False)
    E, uid = build([('A', (0, 0), (5, 0)), ('A', (5, 0), (10, 0)), ('S', (13, 0), (10.5, 0)), ('B', (29, 0), (34, 0))])
    check('A14 listed order with a 16 km jump: out (15 km on the walk\'s jumps)', rt.listed_ok([0, 1, 2, 3], E, uid, 150.0, build.Q), False)
    E, uid = build([('C', (-5, 0), (0, 0)), ('B', (0, 0), (5, 0)), ('A 1', (5, 0), (10, 0)), ('A 2', (10, 0), (15, 0))])
    cases['A15 a unit split by another, last-appearance order'] = (E, uid, [0, 2, 1, 3], True, build.Q)
    for name, (E, uid, seq, want, Q_) in cases.items():
        check(name, verdict(seq, E, uid, Q=Q_), want)
        check(name + ' reversed', verdict(seq[::-1], E, uid, Q=Q_), want)                 # A13
        Qf = Q_[:, [1, 0, 3, 2], :].copy()
        check(name + ' traces flipped', verdict(seq, E[:, ::-1, :].copy(), uid, Q=Qf), want)
    return res


def real(rd, run=None, reference=None, out=None, limit=150.0, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    E, pid, ptr, idx, uid, _, Q = rt._geometry(rd)
    nr = len(ptr) - 1
    tm, where = rt.max_turns(rd)
    print(f'filtering the whole set at {limit:g} (turn_filter) ...', flush=True)
    bad, inf = rt.turn_filter(rd, limit, turns=(tm, where))
    print(f'   listed order over {limit:g}: {inf["flagged"]:,}; kept with isolated subsections the other way: {inf["listed"]:,}; '
          f'kept by the unit walk: {inf["units"]:,}; left out: {int(bad.sum()):,} of {nr:,}')
    res = []
    flagged = np.flatnonzero(tm > limit)
    samp = np.unique(np.r_[rng.choice(flagged, min(n // 2, len(flagged)), replace=False),
                           rng.choice(np.flatnonzero(tm <= limit), n // 2, replace=False)])
    seqs = {r: idx[ptr[r]:ptr[r + 1]] for r in samp}
    m1 = m2 = 0
    for r in samp:
        if tm[r] <= limit:
            continue
        seq = seqs[r]
        v0 = rt.unit_ok(seq, E, uid, limit, Q)
        vl = rt.listed_ok(seq, E, pid, limit, Q)
        shuf = np.array(seq).copy()                   # each unit's subsections shuffled among the places it holds
        for u in set(int(uid[s]) for s in seq):
            pos = np.flatnonzero(uid[seq] == u)
            shuf[pos] = rng.permutation(shuf[pos])
        m1 += rt.unit_ok(shuf, E, uid, limit, Q) != v0
        m2 += (rt.unit_ok(seq[::-1], E, uid, limit, Q) != v0) or (rt.listed_ok(seq[::-1], E, pid, limit, Q) != vl)
    res.append(('B1 subsections shuffled within units, same verdict', m1 == 0, f'{m1} differ', 0))
    res.append(('B2 reversed listing, same verdict', m2 == 0, f'{m2} differ', 0))
    viol = sum(bool(bad[r]) for r in samp if tm[r] <= limit)
    res.append(('B3 within the limit as listed -> kept', viol == 0, f'{viol} left out', 0))
    v = {}
    for L in (120.0, 150.0, 170.0):
        v[L] = {r: (tm[r] <= L) or rt.listed_ok(seqs[r], E, pid, L, Q) or rt.unit_ok(seqs[r], E, uid, L, Q) for r in samp}
    nest = sum((not v[170.0][r] and v[150.0][r]) or (not v[150.0][r] and v[120.0][r]) for r in samp)
    res.append(('B4 nested: out at 170 within 150 within 120', nest == 0, f'{nest} not nested', 0))
    one = np.array([len(np.unique(pid[idx[ptr[r]:ptr[r + 1]]])) == 1 for r in range(nr)])
    res.append(('B5 single-fault ruptures all kept', int((bad & one).sum()) == 0, f'{int((bad & one).sum())} left out', 0))
    if nr > 893609:
        res.append(('B6 Wellington 893609 kept', not bad[893609], bool(not bad[893609]), True))
        res.append(('B6 Gable End North triangle 421465 out', bool(bad[421465]), bool(bad[421465]), True))
    par = np.array(rt._ends(rd)[2])
    mD = np.load(os.path.join(run, 'spikeslab', 'rate_vectors.npz'))['mean'] if run else None
    if mD is not None:
        zz = [r for r in flagged if par[where[r][0]] == 'South Wedge 5' and par[where[r][1]] == 'Caswell High 4']
        if zz:
            top = max(zz, key=lambda r: mD[r])
            res.append((f'B6 top South Wedge 5 -> Caswell High 4 zig-zag ({top}) out', bool(bad[top]), bool(bad[top]), True))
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
              'kept_by_unit_walk_random': rng.choice(rescued, min(12, len(rescued)), replace=False)}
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
            ax.set_aspect(1)                                   # NZTM km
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
