#!/usr/bin/env python3
"""Junction cuts (JUNCTION_CUTS, 2026-11-26, the user's request; set aside the same day, off by default: at Hanmer, the
case that prompted it, about 1,000 ruptures already stop at each problem junction, so cutting adds little; the
lever is how the prior weights ruptures by their numbers): a copy of a rupture set with extra ruptures, each an
existing rupture cut short at a junction between two faults whose slip rates disagree.

    python junction_cuts.py RUPTURE_DIR --out DIR [--alpha 0.05] [--mmin 6.8] --cfm-sliprates CSV [--cfm-timeframe CSV]

Why: every rupture carries one average slip along its whole length, so where a fast fault meets a slow one (the Hope
Fault's strands across the Hanmer basin: 15 and 13.5 mm/yr on either side, the 2.3 mm/yr connectors between them, no
rupture from one fast strand to the other without a connector) the through-going ruptures load the slow side with
the fast side's slip: a prediction error of the rupture set's geometry, not of the data.

The test, at each junction (two consecutive subsections of a rupture on different faults): p_equal, the probability
that the two faults' slip rates could be equal, from the cross-correlation of their exact log slip-rate densities
(the density of ln(r_A / r_B); MISFIT_SLIP's timeframe-corrected densities, or each row's split normal without
CFM_TIMEFRAME): p_equal = 2 min(P(r_A < r_B), P(r_A > r_B)), the two-sided probability that the ratio's distribution
holds 1. A junction between subsections a and b is flagged when both (the user's rule, 2026-11-26):
  - p_equal < alpha (the one knob, 0.05 by default), and
  - one side is locked to the other: every rupture using a also uses b, or every rupture using b also uses a, so no
    rupture can give that subsection slip without carrying it across the junction (the Hanmer case). Where ruptures
    already stop at the junction on both sides, nothing is cut there.

The cuts: every rupture crossing a flagged junction is cut there (at each, if it crosses several), and each contiguous
piece between two cut points or a cut and an end becomes a candidate; a candidate already in the set (the same
subsections) or below mmin (the notebook's MMIN, 6.8 by default) is left out. The through-going ruptures stay. The new
ruptures follow NZSHM22's own formulas, checked to reproduce the set's files: area the sum of the subsections' trace
length (OpenSHA's horizontal distance) x down-dip width x (1 - aseismicity), length the sum of the traces, rake the
area-weighted mean of the subsections' rake vectors (exact to 1e-11 degrees at 19k and 630k), magnitude the set's own
area-magnitude line (M = 0.999998890 log10(A km2) + 4.2, fitted to it to 1e-13), and average slip
10^(1.5 M + 9.05) / (3e10 A) (cru_common.rupture_slips' check holds). Every piece of a valid rupture keeps that
rupture's fault-to-fault jumps, but the pieces are not checked against the rupture builder's other plausibility
filters (Coulomb stresses).

The output, DIR: the rupture set's files, with indices.csv, properties.csv and average_slips.csv extended by the new
ruptures after the original ones (whose indices are unchanged), and junction_cuts.json (the source, alpha, mmin, the
original count, the flagged junctions) with a report. The original count is what the sections' minimum magnitudes
(rupture_set_inputs.section_min_mags) and the reference solutions (notebook_steps.reference_solutions,
cru_common.reference_rates, padded with zeros) are taken over, so the new pieces change neither. At 630k with alpha
0.05: about 325 of 952 junctions flagged and about 19,750 ruptures added (most M7.6-8.4).
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MARKER = 'junction_cuts.json'
MARKERS = (MARKER, 'turn_pieces.json')                   # turn_pieces.py's sets (2026-12-01) are read the same way
REWRITTEN = ('indices.csv', 'properties.csv', 'average_slips.csv')
MOMENT_C, SHEAR = 9.05, 3.0e10                           # the rupture set's own slips (cru_common.MOMENT_C_NZSHM22)


def marker(rupture_dir):
    """The record of a rupture set made by this script (junction_cuts.json) or by turn_pieces.py (turn_pieces.json, its
    'kind' 'turn_pieces'): original ruptures first, pieces added after them; None for any other rupture set."""
    for name in MARKERS:
        f = os.path.join(str(rupture_dir), name) if rupture_dir else ''
        if f and os.path.isfile(f):
            return json.load(open(f))
    return None


def base_count(rupture_dir):
    """The number of original ruptures in a rupture set made by this script or turn_pieces.py (the first ones), else None."""
    m = marker(rupture_dir)
    return int(m['base_ruptures']) if m else None


def _geometry(feats):
    """Each subsection's trace length (km), area (km2, x (1 - aseismicity)) and rake (degrees), as OpenSHA has them."""
    from fault_polygons import horz_km
    L, A, rake = (np.zeros(len(feats)) for _ in range(3))
    for k, f in enumerate(feats):
        p = f['properties']
        c = np.asarray(f['geometry']['coordinates'], float)
        c = c.reshape(-1, c.shape[-1]) if c.ndim > 2 else c
        L[k] = float(np.sum(horz_km(c[:-1, 1], c[:-1, 0], c[1:, 1], c[1:, 0])))
        A[k] = L[k] * (p['LowDepth'] - p['UpDepth']) / math.sin(math.radians(p['DipDeg'])) \
            * (1.0 - float(p.get('AseismicSlipFactor') or 0.0))
        rake[k] = float(p['Rake'])
    return L, A, rake


def densities(rupture_dir, cfm_csv, timeframe=None):
    """Each subsection's slip-rate density as cleaning makes it (cfm_sliprates.rebuild and slip_pdfs): (key per
    subsection, -1 for none; a function giving key k's grid and density). The slip-rate factor scales every density
    alike, so p_equal does not depend on it."""
    from rupture_set_inputs import build_inputs
    from cfm_sliprates import rebuild, slip_pdfs
    A, d, _ = build_inputs(rupture_dir)
    A, d, _, _, tab, _ = rebuild(A, d, rupture_dir, cfm_csv, timeframe=timeframe)
    ns = len(tab['parent'])
    if timeframe:
        pdf, _ = slip_pdfs(tab, timeframe, cfm_csv, A.shape[0])
        T = pdf['tables']
        off = np.asarray(T['off'], np.int64)
        def grid(k):
            g = np.asarray(T['g'][off[k]:off[k + 1]], float)
            y = T['y0'][k] + T['h'][k] * np.arange(len(g))
            p = np.exp(-0.5 * (g - g.min()))
            return y, p
        return np.asarray(pdf['key'][:ns]), grid
    mode, lo, hi = (np.asarray(tab[c], float) for c in ('mode', 's_lo', 's_hi'))   # the split normals, one per subsection
    def grid(k):
        y = np.linspace(max(0.0, mode[k] - 6 * lo[k]), mode[k] + 6 * hi[k], 4001)
        s = np.where(y < mode[k], lo[k], hi[k])
        return y, np.exp(-0.5 * ((y - mode[k]) / s) ** 2)
    return np.arange(ns), grid


def p_equal_fn(grid):
    """p_equal(ka, kb) = 2 min(P(r_A < r_B), P(r_A > r_B)) for two keys, from their grids (cached)."""
    cache, dens = {}, {}
    def D(k):
        if k not in dens:
            y, p = grid(k)
            p = p / np.trapz(p, y)
            c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(y))])
            dens[k] = (y, p, c / c[-1])
        return dens[k]
    def pe(a, b):
        a, b = int(a), int(b)
        if a == b:
            return 1.0
        if (a, b) not in cache:
            ya, pa, _ = D(a)
            yb, _, cb = D(b)
            pl = float(np.trapz(pa * (1.0 - np.interp(ya, yb, cb, left=0.0, right=1.0)), ya))   # P(r_A < r_B)
            cache[(a, b)] = cache[(b, a)] = 2.0 * min(max(pl, 0.0), max(1.0 - pl, 0.0))
        return cache[(a, b)]
    return pe


def set_geometry(rupture_dir):
    """A rupture set's subsections and ruptures as the cuts need them, checked: the subsections' areas reproduce
    properties.csv's, and its magnitudes are a line in log10(area) (else ValueError). Returns a dict (feats, ns, pid,
    pname, ptr, idx, n, head, props, L, Akm, rake, col, a, b: the line M = a log10(A km2) + b)."""
    from make_solution import read_rupture_set
    feats = json.load(open(os.path.join(rupture_dir, 'fault_sections.geojson')))['features']
    ns = len(feats)
    pid = np.array([int(f['properties']['ParentID']) for f in feats])
    pname = {int(f['properties']['ParentID']): str(f['properties'].get('ParentName')) for f in feats}
    _, ptr, idx = read_rupture_set(rupture_dir)
    ptr, idx = np.asarray(ptr, np.int64), np.asarray(idx, np.int64)
    n = len(ptr) - 1
    head = open(os.path.join(rupture_dir, 'properties.csv')).readline().strip().split(',')
    props = np.loadtxt(os.path.join(rupture_dir, 'properties.csv'), delimiter=',', skiprows=1, ndmin=2)
    cM, cA = head.index('Magnitude'), head.index('Area (m^2)')
    L, Akm, rake = _geometry(feats)
    col = np.repeat(np.arange(n), np.diff(ptr))
    Ar = np.bincount(col, weights=Akm[idx], minlength=n)
    if np.max(np.abs(Ar * 1e6 / props[:, cA] - 1)) > 1e-9:
        raise ValueError(f'{rupture_dir}: the subsections\' areas do not reproduce properties.csv\'s (another geometry?)')
    x = np.log10(Ar)
    a_, b_ = np.polyfit(x, props[:, cM], 1)              # the set's own area-magnitude line
    if np.max(np.abs(props[:, cM] - (a_ * x + b_))) > 1e-9:
        raise ValueError(f'{rupture_dir}: its magnitudes are not a line in log10(area): another scaling')
    return dict(feats=feats, ns=ns, pid=pid, pname=pname, ptr=ptr, idx=idx, n=n, head=head, props=props, L=L, Akm=Akm,
                rake=rake, col=col, a=a_, b=b_)


def write_augmented(rupture_dir, out, new, G_):
    """Write the rupture set at rupture_dir to out with the ruptures new (each an array of subsection indices, in order)
    added after the original ones: indices.csv, properties.csv and average_slips.csv extended by NZSHM22's own formulas
    (see the module's description), every other file copied but the markers. Returns the new ruptures' magnitudes."""
    n, head, L, Akm, rake, a_, b_ = (G_[k] for k in ('n', 'head', 'L', 'Akm', 'rake', 'a', 'b'))
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(rupture_dir):
        src = os.path.join(rupture_dir, f)
        if os.path.isfile(src) and f not in REWRITTEN and f not in MARKERS:
            shutil.copy2(src, os.path.join(out, f))
    rk = np.radians(rake)
    with open(os.path.join(rupture_dir, 'indices.csv')) as fi, open(os.path.join(out, 'indices.csv'), 'w') as fo:
        shutil.copyfileobj(fi, fo)
        for k, s in enumerate(new):
            fo.write(f'{n + k},{len(s)},' + ','.join(str(int(i)) for i in s) + '\n')
    mags = []
    with open(os.path.join(rupture_dir, 'properties.csv')) as fi, open(os.path.join(out, 'properties.csv'), 'w') as fp, \
            open(os.path.join(rupture_dir, 'average_slips.csv')) as fs, open(os.path.join(out, 'average_slips.csv'), 'w') as fa:
        shutil.copyfileobj(fi, fp)
        shutil.copyfileobj(fs, fa)
        for k, s in enumerate(new):
            area_km2 = float(Akm[s].sum())
            m = a_ * math.log10(area_km2) + b_
            r_ = math.degrees(math.atan2(float(np.sum(Akm[s] * np.sin(rk[s]))), float(np.sum(Akm[s] * np.cos(rk[s])))))
            area_m2, length_m = area_km2 * 1e6, float(L[s].sum()) * 1e3
            row = {h_: '' for h_ in head}
            row.update({'Rupture Index': str(n + k), 'Magnitude': repr(m), 'Average Rake (degrees)': repr(r_),
                        'Area (m^2)': repr(area_m2), 'Length (m)': repr(length_m)})
            fp.write(','.join(row[h_] for h_ in head) + '\n')
            fa.write(f'{n + k},{repr(10.0 ** (1.5 * m + MOMENT_C) / (SHEAR * area_m2))}\n')
            mags.append(m)
    return np.asarray(mags)


def cut(rupture_dir, out, alpha=0.05, mmin=6.8, cfm_csv=None, timeframe=None, say=print):
    """Write the augmented rupture set to out (see the module's description); returns its record."""
    from make_solution import read_rupture_set
    t0 = time.time()
    if not 0.0 < alpha < 1.0:
        raise ValueError(f'alpha {alpha!r}: give a probability between 0 and 1')
    if marker(rupture_dir):
        raise ValueError(f'{rupture_dir} is already a junction-cut rupture set: cut the original')
    G_ = set_geometry(rupture_dir)
    feats, ns, pid, pname, ptr, idx, n, head, props, L, Akm, rake, col, a_, b_ = (G_[k] for k in (
        'feats', 'ns', 'pid', 'pname', 'ptr', 'idx', 'n', 'head', 'props', 'L', 'Akm', 'rake', 'col', 'a', 'b'))
    key, grid = densities(rupture_dir, cfm_csv, timeframe)
    pe = p_equal_fn(grid)
    # the junctions: consecutive entries of one rupture on different faults
    same = col[:-1] == col[1:]
    junc = np.flatnonzero(same & (pid[idx[:-1]] != pid[idx[1:]]))
    ka, kb = key[idx[junc]], key[idx[junc + 1]]
    import scipy.sparse as sp
    Mc = sp.csc_matrix((np.ones(len(idx), np.int32), (col, idx)), shape=(n, ns))   # ruptures x subsections
    Mc.data[:] = 1
    nuse = np.asarray(Mc.sum(0)).ravel()
    lock_cache = {}
    def locked(sa, sb):                                  # every rupture on one also on the other (either way)
        k_ = (min(sa, sb), max(sa, sb))
        if k_ not in lock_cache:
            co = int(Mc[:, sa].multiply(Mc[:, sb]).sum())
            lock_cache[k_] = co == nuse[sa] or co == nuse[sb]
        return lock_cache[k_]
    flag_pos = np.zeros(len(idx), bool)                  # a cut before entry i + 1
    pairs, flagged_sub = {}, {}
    for j, a, b in zip(junc, ka, kb):
        if a < 0 or b < 0:
            continue
        p = pe(a, b)
        sa, sb = int(idx[j]), int(idx[j + 1])
        fa, fb = sorted((pid[sa], pid[sb]))
        pairs.setdefault((fa, fb), []).append(p)
        if p < alpha and locked(sa, sb):
            flag_pos[j] = True
            flagged_sub[(min(sa, sb), max(sa, sb))] = (fa, fb, p)
    # the hash of each subsection set: a sum of random 64-bit keys (split_merge.find_triples' rule)
    hk = np.random.default_rng(20261126).integers(0, np.iinfo(np.int64).max, ns, dtype=np.int64).astype(np.uint64)
    hidx = hk[idx]
    with np.errstate(over='ignore'):
        cs = np.concatenate([[np.uint64(0)], np.cumsum(hidx, dtype=np.uint64)])
        existing = set((cs[ptr[1:]] - cs[ptr[:-1]]).tolist())
    ca = np.concatenate([[0.0], np.cumsum(Akm[idx])])
    rups = np.unique(col[np.flatnonzero(flag_pos)])
    new, seen = [], set()
    for r in rups:
        s0, s1 = int(ptr[r]), int(ptr[r + 1])
        cuts = [s0] + [int(i) + 1 for i in np.flatnonzero(flag_pos[s0:s1 - 1]) + s0] + [s1]
        for u in range(len(cuts) - 1):
            for v in range(u + 1, len(cuts)):
                lo, hi = cuts[u], cuts[v]
                if lo == s0 and hi == s1:
                    continue
                with np.errstate(over='ignore'):
                    h = int(cs[hi] - cs[lo])
                if h in existing or h in seen:
                    continue
                area = ca[hi] - ca[lo]
                if a_ * math.log10(area) + b_ < mmin:
                    continue
                seen.add(h)
                new.append(idx[lo:hi].copy())
    mags = write_augmented(rupture_dir, out, new, G_)
    mags = np.asarray(mags)
    fl_par = {}
    for (sa, sb), (fa, fb, p) in flagged_sub.items():
        fl_par.setdefault((fa, fb), []).append((sa, sb, p))
    flagged = sorted(((pname[a], pname[b], float(min(x[2] for x in v)), len(v)) for (a, b), v in fl_par.items()), key=lambda t: t[2])
    rec = dict(source=os.path.abspath(rupture_dir), alpha=float(alpha), mmin=float(mmin), base_ruptures=int(n),
               added=int(len(new)), junctions=int(len(pairs)), flagged=[list(t) for t in flagged], rule='p_equal < alpha and locked',
               densities='exact (cfm timeframe)' if timeframe else 'split normals', cfm_sliprates=cfm_csv,
               cfm_timeframe=timeframe, made=time.strftime('%Y-%m-%d %H:%M'))
    json.dump(rec, open(os.path.join(out, MARKER), 'w'), indent=1)
    hist = ', '.join(f'M{m0:.1f} {int(((mags >= m0) & (mags < m0 + 0.1)).sum())}'
                     for m0 in np.round(np.arange(np.floor(mmin * 10) / 10, 9.0, 0.1), 1) if ((mags >= m0) & (mags < m0 + 0.1)).any())
    lines = [f'junction cuts: {os.path.abspath(rupture_dir)} -> {os.path.abspath(out)} ({time.time() - t0:.0f}s)',
             f'   {len(pairs)} junctions between faults, {len(flagged)} flagged ({len(flagged_sub)} subsection pairs: p_equal < '
             f'{alpha:g}, {rec["densities"]}, and one side locked to the other); {len(rups):,} of {n:,} ruptures cross one',
             f'   {len(new):,} ruptures added (pieces not already in the set, M >= {mmin:g}), after the original {n:,}: {hist}',
             '   flagged: ' + '; '.join(f'{a} | {b} {p:.1e}' for a, b, p, _ in flagged[:20])]
    open(os.path.join(out, 'junction_cuts_report.txt'), 'w').write('\n'.join(lines + ['', 'flagged junctions (p_equal):']
                                                                           + [f'   {a} | {b}: {p:.3e} ({k} subsection pairs)' for a, b, p, k in flagged]) + '\n')
    for ln in lines:
        say(ln)
    return rec


def main():
    ap = argparse.ArgumentParser(description='Junction cuts: a rupture set with ruptures cut at slip-rate mismatches '
                                 '(see the module docstring).')
    ap.add_argument('rupture_dir', help='the OpenSHA rupture set (its ruptures/ folder, or the folder holding it)')
    ap.add_argument('--out', required=True, help='the augmented rupture set\'s folder (written; not named ruptures/ '
                    'inside a data folder, where it would be found as another rupture set)')
    ap.add_argument('--alpha', type=float, default=0.05, help='flag a junction when p_equal < alpha (default 0.05)')
    ap.add_argument('--mmin', type=float, default=6.8, help='leave out pieces below this magnitude (default 6.8)')
    ap.add_argument('--cfm-sliprates', required=True, help='the CFM\'s slip rates (cru_common.CFM_CSV), as cleaning')
    ap.add_argument('--cfm-timeframe', default=None, help='the timeframe-corrected slip rates (with their _pdfs.npz): '
                    'the exact densities; without it, each subsection\'s split normal')
    a = ap.parse_args()
    from cru_common import find_rupture_set
    rd = find_rupture_set(a.rupture_dir)
    if rd is None:
        raise SystemExit(f'{a.rupture_dir}: no OpenSHA rupture set there')
    try:
        cut(rd, a.out, a.alpha, a.mmin, a.cfm_sliprates, a.cfm_timeframe)
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == '__main__':
    main()
