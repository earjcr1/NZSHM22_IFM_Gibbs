#!/usr/bin/env python3
"""Each rupture's sharpest turn, in degrees (TURN_MAX, 2026-11-30, the user's request: a post-hoc filter on the rupture set).

A rupture runs through its subsections in the order indices.csv lists them. Each subsection is taken as the straight
line between its trace's ends, travelled from the end where the rupture enters it to the end where it leaves. At every
transition from one subsection to the next, the rupture turns by the angle between their two directions (0: straight
on, 180: doubling back); its turn is the largest. Only the faults' orientations count (the user, 2026-11-30): the jump's
own azimuth is not tested. Conjugate faults co-rupturing turn about 120; TURN_MAX = 150 (the user's choice, halfway to
180) leaves out ruptures that double back. Horizontal angles, from the traces' ends on a local flat projection.

Directions do not rest on the order the traces were digitized in (which flips, e.g. where a fault's dip direction does):
a subsection's direction comes from its own fault's run of subsections where it has one (in at the end it shares with
the one before, out at the end it shares with the one after); a fault the rupture visits for a single subsection is
entered at the end facing the previous fault (or, if the rupture starts there, left at the end facing the next one).
The ends nearest across a jump are used for nothing else: the rupture set links dipping faults in 3D, so the nearest
trace ends need not be where the rupture crosses.

    python tools/rupture_turns.py RUPTURE_DIR [--limit 150]    # the report: how many ruptures, where they turn
"""
import argparse
import json
import os
import sys

import numpy as np

def _ends(rupture_dir):
    """Each subsection's trace ends (lon, lat) and parent fault."""
    F = json.load(open(os.path.join(rupture_dir, 'fault_sections.geojson')))['features']
    e0, e1 = np.zeros((len(F), 2)), np.zeros((len(F), 2))
    for k, f in enumerate(F):
        g = f['geometry']
        ll = np.array(g['coordinates'] if g['type'] == 'LineString' else [q for l in g['coordinates'] for q in l])[:, :2]
        e0[k], e1[k] = ll[0], ll[-1]
    return e0, e1, np.array([f['properties']['ParentName'] for f in F])


def _vec(p, q):
    """km east and north from p to q (lon, lat rows), flat at their mean latitude."""
    c = np.cos(np.radians(0.5 * (p[..., 1] + q[..., 1])))
    return np.stack([(q[..., 0] - p[..., 0]) * 111.32 * c, (q[..., 1] - p[..., 1]) * 110.57], -1)


def _angle(u, v):
    """The angle between two vectors, degrees (0: the same way, 180: opposite)."""
    cu = np.einsum('ij,ij->i', u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
    return np.degrees(np.arccos(np.clip(cu, -1.0, 1.0)))


def max_turns(rupture_dir, chunk=4_000_000):
    """Each rupture's sharpest turn (degrees; 0 for a rupture of one subsection) and, per rupture, where it happens:
    (subsection a, subsection b).

    Each subsection's direction along the rupture comes from its own fault's run of subsections where it has one (it
    shares an end with its neighbour on the same fault: in at the end shared with the one before, out at the end shared
    with the one after); a fault the rupture visits for a single subsection is entered at the end facing the previous
    fault (or, if the rupture starts there, left at the end facing the next one). The ends nearest across a jump are not
    used otherwise: the rupture set links dipping faults in 3D, so the nearest trace ends need not be where it crosses."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_solution import read_rupture_set
    e0, e1, par = _ends(rupture_dir)
    pid = np.unique(par, return_inverse=True)[1]
    E = np.stack([e0, e1], 1)                         # subsection x end x (lon, lat)
    _, ptr, idx = read_rupture_set(rupture_dir)
    nr, n = len(ptr) - 1, len(idx)
    rup = np.repeat(np.arange(nr), np.diff(ptr))
    pairs = np.flatnonzero(rup[:-1] == rup[1:])       # transition p: position q = pairs[p] -> q + 1, in one rupture
    same = pid[idx[pairs]] == pid[idx[pairs + 1]]     # within one fault's run of subsections
    XA = np.zeros(len(pairs), np.int8)
    EB = np.zeros(len(pairs), np.int8)
    for s in range(0, len(pairs), chunk):             # the nearest pair of ends at every transition
        k = pairs[s:s + chunk]
        a, b = idx[k], idx[k + 1]
        d = np.stack([np.linalg.norm(_vec(E[a, i], E[b, j]), axis=1) for i in (0, 1) for j in (0, 1)], 1)
        m = np.argmin(d, 1)
        XA[s:s + len(k)], EB[s:s + len(k)] = m // 2, m % 2
    # each position's exit end: from the same fault's next subsection, else from the same fault's previous one, else
    # (a one-subsection visit) the end opposite the one facing the previous fault, else the end facing the next fault
    has_next_same = np.zeros(n, bool); nxt_xa = np.zeros(n, np.int8)
    has_prev_same = np.zeros(n, bool); prv_eb = np.zeros(n, np.int8)
    has_prev = np.zeros(n, bool); prev_eb = np.zeros(n, np.int8)
    has_next = np.zeros(n, bool); next_xa = np.zeros(n, np.int8)
    q = pairs
    has_next[q] = True; next_xa[q] = XA
    has_prev[q + 1] = True; prev_eb[q + 1] = EB
    has_next_same[q[same]] = True; nxt_xa[q[same]] = XA[same]
    has_prev_same[q[same] + 1] = True; prv_eb[q[same] + 1] = EB[same]
    exit_ = np.where(has_next_same, nxt_xa, np.where(has_prev_same, 1 - prv_eb, np.where(has_prev, 1 - prev_eb, next_xa)))
    entry = 1 - exit_
    T = np.zeros(len(pairs), np.float32)
    for s in range(0, len(pairs), chunk):
        k = pairs[s:s + chunk]
        a, b = idx[k], idx[k + 1]
        A_in, A_out = E[a, entry[k]], E[a, exit_[k]]
        B_in, B_out = E[b, entry[k + 1]], E[b, exit_[k + 1]]
        T[s:s + len(k)] = _angle(_vec(A_in, A_out), _vec(B_in, B_out))
    out = np.zeros(nr)
    np.maximum.at(out, rup[pairs], T)
    where = np.full((nr, 2), -1, np.int64)
    order = np.lexsort((T, rup[pairs]))               # by rupture, then turn: each rupture's last is its worst
    last = order[np.r_[np.flatnonzero(np.diff(rup[pairs][order])), len(order) - 1]] if len(order) else order
    where[rup[pairs][last]] = np.c_[idx[pairs[last]], idx[pairs[last] + 1]]
    return out, where


def report(rupture_dir, limit, say=print, mags=None, turns=None):
    """The ruptures a limit leaves out, by magnitude and by the faults where they turn. Returns the mask over it."""
    tm, where = turns if turns is not None else max_turns(rupture_dir)
    _, _, par = _ends(rupture_dir)
    bad = tm > limit
    say(f'   ruptures turning more than {limit:g} degrees: {int(bad.sum()):,} of {len(tm):,} ({bad.mean():.1%})')
    if mags is not None:
        MR = [0, 6.8, 7.3, 7.8, 8.3, 99]
        say('   by magnitude: ' + '; '.join(f'M{lo:g}-{hi:g}: {int(np.sum(bad & (mags >= lo) & (mags < hi))):,} of '
                                            f'{int(np.sum((mags >= lo) & (mags < hi))):,}' for lo, hi in zip(MR[:-1], MR[1:])
                                            if np.any((mags >= lo) & (mags < hi))).replace('M0-', 'M<').replace('-99', '+'))
    from collections import Counter
    c = Counter((par[a], par[b]) for a, b in where[bad])
    say('   where they turn most (each rupture\'s sharpest turn, from fault to fault): ' + '; '.join(
        f'{pa} -> {pb} {n:,}' for (pa, pb), n in c.most_common(12)))
    return bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('rupture_dir')
    ap.add_argument('--limit', type=float, default=150.0)
    a = ap.parse_args()
    pm = os.path.join(a.rupture_dir, 'properties.csv')
    mags = np.loadtxt(pm, delimiter=',', skiprows=1)[:, 1] if os.path.exists(pm) else None
    report(a.rupture_dir, a.limit, mags=mags)
