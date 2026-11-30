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
import math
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


# ---- order-independent paths (2026-11-30, the user's request after the Wellington Fault's Tararua 1 case) ----------
# indices.csv lists a rupture's subsections in the builder's connection order, which need not be their order on the
# ground: the builder can jump past a short section and add it from the far side (Wellington Hutt Valley 5 -> Tararua 2
# -> Tararua 1, Tararua 1 lying between the two). A rupture whose listed order turns more than the limit is kept if some
# order of its pieces (each run of subsections on one fault, kept whole) runs end to end with every turn within it:
# each piece entered at its end nearest the previous piece's exit, each step either one of the rupture set's own jumps
# (pieces consecutive in the listing) or a trace-end gap of at most JMAX km (the builder's 15 km; traces lie on the
# fault planes, so a gap within it keeps the 3D distance within it too).
JMAX = 15.0
MAXNODES = 200_000                                       # search steps per rupture; beyond them it stays out (counted)


def _km(p, q):
    """Distance in km between (lon, lat) points, as _vec measures it."""
    c = math.cos(math.radians(0.5 * (p[1] + q[1])))
    return math.hypot((q[0] - p[0]) * 111.32 * c, (q[1] - p[1]) * 110.57)


def _dir(p, q):
    c = math.cos(math.radians(0.5 * (p[1] + q[1])))
    return ((q[0] - p[0]) * 111.32 * c, (q[1] - p[1]) * 110.57)


def _turn(u, v):
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu == 0 or nv == 0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (nu * nv)))))


def pieces(seq, E, pid):
    """A rupture's runs of subsections on one fault, in listed order: (start, end, first direction, last direction, number
    of subsections, the first subsection's trace ends, the last's), as listed (a run's own order sets its internal
    direction; a one-subsection run takes its trace order)."""
    runs, cur = [], [int(seq[0])]
    for s in seq[1:]:
        s = int(s)
        if pid[s] == pid[cur[-1]]:
            cur.append(s)
        else:
            runs.append(cur)
            cur = [s]
    runs.append(cur)
    out = []
    for r in runs:
        if len(r) == 1:
            a, b = tuple(E[r[0], 0]), tuple(E[r[0], 1])
            d = _dir(a, b)
            out.append((a, b, d, d, len(r), (a, b), (a, b)))
            continue
        ends = []
        for k, s in enumerate(r):
            t = r[k + 1] if k + 1 < len(r) else r[k - 1]
            d = [_km(E[s, i], E[t, j]) for i in (0, 1) for j in (0, 1)]
            near = int(np.argmin(d)) // 2                # this subsection's end nearest its neighbour
            ends.append((1 - near, near) if k + 1 < len(r) else (near, 1 - near))
        P0, P1 = tuple(E[r[0], ends[0][0]]), tuple(E[r[-1], ends[-1][1]])
        out.append((P0, P1, _dir(E[r[0], ends[0][0]], E[r[0], ends[0][1]]),
                    _dir(E[r[-1], ends[-1][0]], E[r[-1], ends[-1][1]]), len(r),
                    (tuple(E[r[0], 0]), tuple(E[r[0], 1])), (tuple(E[r[-1], 0]), tuple(E[r[-1], 1]))))
    return out


def path_ok(pcs, limit, jmax=JMAX, maxnodes=MAXNODES, jumps=None):
    """True if some order of the pieces runs end to end with every turn within limit (see above); False if none does;
    None if the search gave up after maxnodes steps. jumps: the rupture set's own jumps, as pairs of piece positions
    (default: consecutive pieces, as listed)."""
    k = len(pcs)
    if jumps is None:
        jumps = {(i, i + 1) for i in range(k - 1)}
    fwd = set(jumps)                                     # the builder's jumps, in the listing's direction
    jumps = fwd | {(j, i) for i, j in fwd}
    if k == 1:
        return True                                      # one fault's run: no transition between faults
    def state(i, o):                                     # (entry, exit, first direction, last direction)
        P0, P1, dF, dL = pcs[i][:4]
        return (P0, P1, dF, dL) if o == 0 else (P1, P0, (-dL[0], -dL[1]), (-dF[0], -dF[1]))
    S = {(i, o): state(i, o) for i in range(k) for o in (0, 1)}
    # the builder's chain as max_turns reads it: each piece's orientation in it (a run: its own order; one subsection:
    # entered at its end nearest the previous subsection, the chain's first left at its end nearest the next one), so
    # that the listed order, and its reverse, are among the orders tried
    succ = dict(fwd)
    pred = {j: i for i, j in fwd}
    lo = {}
    def near(A2, B2):                                    # the nearest pair of ends of two subsections: (a's, b's)
        d = [(_km(A2[x], B2[y]), x, y) for x in (0, 1) for y in (0, 1)]
        return min(d)[1:]
    for i in range(k):                                   # lo[i]: the orientations it may take in the chain
        if pcs[i][4] > 1:
            lo[i] = {0}
            continue
        o_in = o_out = None
        if i in pred:                                    # entered at its end nearest the previous subsection
            o_in = 0 if near(pcs[pred[i]][6], pcs[i][5])[1] == 0 else 1
        if i in succ:                                    # left at its end nearest the next one
            o_out = 0 if near(pcs[i][6], pcs[succ[i]][5])[0] == 1 else 1
        if o_in is not None and o_out is not None and o_in != o_out:
            lo[i] = {0, 1}                               # a spur (both neighbours at one end): either way, so that
        else:                                            # reversing the listing changes nothing
            lo[i] = {o_in if o_in is not None else o_out if o_out is not None else 0}
    nxt = {}
    for (i, oi), A_ in S.items():
        for j in range(k):
            if j == i:
                continue
            d0, d1 = _km(A_[1], pcs[j][0]), _km(A_[1], pcs[j][1])
            if (i, j) not in jumps and min(d0, d1) > jmax:   # a new jump: within jmax; the builder's: as it made them
                continue
            cand = {0 if d0 <= d1 else 1}                # entered at its end nearest this exit, or, along one of the
            if (i, j) in fwd and oi in lo[i]:            # builder's jumps, as the listing runs it (forwards or back)
                cand |= lo[j]
            if (j, i) in fwd and (1 - oi) in lo[i]:
                cand |= {1 - o for o in lo[j]}
            for oj in sorted(cand):
                if _turn(A_[3], S[(j, oj)][2]) <= limit:
                    nxt.setdefault((i, oi), []).append((j, oj))
    steps = [0]
    def dfs(cur, used):
        steps[0] += 1
        if steps[0] > maxnodes:
            raise TimeoutError
        if len(used) == k:
            return True
        for nx in nxt.get(cur, ()):
            if nx[0] not in used:
                used.add(nx[0])
                if dfs(nx, used):
                    return True
                used.discard(nx[0])
        return False
    try:
        return any(dfs((i, o), {i}) for i in range(k) for o in (0, 1))
    except TimeoutError:
        return None


def _geometry(rupture_dir):
    e0, e1, par = _ends(rupture_dir)
    from make_solution import read_rupture_set
    _, ptr, idx = read_rupture_set(rupture_dir)
    return np.stack([e0, e1], 1), np.unique(par, return_inverse=True)[1], ptr, idx


_GEOM = {}


def _load_geometry(rupture_dir):
    _GEOM[rupture_dir] = _geometry(rupture_dir)


def _rescue_chunk(args):
    rupture_dir, rups, limit = args
    if rupture_dir not in _GEOM:
        _load_geometry(rupture_dir)
    E, pid, ptr, idx = _GEOM[rupture_dir]
    return [path_ok(pieces(idx[ptr[r]:ptr[r + 1]], E, pid), limit) for r in rups]


def turn_filter(rupture_dir, limit, turns=None, workers=None):
    """The ruptures TURN_MAX leaves out: those whose listed order turns more than limit (max_turns) and that no order
    of their pieces runs within it (path_ok). Returns (bad mask, info: flagged, rescued, gave_up counts)."""
    tm, where = turns if turns is not None else max_turns(rupture_dir)
    flagged = np.flatnonzero(tm > limit)
    workers = workers or min(8, os.cpu_count() or 1)
    chunks = [(rupture_dir, c, limit) for c in np.array_split(flagged, max(1, workers * 4)) if len(c)]
    if workers > 1 and len(flagged) > 2000:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(workers, initializer=_load_geometry, initargs=(rupture_dir,)) as pool:
            res = [v for part in pool.map(_rescue_chunk, chunks) for v in part]
    else:
        res = [v for c in chunks for v in _rescue_chunk(c)]
    res = np.array([2 if v is None else int(v) for v in res], np.int8)
    bad = np.zeros(len(tm), bool)
    bad[flagged[res != 1]] = True
    return bad, dict(flagged=len(flagged), rescued=int((res == 1).sum()), gave_up=int((res == 2).sum()))


def report(rupture_dir, limit, say=print, mags=None, turns=None):
    """The ruptures a limit leaves out (turn_filter), by magnitude and by the faults where they turn. Returns the mask."""
    tm, where = turns if turns is not None else max_turns(rupture_dir)
    _, _, par = _ends(rupture_dir)
    bad, inf = turn_filter(rupture_dir, limit, turns=(tm, where))
    say(f'   ruptures turning more than {limit:g} degrees in their listed order: {inf["flagged"]:,}; kept by an order of '
        f'their pieces that turns within it (path_ok: the builder\'s jumps or trace gaps within {JMAX:g} km): '
        f'{inf["rescued"]:,}' + (f'; search gave up on {inf["gave_up"]:,} (left out)' if inf['gave_up'] else ''))
    say(f'   ruptures left out: {int(bad.sum()):,} of {len(tm):,} ({bad.mean():.1%})')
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
