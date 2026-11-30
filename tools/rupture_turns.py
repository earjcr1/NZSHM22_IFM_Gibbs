#!/usr/bin/env python3
"""Each rupture's sharpest turn, in degrees (TURN_MAX, 2026-11-30, the user's request: a post-hoc filter on the rupture set).

A rupture runs through its subsections in the order indices.csv lists them. Each subsection is taken as the straight
line between its trace's ends, travelled from the end where the rupture enters it to the end where it leaves. At every
transition from one subsection to the next, the rupture turns by the angle between their two directions (0: straight
on, 180: doubling back); its turn is the largest. A gap between faults longer than JAZ (5 km, in 3D from the down-dip
edge at the end left to the one at the end entered) is a leg of the path, so the turns onto and off it count too (the
user, 2026-11-30); a shorter one may take any azimuth. Conjugate faults
co-rupturing turn about 120; TURN_MAX = 150 (the user's choice, halfway to 180) leaves out ruptures that double back.
Horizontal angles, from the traces' ends in NZTM. A rupture whose listed order fails may still be kept with its isolated
subsections walked the other way (listed_ok) or by walking its fault units (unit_ok), since the listing need not follow
the ground; those two also hold every jump to JMAX (15 km, in 3D, edge to edge), while the listed order as read keeps
the builder's own jumps.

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
import re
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


def _angle(u, v):
    """The angle between two vectors, degrees (0: the same way, 180: opposite)."""
    cu = np.einsum('ij,ij->i', u, v) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
    return np.degrees(np.arccos(np.clip(cu, -1.0, 1.0)))


# ---- 3D (the user, 2026-11-30: every jump distance in 3D, OpenSHA's measure, never along the traces) -------------------
# Each subsection is a planar fault surface: its trace's two ends at the surface (every UpDepth is 0 at 927k) and the same
# two points moved down-dip to LowDepth, LowDepth / tan(dip) towards DipDir; each end has a down-dip edge. A jump's length
# is the 3D distance between the edge at the end the walk leaves one subsection by and the edge at the end it enters the
# next by (edge_dist; the user, 2026-11-30, after the surfaces' least distance let a walk enter a fault at its far end
# untested). Coordinates are NZTM kilometres, for distances and directions alike.
_TF = None


def _nztm_km(lonlat):
    """(lon, lat) rows -> NZTM (EPSG:2193) km."""
    global _TF
    if _TF is None:
        from pyproj import Transformer
        _TF = Transformer.from_crs('EPSG:4326', 'EPSG:2193', always_xy=True)
    ll = np.asarray(lonlat, float)
    x, y = _TF.transform(ll[..., 0], ll[..., 1])
    return np.stack([np.asarray(x) / 1000.0, np.asarray(y) / 1000.0], -1)


def _surfaces(rupture_dir, E):
    """Each subsection's surface as four 3D corners (km; z down negative): top ends E[s, 0], E[s, 1], then the bottom
    ends below them, moved LowDepth / tan(dip) towards DipDir."""
    F = json.load(open(os.path.join(rupture_dir, 'fault_sections.geojson')))['features']
    Q = np.zeros((len(F), 4, 3))
    for s, f in enumerate(F):
        p = f['properties']
        up, lo = float(p.get('UpDepth', 0.0) or 0.0), float(p['LowDepth'])
        dip, dd = math.radians(float(p['DipDeg'])), math.radians(float(p['DipDir']))
        u = np.array([math.sin(dd), math.cos(dd)])
        cot = 0.0 if abs(math.cos(dip)) < 1e-12 else math.cos(dip) / math.sin(dip)
        for c, (e, z) in enumerate(((0, up), (1, up), (1, lo), (0, lo))):
            Q[s, c, :2] = E[s, e] + u * z * cot
            Q[s, c, 2] = -z
    return Q


def _seg_seg(p1, q1, p2, q2):
    """Squared distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= 1e-18 and e <= 1e-18:
        return r @ r
    if a <= 1e-18:
        s, t = 0.0, min(max(f / e, 0.0), 1.0)
    else:
        c = d1 @ r
        if e <= 1e-18:
            t, s = 0.0, min(max(-c / a, 0.0), 1.0)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > 1e-18 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t, s = 1.0, min(max((b - c) / a, 0.0), 1.0)
    v = (p1 + d1 * s) - (p2 + d2 * t)
    return v @ v


_ED = {}


def edge_dist(Q, i, ei, j, ej):
    """The 3D distance (km) between subsection i's down-dip edge at its end ei (0 or 1) and subsection j's at its end ej
    (Q: _surfaces; end 0's edge is corners 0-3, end 1's corners 1-2), cached."""
    if i == j and ei == ej:
        return 0.0
    held = _ED.get(id(Q))
    if held is None or held[0] is not Q:              # a new Q (holding Q keeps its id from being reused while cached)
        held = _ED[id(Q)] = (Q, {})
    c = held[1]
    key = (i, ei, j, ej) if (i, ei) <= (j, ej) else (j, ej, i, ei)
    if key not in c:
        ea = (Q[i, 0], Q[i, 3]) if ei == 0 else (Q[i, 1], Q[i, 2])
        eb = (Q[j, 0], Q[j, 3]) if ej == 0 else (Q[j, 1], Q[j, 2])
        c[key] = math.sqrt(max(_seg_seg(ea[0], ea[1], eb[0], eb[1]), 0.0))
    return c[key]

JAZ = 5.0                                                # jumps longer than this (km, in 3D, end edge to end edge) are legs of the path (the user, 2026-11-30:
                                                         # 1 m tried the same evening; digitization offsets of tens of metres
                                                         # between abutting traces then removed most of the southern Alpine Fault)
JMAX = 15.0                                              # every jump at most this (km, in 3D, end edge to end edge): OpenSHA's
                                                         # 15 km, on the listed order too (the user, 2026-11-30)


def max_turns(rupture_dir, chunk=4_000_000, jaz=JAZ, jmax=None, per_pair=False):
    """Each rupture's sharpest turn (degrees; 0 for a rupture of one subsection) and, per rupture, where it happens:
    (subsection a, subsection b).

    Each subsection's direction along the rupture comes from its own fault's run of subsections where it has one (it
    shares an end with its neighbour on the same fault: in at the end shared with the one before, out at the end shared
    with the one after); a fault the rupture visits for a single subsection is entered at the end facing the previous
    fault (or, if the rupture starts there, left at the end facing the next one). A jump between faults longer than jaz km
    (in 3D, from the down-dip edge at the end it leaves by to the one at the end it enters by, edge_dist) is a leg of
    the path, its direction from the exit
    end to the entry end: the turns onto and off it count too (None: jumps not tested); a jump longer than jmax km in 3D
    counts as 180 (None, the default: no limit; the listed order's jumps are the builder's own, the user, 2026-11-30).
    Directions in NZTM km.
    This is the listed order only (test 1); turn_filter tries the others (listed_ok, unit_ok).
    per_pair (turn_pieces.py, 2026-12-01): every transition instead, dict(pairs: position q of each (q -> q + 1 in
    indices.csv's flattened list, within one rupture), T: its turn, D3: its jump in 3D (0 within a fault's run), same:
    whether both subsections are on one fault)."""
    E, pid, ptr, idx, _, _, Q = _geometry(rupture_dir)   # subsection x end x NZTM km; the surfaces
    nr, n = len(ptr) - 1, len(idx)
    rup = np.repeat(np.arange(nr), np.diff(ptr))
    pairs = np.flatnonzero(rup[:-1] == rup[1:])       # transition p: position q = pairs[p] -> q + 1, in one rupture
    same = pid[idx[pairs]] == pid[idx[pairs + 1]]     # within one fault's run of subsections
    XA = np.zeros(len(pairs), np.int8)
    EB = np.zeros(len(pairs), np.int8)
    for s in range(0, len(pairs), chunk):             # the nearest pair of ends at every transition
        k = pairs[s:s + chunk]
        a, b = idx[k], idx[k + 1]
        d = np.stack([np.linalg.norm(E[b, j] - E[a, i], axis=1) for i in (0, 1) for j in (0, 1)], 1)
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
    D3 = np.zeros(len(pairs))                         # each jump between faults: its length in 3D, edge to edge
    xp = np.flatnonzero(~same)
    if len(xp):
        q_ = pairs[xp]
        ab = np.c_[idx[q_], exit_[q_], idx[q_ + 1], entry[q_ + 1]]
        u_, inv_ = np.unique(ab, axis=0, return_inverse=True)
        D3[xp] = np.array([edge_dist(Q, int(i), int(ei), int(j), int(ej)) for i, ei, j, ej in u_])[np.ravel(inv_)]
    T = np.zeros(len(pairs), np.float32)
    for s in range(0, len(pairs), chunk):
        k = pairs[s:s + chunk]
        a, b = idx[k], idx[k + 1]
        A_in, A_out = E[a, entry[k]], E[a, exit_[k]]
        B_in, B_out = E[b, entry[k + 1]], E[b, exit_[k + 1]]
        dA, dB = A_out - A_in, B_out - B_in
        T_ = _angle(dA, dB)
        d3 = D3[s:s + len(k)]
        if jaz is not None:                           # a jump longer than jaz km in 3D: the turns onto and off it as well
            J = B_in - A_out
            long_ = (~same[s:s + len(k)]) & (d3 > jaz)
            if long_.any():
                T_[long_] = np.maximum(T_[long_], np.maximum(_angle(dA[long_], J[long_]), _angle(J[long_], dB[long_])))
        if jmax is not None:                          # a jump longer than jmax km in 3D: out (180, beyond any limit)
            T_[(~same[s:s + len(k)]) & (d3 > jmax)] = 180.0
        T[s:s + len(k)] = T_
    if per_pair:
        return dict(pairs=pairs, T=T, D3=D3, same=same)
    out = np.zeros(nr)
    np.maximum.at(out, rup[pairs], T)
    where = np.full((nr, 2), -1, np.int64)
    order = np.lexsort((T, rup[pairs]))               # by rupture, then turn: each rupture's last is its worst
    last = order[np.r_[np.flatnonzero(np.diff(rup[pairs][order])), len(order) - 1]] if len(order) else order
    where[rup[pairs][last]] = np.c_[idx[pairs[last]], idx[pairs[last] + 1]]
    return out, where


# ---- fault units (2026-11-30, the user's rule) --------------------------------------------------------------------------
# indices.csv lists a rupture's subsections in the builder's connection order, which need not be their order on the
# ground: the builder can jump past a short section and add it from the far side (Wellington Hutt Valley 5 -> Tararua 2
# -> Tararua 1, Tararua 1 lying between the two). A rupture whose listed order passes as it stands (max_turns; no jump
# limit there, its jumps being the builder's own: the user, 2026-11-30) is kept. Otherwise its subsections are grouped into fault units (unit_name: a fault's
# numbered segments, 'Wellington Hutt Valley: 1-5', 'Wellington: Tararua 1-3', 'Caswell High 1-10'), each unit's
# subsections sorted along the unit's own strike and walked as one, the units kept in their listed order (first
# appearance, or last appearance: a unit split by another, Caswell High 9 > Central Wedge > Caswell High 10, has two
# listed orders, one per reading direction; the user, 2026-11-30) and each walked forward or back as a whole (the user's #4 at the unit level: no other reordering). Before
# that, the listed order is tried again with each isolated subsection (a fault visited for one subsection) walked either
# way (listed_ok; the user, 2026-11-30). In both, it is kept if some choice of directions runs end to end with every
# step within the rules:
#  - from subsection to subsection, the turn between their directions within the limit;
#  - a jump longer than JAZ (5 km, in 3D from the down-dip edge it leaves by to the one it enters by) is a leg of the
#    path, from the exit end to the entry end, the turns onto it and off it within the limit too; a shorter one may take any azimuth;
#  - every jump at most JMAX km in 3D, edge to edge (OpenSHA's 15 km; in these two tests only).

def _km(p, q):
    """Horizontal distance in km between points in NZTM km (for sorting and display; jump lengths are edge_dist's)."""
    return math.hypot(q[0] - p[0], q[1] - p[1])


def _dir(p, q):
    return (q[0] - p[0], q[1] - p[1])


def _turn(u, v):
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu == 0 or nv == 0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (nu * nv)))))


def unit_name(name):
    """A parent fault section's unit: its name without trailing segment numbers ('Wellington Hutt Valley: 2' ->
    'Wellington Hutt Valley', 'Wellington: Tararua 1' -> 'Wellington: Tararua', 'Caswell High 4' -> 'Caswell High',
    'South Wedge 3-6-10' -> 'South Wedge', 'Waimarama 3 & 4' -> 'Waimarama'); named sections stay apart ('Alpine: George
    to Jacksons', 'Wellington: Pahiatua')."""
    n = str(name).strip()
    n = re.sub(r'(\s+(\d+[A-Za-z]?|\d+(-\d+)+|&|and))+$', '', n).strip()
    return n.rstrip(':').strip() or str(name).strip()


def listed_runs(seq, E, pid):
    """The rupture's runs of subsections on one fault, in listed order, each as its subsections (start, end, subsection)
    walked as listed (a run's own order sets its direction: in at the end it shares with the one before, out at the end
    it shares with the one after); a one-subsection run in its trace's order (listed_ok tries it both ways)."""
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
            out.append([(tuple(E[r[0], 0]), tuple(E[r[0], 1]), r[0], 0, 1)])
            continue
        segs = []
        for k, s in enumerate(r):
            t = r[k + 1] if k + 1 < len(r) else r[k - 1]
            d = [_km(E[s, i], E[t, j]) for i in (0, 1) for j in (0, 1)]
            near = int(np.argmin(d)) // 2                # this subsection's end nearest its neighbour
            i0, i1 = (1 - near, near) if k + 1 < len(r) else (near, 1 - near)
            segs.append((tuple(E[s, i0]), tuple(E[s, i1]), s, i0, i1))
        out.append(segs)
    return out


def _rev(segs):
    """A walk backwards: the subsections in reverse order, each walked the other way."""
    return [(b, a, s, eb, ea) for a, b, s, ea, eb in segs[::-1]]


def listed_ok(seq, E, pid, limit, Q, jaz=JAZ, jmax=JMAX):
    """Whether the listed order passes with each isolated subsection (a one-subsection run) walked either way: every turn
    within limit, every jump over jaz km in 3D a leg whose turns on and off are within it, and every jump within jmax km
    in 3D (the user, 2026-11-30: OpenSHA's 15 km; edge_dist). Q: the surfaces (_surfaces)."""
    R_ = listed_runs(seq, E, pid)
    for segs in R_:
        if not all(step_ok(p, q, limit, Q, jaz, jmax) for p, q in zip(segs[:-1], segs[1:])):
            return False
    opts = [[segs, _rev(segs)] if len(segs) == 1 else [segs] for segs in R_]
    reach = set(range(len(opts[0])))
    for k in range(1, len(opts)):
        reach = {o for o in range(len(opts[k]))
                 if any(step_ok(opts[k - 1][p][-1], opts[k][o][0], limit, Q, jaz, jmax) for p in reach)}
        if not reach:
            return False
    return True


def unit_runs(seq, E, uid, last=False):
    """The rupture's units in listed order (first appearance; last=True: last appearance): for each, (unit id, its
    subsections sorted along the unit's strike, each as (start, end, subsection, start's end index, end's end index)
    pointing along it, in NZTM km)."""
    order, mem = [], {}
    for s in seq:
        u = int(uid[s])
        if u not in mem:
            order.append(u)
            mem[u] = []
        mem[u].append(int(s))
    if last:
        order = list(dict.fromkeys(int(uid[s]) for s in seq[::-1]))[::-1]
    out = []
    for u in order:
        ss = mem[u]
        o = E[ss[0], 0]
        P = np.array([_dir(o, E[s, e]) for s in ss for e in (0, 1)])
        ax_ = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0] if len(P) > 2 else np.subtract(*P[::-1])
        proj = lambda p: float(np.dot(_dir(o, p), ax_))
        segs = []
        for s in sorted(ss, key=lambda s_: proj(E[s_, 0]) + proj(E[s_, 1])):
            a, b = tuple(E[s, 0]), tuple(E[s, 1])
            segs.append((a, b, s, 0, 1) if proj(b) >= proj(a) else (b, a, s, 1, 0))
        out.append((u, segs))
    return out


def step_ok(a, b, limit, Q, jaz=JAZ, jmax=JMAX):
    """Whether the walk may go from subsection a to subsection b (each (start, end, subsection, start's end index, end's
    end index)): the turn between them within limit; the jump, in 3D from the edge at a's exit end to the edge at b's entry
    end (edge_dist), within jmax; and a jump over jaz a leg, from a's exit end to b's entry end, whose turns on and off
    are within limit too."""
    dA, dB = _dir(a[0], a[1]), _dir(b[0], b[1])
    if _turn(dA, dB) > limit:
        return False
    g = edge_dist(Q, a[2], a[4], b[2], b[3])
    if g > jmax:
        return False
    if g > jaz:
        J = _dir(a[1], b[0])
        if _turn(dA, J) > limit or _turn(J, dB) > limit:
            return False
    return True


def unit_ok(seq, E, uid, limit, Q, jaz=JAZ, jmax=JMAX, want_path=False):
    """Whether some choice of directions for the rupture's units, in first- or last-appearance order (unit_runs), walks
    end to end within the rules above. want_path: the walk found instead (a list of (unit id, reversed, its subsections
    as walked)), or None."""
    U = unit_runs(seq, E, uid)
    got = _unit_walk(U, limit, Q, jaz, jmax, want_path)
    if not got:
        U2 = unit_runs(seq, E, uid, last=True)
        if [u for u, _ in U2] != [u for u, _ in U]:
            got = _unit_walk(U2, limit, Q, jaz, jmax, want_path)
    return got if want_path else bool(got)


def _unit_walk(U, limit, Q, jaz, jmax, want_path):
    """unit_ok for one order of the units."""
    for _, segs in U:                                    # within a unit: the same whichever way it is walked
        if not all(step_ok(p, q, limit, Q, jaz, jmax) for p, q in zip(segs[:-1], segs[1:])):
            return None if want_path else False
    walks = [(segs, _rev(segs)) for _, segs in U]
    back = [{0: None, 1: None}]                          # each unit's directions reachable, and from which
    for k in range(1, len(U)):
        nxt = {}
        for o in (0, 1):
            for p in back[-1]:
                if step_ok(walks[k - 1][p][-1], walks[k][o][0], limit, Q, jaz, jmax):
                    nxt[o] = p
                    break
        if not nxt:
            return None if want_path else False
        back.append(nxt)
    if not want_path:
        return True
    o, path = next(iter(back[-1])), []
    for k in range(len(U) - 1, -1, -1):
        path.append((U[k][0], bool(o), walks[k][o]))
        o = back[k][o]
    return path[::-1]


def _geometry(rupture_dir):
    """(E: subsection x end x NZTM km, pid: parent ids, ptr, idx: indices.csv, uid: fault-unit ids, units: their names,
    Q: the subsections' surfaces in 3D, _surfaces)."""
    e0, e1, par = _ends(rupture_dir)
    from make_solution import read_rupture_set
    _, ptr, idx = read_rupture_set(rupture_dir)
    names, uid = np.unique([unit_name(p_) for p_ in par], return_inverse=True)
    E = _nztm_km(np.stack([e0, e1], 1))
    return E, np.unique(par, return_inverse=True)[1], ptr, idx, uid, names, _surfaces(rupture_dir, E)


_GEOM = {}


def _load_geometry(rupture_dir):
    _GEOM[rupture_dir] = _geometry(rupture_dir)


def keep_code(seq, E, pid, uid, limit, Q):
    """2 if the listed order passes with isolated subsections either way (listed_ok), 1 if the unit walk does (unit_ok),
    0 if neither (the rupture is left out)."""
    return 2 if listed_ok(seq, E, pid, limit, Q) else 1 if unit_ok(seq, E, uid, limit, Q) else 0


def _rescue_chunk(args):
    rupture_dir, rups, limit = args
    if rupture_dir not in _GEOM:
        _load_geometry(rupture_dir)
    E, pid, ptr, idx, uid, _, Q = _GEOM[rupture_dir]
    return [keep_code(idx[ptr[r]:ptr[r + 1]], E, pid, uid, limit, Q) for r in rups]


def turn_filter(rupture_dir, limit, turns=None, workers=None):
    """The ruptures TURN_MAX leaves out: those whose listed order turns more than limit (max_turns, every gap a leg), that
    no choice of directions for their isolated subsections brings within it (listed_ok), and whose fault units walk within
    it in no choice of directions (unit_ok). Returns (bad mask, info: flagged, kept by listed_ok, kept by unit_ok)."""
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
    res = np.array(res, np.int8)
    bad = np.zeros(len(tm), bool)
    bad[flagged[res == 0]] = True
    return bad, dict(flagged=len(flagged), listed=int((res == 2).sum()), units=int((res == 1).sum()),
                     rescued=int((res > 0).sum()))


def report(rupture_dir, limit, say=print, mags=None, turns=None):
    """The ruptures a limit leaves out (turn_filter), by magnitude and by the faults where they turn. Returns the mask."""
    tm, where = turns if turns is not None else max_turns(rupture_dir)
    _, _, par = _ends(rupture_dir)
    bad, inf = turn_filter(rupture_dir, limit, turns=(tm, where))
    say(f'   ruptures turning more than {limit:g} degrees in their listed order (every gap over {JAZ:g} km a leg): '
        f'{inf["flagged"]:,}; kept with their isolated subsections walked the other way (listed_ok): {inf["listed"]:,}; '
        f'kept by walking their fault units in listed order (first or last appearance), each unit either way (unit_ok); '
        f'in those two, every gap within {JMAX:g} km: {inf["units"]:,}')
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
