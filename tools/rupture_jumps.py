#!/usr/bin/env python3
"""Each rupture's largest jump between faults, measured trace to trace (TRACE_JUMP_MAX, 2026-11-26, the user's request).

A rupture's jumps are where its section list (indices.csv) changes parent fault. A jump's distance is the horizontal
distance between the two faults' traces over the subsections the rupture uses on either side: the smallest distance
between any subsection of the one cluster and any of the next. The traces are polylines sampled every 0.05 km on a
sphere of radius 6371 km, so a distance is good to about 0.03 km.

NZSHM22's rupture sets limit jumps to 15 km in 3D, between the faults' surfaces. Faults that dip toward each other can
then link with traces much further apart: at 630,000 ruptures, 231 links pass at 15-47.5 km trace to trace, all within
15 km in 3D. With TRACE_JUMP_MAX = 15, cleaning leaves out every rupture with a jump over 15 km trace to trace
(preliminaries.py --trace-jump-max), written as 0 like the penalised ruptures.

    python tools/rupture_jumps.py RUPTURE_DIR [--limit 15]    # the report: how many ruptures, which links
"""
import argparse
import json
import os
import sys

import numpy as np

R_EARTH = 6371.0
STEP = 0.05


def _xyz(ll):
    lo, la = np.radians(ll[:, 0]), np.radians(ll[:, 1])
    return R_EARTH * np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def max_jumps(rupture_dir):
    """Each rupture's largest jump, trace to trace (km; 0 for a rupture on one fault), and the jumps over 0 km as
    a dict {(parent a, parent b): [(rupture, km), ...]} keyed by the rupture's largest jump only."""
    from scipy.spatial import cKDTree
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from make_solution import read_rupture_set
    F = json.load(open(os.path.join(rupture_dir, 'fault_sections.geojson')))['features']
    parent = np.array([f['properties']['ParentName'] for f in F])
    pid = np.array([f['properties']['ParentID'] for f in F])
    pts = []
    for f in F:
        g = f['geometry']
        ll = np.array(g['coordinates'] if g['type'] == 'LineString' else [q for l in g['coordinates'] for q in l])[:, :2]
        P = _xyz(ll)
        pts.append(np.vstack([p0 + np.linspace(0, 1, max(2, int(np.ceil(np.linalg.norm(p1 - p0) / STEP)) + 1))[:, None] * (p1 - p0)
                              for p0, p1 in zip(P[:-1], P[1:])]))
    trees, cache = {}, {}

    def dist(i, j):
        k = (i, j) if i < j else (j, i)
        if k not in cache:
            if k[1] not in trees:
                trees[k[1]] = cKDTree(pts[k[1]])
            cache[k] = float(trees[k[1]].query(pts[k[0]])[0].min())
        return cache[k]

    _, ptr, idx = read_rupture_set(rupture_dir)
    ptr, idx = np.asarray(ptr), np.asarray(idx)
    nr = len(ptr) - 1
    rup = np.repeat(np.arange(nr), np.diff(ptr))
    c0, c1 = idx[:-1], idx[1:]
    J = (rup[:-1] == rup[1:]) & (pid[c0] != pid[c1])
    jd = np.array([dist(int(i), int(j)) for i, j in zip(c0[J], c1[J])]) if J.any() else np.zeros(0)
    out = np.zeros(nr)
    np.maximum.at(out, rup[:-1][J], jd)
    # the consecutive pair is the jump's usual closest pair; where a cluster holds a closer one, the cluster minimum
    # decides (it can only lower a jump), so only ruptures whose consecutive-pair jump is large need it
    links = {}
    for r in np.flatnonzero(out > 0):
        s = idx[ptr[r]:ptr[r + 1]]
        cl = np.split(s, np.flatnonzero(pid[s][1:] != pid[s][:-1]) + 1)
        worst, wl = 0.0, None
        for A, B in zip(cl[:-1], cl[1:]):
            d = dist(int(A[-1]), int(B[0]))
            if d > 5.0:                                  # under 5 km a closer pair cannot matter for any limit of interest
                d = min(dist(int(i), int(j)) for i in A for j in B)
            if d > worst:
                worst, wl = d, tuple(sorted((parent[A[0]], parent[B[0]])))
        out[r] = worst
        links.setdefault(wl, []).append((int(r), worst))
    return out, links


def report(rupture_dir, limit, say=print, mags=None, jumps=None):
    """The ruptures a limit leaves out, by magnitude and by link. Returns the boolean mask of ruptures over it."""
    mj, links = jumps if jumps is not None else max_jumps(rupture_dir)
    bad = mj > limit
    say(f'   ruptures with a jump over {limit:g} km trace to trace: {int(bad.sum()):,} of {len(mj):,} ({bad.mean():.1%}); '
        f'largest jump {mj.max():.1f} km')
    if mags is not None:
        MR = [0, 6.8, 7.3, 7.8, 8.3, 99]
        say('   by magnitude: ' + '; '.join(f'M{lo:g}-{hi:g}: {int(np.sum(bad & (mags >= lo) & (mags < hi))):,} of '
                                            f'{int(np.sum((mags >= lo) & (mags < hi))):,}' for lo, hi in zip(MR[:-1], MR[1:])
                                            if np.any((mags >= lo) & (mags < hi))).replace('M0-', 'M<').replace('-99', '+'))
    over = sorted(((sum(1 for _, d in v if d > limit), k, min(d for _, d in v if d > limit), max(d for _, d in v))
                   for k, v in links.items() if any(d > limit for _, d in v)), reverse=True)
    say(f'   {len(over)} links over it; the largest by ruptures: ' + '; '.join(
        f'{k[0]} - {k[1]} {d0:.1f} km ({n:,})' for n, k, d0, _ in over[:12]))
    return bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('rupture_dir')
    ap.add_argument('--limit', type=float, default=15.0)
    a = ap.parse_args()
    pm = os.path.join(a.rupture_dir, 'properties.csv')
    mags = np.loadtxt(pm, delimiter=',', skiprows=1)[:, 1] if os.path.exists(pm) else None
    report(a.rupture_dir, a.limit, mags=mags)
