#!/usr/bin/env python3
"""The CSEP region (CSEP_REGION, 2026-11-26, the user's request): which subsections and ruptures lie entirely
outside it, for the cleaning step to leave out.

    from csep_region import outside
    o = outside(RUPTURE_DIR)      # o['sec']: each subsection entirely outside; o['rup']: each rupture entirely outside

The CSEP region is the footprint of NZSHM22's gridded seismicity (the name the user gives it, 2026-11-26; CSEP_REGION
was EEPAS_REGION for a few hours), FLOOR_ADDOPTIEEPASCOMB_CRU ('hybridEEPAS';
data/Floor_AddoptiEEPAScomb-CRU_pdf.csv, fault_polygons.GRID_CSV): the union of its 0.1-degree cells (each row a cell's
centre). The regional MFD the bins are fitted to is that region's, so a fault outside it holds none of the data's
seismicity. A subsection is outside when its surface trace touches no cell (the user's choice, 2026-11-26: by the trace
alone, not the fault plane projected to the surface, which would keep 36 more at 630k; since 2026-11-27, at least half of
the trace inside, see outside()); a rupture is outside when every
one of its subsections is. The Alpine Fault is kept whole (KEEP, the user's choice, 2026-11-26): its subsections
count as inside, so its slip-rate rows and every rupture on it stay. surface() (the plane projected to the surface) is the slip-rate maps' (plot_slip_map.py). The user's rules (2026-11-26): a rupture partly
outside stays, its magnitude and bin from its whole area; only the outside subsections' slip-rate rows go, along with
the ruptures entirely outside. At 630k (and 211k, the same subsections): 187 of 2,325 subsections (by the traces; the
Alpine Fault's 2 outside subsections kept), in the far southwest (Caswell High, Snares, the Balleny faults, Tauru),
offshore Bay of Plenty (Ohena, Ngatoro, Tauranga Trough, Otara, Tuakana, Volkner) and off the east coast (North Mernoo,
Marlborough Slope, Uruti East - PorWest, Motu o Kura East); at 19k, none (its 2 are the Alpine Fault's).
"""
import json
import os

import numpy as np

R_EARTH = 6371.0072                                     # km, as OpenSHA's GeoTools.EARTH_RADIUS_MEAN
KEEP = ('Alpine',)                                      # faults kept whole, wherever their subsections lie (the user, 2026-11-26:
                                                        # the entire Alpine Fault and all its ruptures): ParentName X or X: ...
CELL = 0.1                                              # the grid's spacing, degrees
INSIDE_FRAC = 0.5                                       # a subsection is inside when at least this share of its trace's length
                                                        # lies in the cells (the user, 2026-11-27; before: any of it touching one)


def _dest(lon, lat, az, d_km):
    """The point d_km from (lon, lat) along azimuth az (degrees), on a sphere."""
    la1, lo1, a = np.radians(lat), np.radians(lon), np.radians(az)
    dr = d_km / R_EARTH
    la2 = np.arcsin(np.sin(la1) * np.cos(dr) + np.cos(la1) * np.sin(dr) * np.cos(a))
    lo2 = lo1 + np.arctan2(np.sin(a) * np.sin(dr) * np.cos(la1), np.cos(dr) - np.sin(la1) * np.sin(la2))
    return np.degrees(lo2), np.degrees(la2)


def surface(feat):
    """A subsection's fault plane projected to the surface: a polygon (lon, lat), or its trace for a vertical plane."""
    p = feat['properties']
    tr = np.asarray(feat['geometry']['coordinates'], float)
    if tr.ndim == 3:
        tr = tr[0]
    tr = tr[:, :2]
    dip = float(p['DipDeg'])
    if dip >= 89.0:
        return tr, False
    t = 1.0 / np.tan(np.radians(dip))
    az = float(p['DipDir'])
    top = np.array([_dest(x, y, az, float(p['UpDepth']) * t) for x, y in tr])
    bot = np.array([_dest(x, y, az, float(p['LowDepth']) * t) for x, y in tr])
    return np.vstack([top, bot[::-1], top[:1]]), True


def region(grid_csv=None):
    """The CSEP region: the union of the grid's cells (shapely, lon / lat)."""
    from shapely.geometry import box
    from shapely.ops import unary_union
    if grid_csv is None:
        from fault_polygons import GRID_CSV as grid_csv
    g = np.loadtxt(grid_csv, delimiter=',', ndmin=2)     # lat, lon (the cell's centre), PDF
    h = CELL / 2
    return unary_union([box(lo - h, la - h, lo + h, la + h) for la, lo in g[:, :2]])


def outside(rupture_dir, grid_csv=None):
    """The faults (parent sections) to leave out, and their ruptures (the user's rule, 2026-11-26; inside revised
    2026-11-27): a fault goes only if none of its subsections is inside the region, a subsection inside when at least
    INSIDE_FRAC (half) of its trace's length lies in the cells (until 2026-11-27: any of it touching a cell, which kept
    West Balleny for 1.9 km of its 81) (KEEP's faults never), and no rupture links it, directly
    or through other faults, to a fault with any subsection inside: its whole cluster of rupture-linked faults lies
    outside. Every rupture on such a fault goes with it (each lies wholly on the cluster). A fault partly inside, or
    linked by ruptures to one, stays whole with all its ruptures, so its "MFD potential" is the same all along it, and
    no fault kept loses a rupture. (At 630k this equals the per-fault rule "none of its ruptures reaches a fault in the
    region".) Returns dict(sec, each subsection of a fault left out (fault_sections.geojson's order); rup, each rupture
    on one (indices.csv's order); parents, those faults with their subsection counts, most first; kept_whole, the
    subsections of KEEP's faults; linked, the faults entirely outside but kept for their links, with their numbers of
    rupture partners in the region; partly, the faults partly outside, with their subsections outside)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from shapely.geometry import LineString, Point
    from shapely.prepared import prep
    from make_solution import read_rupture_set
    feats = json.load(open(os.path.join(rupture_dir, 'fault_sections.geojson')))['features']
    reg = prep(region(grid_csv))
    from shapely.affinity import scale
    reg_full = region(grid_csv)
    out_tr = np.zeros(len(feats), bool)                  # each subsection with under INSIDE_FRAC of its trace in the cells
    for i, f in enumerate(feats):
        tr = np.asarray(f['geometry']['coordinates'], float)
        tr = (tr[0] if tr.ndim == 3 else tr)[:, :2]
        if len(tr) < 2 or not reg.intersects(LineString(tr)):
            out_tr[i] = not reg.intersects(LineString(tr) if len(tr) > 1 else Point(tr[0]))
            continue
        kx = np.cos(np.radians(tr[:, 1].mean()))         # lengths in km-like units: longitude scaled at the trace's latitude
        L = LineString(tr * [kx, 1.0])
        inside = L.intersection(scale(reg_full, xfact=kx, yfact=1.0, origin=(0, 0))).length
        out_tr[i] = not (L.length > 0 and inside >= INSIDE_FRAC * L.length * (1 - 1e-12))
    par = np.array([str(f['properties'].get('ParentName', i)) for i, f in enumerate(feats)])
    up, pi = np.unique(par, return_inverse=True)
    keep = np.array([any(u == k or u.startswith(k + ':') for k in KEEP) for u in up])
    whole_out = np.array([out_tr[pi == k].all() for k in range(len(up))]) & ~keep
    _, ptr, idx = read_rupture_set(rupture_dir)
    ptr, idx = np.asarray(ptr), np.asarray(idx)
    col = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    M = sp.csr_matrix((np.ones(len(idx)), (col, pi[idx])), shape=(len(ptr) - 1, len(up)))
    M.data[:] = 1.0                                      # ruptures x faults: 1 where the rupture has a subsection on it
    A = sp.csr_matrix(M.T @ M)                           # faults sharing a rupture
    _, lab = connected_components(A, directed=False)
    gone = np.zeros(len(up), bool)
    for c in np.unique(lab[whole_out]):
        m = lab == c
        if whole_out[m].all():
            gone |= m
    sec = gone[pi]
    rup = np.asarray(M[:, np.flatnonzero(gone)].sum(1)).ravel() > 0
    assert not (np.asarray(M[rup][:, np.flatnonzero(~gone)].sum(1)).ravel() > 0).any()   # each lies wholly on them
    linked = []
    for k in np.flatnonzero(whole_out & ~gone):
        nb = A.indices[A.indptr[k]:A.indptr[k + 1]]
        linked.append((str(up[k]), int((~whole_out[nb]).sum())))
    partly = [(str(up[k]), int(out_tr[pi == k].sum())) for k in range(len(up))
              if not keep[k] and out_tr[pi == k].any() and not whole_out[k]]
    return dict(sec=sec, rup=rup, parents=sorted(((str(up[k]), int((pi == k).sum())) for k in np.flatnonzero(gone)),
                                                 key=lambda t: (-t[1], t[0])),
                kept_whole=int(keep[pi].sum()), linked=sorted(linked, key=lambda t: t[0]),
                partly=sorted(partly, key=lambda t: (-t[1], t[0])))

if __name__ == '__main__':
    import sys
    o = outside(sys.argv[1])
    print(f'{int(o["sec"].sum())} of {len(o["sec"])} subsections and {int(o["rup"].sum()):,} of {len(o["rup"]):,} ruptures left '
          f'out: ' + (', '.join(f'{a} {b}' for a, b in o['parents']) or 'none'))
    print(f'kept: {o["kept_whole"]} subsections of {", ".join(KEEP)} (whole); entirely outside but linked by ruptures to '
          'the region: ' + (', '.join(f'{a} ({b})' for a, b in o['linked']) or 'none'))
    print('partly outside (kept whole): ' + (', '.join(f'{a} {b}' for a, b in o['partly']) or 'none'))
