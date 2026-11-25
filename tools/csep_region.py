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
alone, not the fault plane projected to the surface, which would keep 36 more at 630k); a rupture is outside when every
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
    """dict(sec, each subsection entirely outside the region (fault_sections.geojson's order); rup, each rupture entirely
    outside (indices.csv's order); parents, the outside subsections' parent faults with their counts, most first;
    kept_whole, the subsections of KEEP's faults, counted inside wherever they lie)."""
    from shapely.geometry import LineString, Point
    from shapely.prepared import prep
    from make_solution import read_rupture_set
    feats = json.load(open(os.path.join(rupture_dir, 'fault_sections.geojson')))['features']
    reg = prep(region(grid_csv))
    sec = np.zeros(len(feats), bool)
    kept_whole = 0
    for i, f in enumerate(feats):
        nm = str(f['properties'].get('ParentName', ''))
        if any(nm == k or nm.startswith(k + ':') for k in KEEP):
            kept_whole += 1
            continue                                     # inside by the user's choice
        tr = np.asarray(f['geometry']['coordinates'], float)
        tr = (tr[0] if tr.ndim == 3 else tr)[:, :2]
        sec[i] = not reg.intersects(LineString(tr) if len(tr) > 1 else Point(tr[0]))
    _, ptr, idx = read_rupture_set(rupture_dir)
    ptr, idx = np.asarray(ptr), np.asarray(idx)
    n_in = np.add.reduceat((~sec[idx]).astype(int), ptr[:-1]) if len(idx) else np.zeros(0, int)
    n_in[np.diff(ptr) == 0] = 0
    rup = (n_in == 0) & (np.diff(ptr) > 0)
    names = {}
    for i in np.flatnonzero(sec):
        nm = feats[i]['properties'].get('ParentName', str(i))
        names[nm] = names.get(nm, 0) + 1
    return dict(sec=sec, rup=rup, parents=sorted(names.items(), key=lambda t: (-t[1], t[0])), kept_whole=kept_whole)


if __name__ == '__main__':
    import sys
    o = outside(sys.argv[1])
    print(f'{int(o["sec"].sum())} of {len(o["sec"])} subsections and {int(o["rup"].sum()):,} of {len(o["rup"]):,} ruptures '
          f'entirely outside the CSEP region ({o["kept_whole"]} subsections of {", ".join(KEEP)} kept whole); ' + ', '.join(f'{a} {b}' for a, b in o['parents']))
