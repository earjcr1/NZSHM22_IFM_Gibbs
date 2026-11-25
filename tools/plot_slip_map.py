#!/usr/bin/env python3
"""Maps of the slip-rate misfit, subsection by subsection (2026-11-25, the user's request; after NZSHM22's solution
reports, OpenSHA's SlipRatePlots: slip_rates_sol_diff, slip_rates_sol_ratio and slip_rates_std_dev_misfit). With several references, the
one with the smallest MFD uncertainty is drawn (labels as cru_common.reference_solutions gives them).

    python plot_slip_map.py RUN [RUN ...] --problem cru_clean.npz --ruptures DIR [--out fig_slip_map.png]
                            [--reference RATES[:LABEL]]

Three panels, each subsection drawn as its fault plane projected to the surface (OpenSHA's filled surfaces), on
OpenSHA's colour scales:
- the posterior mean's slip rate less its target (mm/yr, -10 to +10);
- their ratio (0.5 to 2, log scale);
- where the posterior median sits in the target's own density, as a z-score (-3 to +3): the exact corrected density
  under MISFIT_SLIP 'exact' (cru_common's tables), otherwise the row's Gaussian.
The target is the exact density's mode where there is one (plot_targets.py's dot), otherwise the row's target as the
likelihood has it; both carry the slip-rate factor. The posterior mean and median are the runs' recorded predictions
(every recorded draw, cru_common.run_predictions), in mm/yr (plot_slip_rates.py's conversion). Subsections without a
slip-rate row are grey. With --reference, a second row of panels gives the reference model's diff and ratio (its z
against the same targets). Writes OUT and OUT's .txt (each subsection's values) next to it.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cru_common import (find_rupture_set, load_problem, reference_list, run_predictions, slip_pdf_modes)  # noqa: E402

NZ_OUTLINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'nz_coastline.txt')   # LINZ, CC BY 4.0
# OpenSHA's SlipRatePlots colour scale: dark blue, blue, light blue, white, orange, dark orange, dark red
STOPS = [(0, 0, 140), (0, 60, 200), (0, 120, 255), (255, 255, 255), (255, 120, 0), (200, 60, 0), (140, 0, 0)]
GREY = '#b9b8b2'
EDGE = '#6e6d69'
COAST = '#9a9993'


def outline(path=NZ_OUTLINE):
    """New Zealand's coastline (data/nz_coastline.txt: LINZ's 1:250k topographic coastline, simplified): a list of
    (lon, lat) arrays, one per segment."""
    segs, cur = [], []
    for ln in open(path):
        ln = ln.strip()
        if not ln or ln.startswith('#'):
            continue
        if ln.startswith('segment'):
            if cur:
                segs.append(np.array(cur))
            cur = []
            continue
        lat, lon = map(float, ln.split()[:2])
        cur.append((lon, lat))
    if cur:
        segs.append(np.array(cur))
    return segs


def _dest(lon, lat, az, d_km):
    """The point d_km from (lon, lat) along azimuth az (degrees), on a sphere."""
    R = 6371.0072
    la1, lo1, a = np.radians(lat), np.radians(lon), np.radians(az)
    dr = d_km / R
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


def diverging(n=256):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('opensha_div', [tuple(v / 255 for v in c) for c in STOPS], N=n)


def main():
    ap = argparse.ArgumentParser(description='Maps of the slip-rate misfit (see the module docstring).')
    ap.add_argument('runs', nargs='+', help='the gibbs.py runs whose recorded predictions give the posterior')
    ap.add_argument('--problem', default='cru_clean.npz')
    ap.add_argument('--ruptures', required=True, help='the OpenSHA rupture set (fault_sections.geojson)')
    ap.add_argument('--slip-block', default='S')
    ap.add_argument('--reference', action='append', default=[], help='RATES[:LABEL]: a reference model; given more than '
                    'once (the notebook passes up to two), the one whose label has the smallest MFD sigma multiplier '
                    '("MFD σ ×0.1") is drawn')
    ap.add_argument('--coast', default=NZ_OUTLINE, help='the coastline (default: data/nz_coastline.txt)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.runs[0]) or '.', 'fig_slip_map.png')
    P = load_problem(a.problem)
    rows = np.flatnonzero(P['block'] == list(P['block_names']).index(a.slip_block))
    rd = find_rupture_set(a.ruptures)
    if rd is None:
        raise SystemExit(f'--ruptures {a.ruptures}: no OpenSHA rupture set there')
    feats = json.load(open(os.path.join(rd, 'fault_sections.geojson')))['features']
    from plate_rate import _sections, check_problem, rupture_matrix
    coef = check_problem(P, rupture_matrix(rd, len(_sections(rd)), P.get('slip_along', 'uniform'),
                                           P.get('moment_constant')), a.slip_block)
    sc = coef / 1e3                                     # a row's value / sc: mm/yr
    Gs = P['G'].tocsr()[rows]
    Y, used = run_predictions(os.path.dirname(a.runs[0]) or '.', rows, P['G'].shape[0], sc)
    if Y is None:
        raise SystemExit('no recorded predictions next to the runs (main_rep<k>.npz with y)')
    mean, med = Y.mean(0), np.median(Y, 0)
    target = slip_pdf_modes(P, rows)
    plain = np.asarray(P['d'], float)[rows] / sc
    target = np.where(np.isfinite(target), target, plain)
    from scipy.stats import norm
    z = np.full(len(rows), np.nan)
    if P.get('slip_pdf_key') is not None:              # the exact density's CDF at the median, as checkup.py has it
        from checkup import slip_cdf
        z = norm.ppf(np.clip(slip_cdf(P, rows, med), 1e-6, 1 - 1e-6))
    bad = ~np.isfinite(z)
    if bad.any():                                       # no exact density: the row's Gaussian, in its own units
        z[bad] = (med[bad] - plain[bad]) * sc[bad] / np.asarray(P['row_scale'], float)[rows][bad]
    orig = np.asarray(P['keep_rows'])[rows]             # the slip-rate rows are the subsections, row j = FaultID j
    nsub = len(feats)
    def per_sub(v):
        o = np.full(nsub, np.nan)
        ok = orig < nsub
        o[orig[ok]] = v[ok]
        return o
    panels = [('mean - target', per_sub(mean - target)), ('mean / target', per_sub(mean / target)),
              ('z in the target\'s density', per_sub(z))]
    refs = reference_list(a.reference, P) if a.reference else []
    ref_panels = []
    if refs:
        import re
        def mfd_mult(r_):                              # 'NZSHM22, MFD σ ×0.1': the multiplier on the MFD's uncertainty
            m_ = re.search(r'MFD\s*σ\s*×\s*([0-9.]+)', str(r_['label']))
            return float(m_.group(1)) if m_ else np.inf
        ref = min(refs, key=mfd_mult)                  # the one with the smallest MFD uncertainty (the user's choice,
        rr, lab = ref['m'], ref['label']               # 2026-11-26), else the first
        yr = (Gs @ np.asarray(rr, float)) / sc
        zr = np.full(len(rows), np.nan)
        if P.get('slip_pdf_key') is not None:
            from checkup import slip_cdf
            zr = norm.ppf(np.clip(slip_cdf(P, rows, yr), 1e-6, 1 - 1e-6))
        ref_panels = [(f'{lab}: model - target', per_sub(yr - target)), (f'{lab}: model / target', per_sub(yr / target)),
                      (f'{lab}: z in the target\'s density', per_sub(zr))]
    draw(panels, ref_panels, feats, out, used, a.coast)
    with open(os.path.splitext(out)[0] + '.txt', 'w') as fh:
        fh.write(f'slip-rate misfit by subsection: runs {", ".join(used)}; mm/yr; target the exact density\'s mode '
                 '(or the row\'s target), with the slip-rate factor; z where the median sits in the target\'s density\n')
        fh.write('subsection,parent,target,posterior_mean,posterior_median,mean_minus_target,mean_over_target,z\n')
        for i in np.argsort(orig):
            s = int(orig[i])
            if s < nsub:
                fh.write(f'{s},{feats[s]["properties"]["ParentName"]},{target[i]:.5g},{mean[i]:.5g},{med[i]:.5g},'
                         f'{mean[i] - target[i]:.5g},{mean[i] / target[i]:.5g},{z[i]:.3f}\n')
    print(f'wrote {out} and its .txt ({len(rows)} slip-rate rows; |z| > 2 for {int(np.sum(np.abs(z) > 2))}, '
          f'> 3 for {int(np.sum(np.abs(z) > 3))})')


def draw(panels, ref_panels, feats, out, used, coast_path=NZ_OUTLINE):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import LogNorm, Normalize
    cmap = diverging()
    cmap.set_bad(GREY)
    norms = [Normalize(-10, 10), LogNorm(0.5, 2.0), Normalize(-3, 3)]
    ticks = [[-10, -5, 0, 5, 10], [0.5, 0.71, 1, 1.41, 2], [-3, -2, -1, 0, 1, 2, 3]]
    labels = ['posterior mean - target (mm/yr)', 'posterior mean / target', 'z of the posterior median in the target']
    geoms = [surface(f) for f in feats]
    lon = np.concatenate([g[0][:, 0] for g in geoms])
    lat = np.concatenate([g[0][:, 1] for g in geoms])
    ext = (lon.min() - 0.6, lon.max() + 0.6, lat.min() - 0.6, lat.max() + 0.6)
    coast = outline(coast_path) if os.path.exists(coast_path) else []
    nrow = 2 if ref_panels else 1
    w_ = 4.6
    aspect = (ext[3] - ext[2]) / ((ext[1] - ext[0]) * np.cos(np.radians(np.mean(ext[2:]))))
    fig, axs = plt.subplots(nrow, 3, figsize=(3 * w_, nrow * w_ * aspect + 1.1), squeeze=False)
    for r, pans in enumerate([panels] + ([ref_panels] if ref_panels else [])):
        for c, (title, v) in enumerate(pans):
            ax = axs[r, c]
            for s in coast:
                ax.plot(s[:, 0], s[:, 1], color=COAST, lw=0.4, zorder=1)
            order = np.argsort(np.nan_to_num(np.abs(np.log(v) if c == 1 else v), nan=-1))   # largest misfits on top
            polys, pv, lines, lv = [], [], [], []
            for i in order:
                g, area = geoms[i]
                (polys if area else lines).append(g)
                (pv if area else lv).append(v[i])
            nrm = norms[c]
            pc = PolyCollection(polys, array=np.ma.masked_invalid(pv), cmap=cmap, norm=nrm, edgecolors=EDGE,
                                linewidths=0.15, zorder=2)
            ax.add_collection(pc)
            lc = LineCollection(lines, array=np.ma.masked_invalid(lv), cmap=cmap, norm=nrm, linewidths=2.2, zorder=3)
            ax.add_collection(lc)
            tr = [np.asarray(f['geometry']['coordinates'], float).reshape(-1, np.asarray(f['geometry']['coordinates']).shape[-1])[:, :2]
                  for f in feats]
            ax.add_collection(LineCollection(tr, colors='#2b2b2b', linewidths=0.25, zorder=4))
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            ax.set_aspect(1.0 / np.cos(np.radians(np.mean(ext[2:]))))
            ax.tick_params(labelsize=7)
            ax.set_title(title, fontsize=9)
            cb = fig.colorbar(pc, ax=ax, orientation='horizontal', fraction=0.04, pad=0.05, extend='both')
            cb.set_ticks(ticks[c])
            cb.set_ticklabels([f'{t:g}' for t in ticks[c]])
            cb.ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            cb.ax.tick_params(labelsize=7)
            cb.set_label(labels[c] if r == 0 else labels[c].replace('posterior mean', 'model').replace(' of the posterior median', ''),
                         fontsize=8)
    fig.suptitle(f'Slip-rate misfit by subsection ({", ".join(used)}); grey: no slip-rate row', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out, dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
