#!/usr/bin/env python3
"""A map of the paleo sites' misfit (2026-11-26, the user's request; after NZSHM22's solution reports, OpenSHA's
paleo_rate_mappings.png, "Paleo Rate Site/Sect Mappings"): each site a triangle at its location, coloured by where the
model's event rate sits in the site's own target density, as a z-score from -2 to 2 (blue to white to red, OpenSHA's
scale); each site's subsection outlined darker, the other subsections light grey, the coastline grey.

    python plot_paleo_map.py RUN [RUN ...] --problem cru_clean.npz --ruptures DIR [--out fig_paleo_map.png]
                             [--reference RATES[:LABEL]]

Left: the posterior median's event rate at each site (every recorded draw of the runs, cru_common.run_predictions), its
z the site's own density's CDF there (MISFIT_PALEO 'years': the sinh-arcsinh curve fitted to the site's quantiles, as
the likelihood and checkup.py have it), otherwise (rate - bestEstimate) / sd. Right, with --reference: the reference
model's rate against the same densities (given more than once, the one with the smallest MFD sd multiplier, as the
slip-rate maps). Writes OUT and OUT's .txt (each site's location, subsection, target, rates and z).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cru_common import frozen_axes
from cru_common import find_rupture_set, load_problem, reference_list, run_predictions  # noqa: E402
from plot_slip_map import COAST, EDGE, NZ_OUTLINE, outline  # noqa: E402
from csep_region import surface  # noqa: E402

LIGHT = '#d4d3cf'                                       # the subsections without a site
Z_MAX = 2.0                                             # the colour scale's ends, as OpenSHA's


def blue_white_red(n=256):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('opensha_bwr', [(0, 0, 1), (1, 1, 1), (1, 0, 0)], N=n)


def site_z(rate, best, row_d, row_scale, th):
    """Each site's z: its density's CDF at rate (th, the sinh-arcsinh curves, if given), else (rate - best) / sd."""
    from scipy.stats import norm
    if th is not None:
        from checkup import curve_cdf
        return norm.ppf(np.clip(curve_cdf(th, np.log(np.maximum(rate, 1e-300))), 1e-6, 1 - 1e-6))
    sd = best * row_scale / row_d                       # the row is rate / sd x its scale; its target best / sd x scale
    return (rate - best) / sd


def main():
    ap = argparse.ArgumentParser(description='A map of the paleo sites\' misfit (see the module docstring).')
    ap.add_argument('runs', nargs='+', help='the gibbs.py runs whose recorded predictions give the posterior')
    ap.add_argument('--problem', default='cru_clean.npz')
    ap.add_argument('--axes', default='auto', help="frozen axes: 'auto' (data/figure_axes_*.json for this problem, if one matches), 'none', or a file")
    ap.add_argument('--ruptures', required=True, help='the OpenSHA rupture set (fault_sections.geojson, the paleo sites)')
    ap.add_argument('--reference', action='append', default=[], help='RATES[:LABEL]: a reference model; given more than '
                    'once, the one whose label has the smallest MFD sigma multiplier ("MFD σ ×0.1") is drawn')
    ap.add_argument('--coast', default=NZ_OUTLINE, help='the coastline (default: data/nz_coastline.txt)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.runs[0]) or '.', 'fig_paleo_map.png')
    P = load_problem(a.problem)
    frozen_axes(P, a.axes, a.out, 'fig_paleo_map.png')
    rd = find_rupture_set(a.ruptures)
    if rd is None:
        raise SystemExit(f'--ruptures {a.ruptures}: no OpenSHA rupture set there')
    z0 = np.load(a.runs[0] if a.runs[0].endswith('.npz') else a.runs[0] + '.npz', allow_pickle=True)
    if 'paleo_rows' not in z0.files:
        print(f'{a.runs[0]}: no paleo rows recorded (paleo_rows; a run with the Gaussian paleo misfit, MISFIT_PALEO '
              "'rate'): the paleo-site map skipped")
        return
    rows = np.asarray(z0['paleo_rows'])
    d = np.asarray(P['d'], float)[rows]
    rsc = np.asarray(P['row_scale'], float)[rows]
    from paleo_misfit import paleo_data, load_sites, problem_sites
    data_all = paleo_data(rd, verbose=False)['paleoRateConstraints']
    sites_all = load_sites(rd, verbose=False)
    sites, rows_p, _ = problem_sites(P, rd)              # the sites the problem keeps (MMIN can drop some)
    data = [data_all[[s_['name'] for s_ in sites_all].index(s_['name'])] for s_ in sites]
    if not np.array_equal(np.asarray(rows_p), rows):
        raise SystemExit('the cleaned problem\'s paleo rows are not the run\'s (paleo_rows): another problem?')
    best = np.asarray(z0['paleo_best'], float) if 'paleo_best' in z0.files else np.array([s_['best'] for s_ in sites])
    if len(sites) != len(rows) or not np.allclose([s_['best'] for s_ in sites], best, rtol=1e-6):
        raise SystemExit('the rupture set\'s paleo sites are not the run\'s paleo rows (another rupture set?)')
    th = np.asarray(z0['paleo_th'], float) if 'paleo_th' in z0.files else None
    per_rate = d / best                                  # a row's value per unit event rate at its site
    Y, used = run_predictions(os.path.dirname(a.runs[0]) or '.', rows, P['G'].shape[0], per_rate)
    if Y is None:
        raise SystemExit('no recorded predictions next to the runs (main_rep<k>.npz with y)')
    med = np.median(Y, 0)
    z = site_z(med, best, d, rsc, th)
    ref_rate, ref_z, lab = None, None, None
    refs = reference_list(a.reference, P) if a.reference else []
    if refs:
        import re
        def mfd_mult(r_):
            m_ = re.search(r'MFD\s*σ\s*×\s*([0-9.]+)', str(r_['label']))
            return float(m_.group(1)) if m_ else np.inf
        ref = min(refs, key=mfd_mult)
        ref_rate = (P['G'].tocsr()[rows] @ np.asarray(ref['m'], float) + ref['y_out'][rows]) / per_rate   # all its ruptures
        ref_z, lab = site_z(ref_rate, best, d, rsc, th), ref['label']
    feats = json.load(open(os.path.join(rd, 'fault_sections.geojson')))['features']
    loc = np.array([c['dataLocation'] for c in data], float)          # lat, lon
    sec = np.array([s_['section'] for s_ in sites])
    panels = [(f'posterior median ({", ".join(used)})', z)] + ([(lab, ref_z)] if ref_z is not None else [])
    draw(panels, loc, sec, feats, out, a.coast, 'MISFIT_PALEO\'s densities' if th is not None else 'Gaussian, the site\'s sd')
    with open(os.path.splitext(out)[0] + '.txt', 'w') as fh:
        fh.write(f'paleo sites\' misfit: runs {", ".join(used)}; event rates per year; z where the rate sits in the site\'s '
                 f'target density ({"its sinh-arcsinh curve" if th is not None else "Gaussian"})'
                 + (f'; reference {lab}' if lab else '') + '\n')
        fh.write('site,lat,lon,subsection,target,posterior_median,z' + (',reference,reference_z' if lab else '') + '\n')
        for i, s_ in enumerate(sites):
            fh.write(f'{s_["name"].replace(",", ";")},{loc[i, 0]:.5f},{loc[i, 1]:.5f},{sec[i]},{best[i]:.5g},{med[i]:.5g},'
                     f'{z[i]:.3f}' + (f',{ref_rate[i]:.5g},{ref_z[i]:.3f}' if lab else '') + '\n')
    print(f'wrote {out} and its .txt ({len(rows)} paleo sites; |z| > 1 for {int(np.sum(np.abs(z) > 1))}, > 2 for '
          f'{int(np.sum(np.abs(z) > 2))}' + (f'; {lab}: > 1 for {int(np.sum(np.abs(ref_z) > 1))}, > 2 for '
                                               f'{int(np.sum(np.abs(ref_z) > 2))}' if lab else '') + ')')


def draw(panels, loc, sec, feats, out, coast_path, how):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import Normalize
    cmap, nrm = blue_white_red(), Normalize(-Z_MAX, Z_MAX)
    geoms = [surface(f) for f in feats]
    lon = np.concatenate([g[0][:, 0] for g in geoms] + [loc[:, 1]])
    lat = np.concatenate([g[0][:, 1] for g in geoms] + [loc[:, 0]])
    ext = (lon.min() - 0.6, lon.max() + 0.6, lat.min() - 0.6, lat.max() + 0.6)
    coast = outline(coast_path) if os.path.exists(coast_path) else []
    has = set(int(s_) for s_ in sec)
    w_ = 5.2
    aspect = (ext[3] - ext[2]) / ((ext[1] - ext[0]) * np.cos(np.radians(np.mean(ext[2:]))))
    fig, axs = plt.subplots(1, len(panels), figsize=(len(panels) * w_, w_ * aspect + 1.0), squeeze=False)
    for c, (title, v) in enumerate(panels):
        ax = axs[0, c]
        for s in coast:
            ax.plot(s[:, 0], s[:, 1], color=COAST, lw=0.4, zorder=1)
        for site_sec, ec, lw, zo in ((False, LIGHT, 0.3, 2), (True, EDGE, 0.8, 3)):
            sel = [i for i in range(len(feats)) if (i in has) == site_sec]
            ax.add_collection(PolyCollection([geoms[i][0] for i in sel if geoms[i][1]], facecolors='none',
                                             edgecolors=ec, linewidths=lw, zorder=zo))
            ax.add_collection(LineCollection([geoms[i][0] for i in sel if not geoms[i][1]], colors=ec,
                                             linewidths=lw * 1.5, zorder=zo))
        order = np.argsort(np.nan_to_num(np.abs(v), nan=-1))            # the furthest out on top
        sc = ax.scatter(loc[order, 1], loc[order, 0], c=v[order], cmap=cmap, norm=nrm, marker='^', s=70,
                        edgecolors='#333333', linewidths=0.7, zorder=5)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect(1.0 / np.cos(np.radians(np.mean(ext[2:]))))
        ax.tick_params(labelsize=7)
        ax.set_title(f'{title}\n|z| > 1: {int(np.sum(np.abs(v) > 1))}, > 2: {int(np.sum(np.abs(v) > 2))} of {len(v)} sites',
                     fontsize=9)
        cb = fig.colorbar(sc, ax=ax, orientation='horizontal', fraction=0.04, pad=0.05, extend='both')
        cb.set_ticks([-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2])
        cb.ax.tick_params(labelsize=7)
        cb.set_label(f'paleo site z-score (the event rate in its target density: {how})', fontsize=8)
    fig.suptitle('Paleo sites\' misfit, each site on its subsection (outlined darker)', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
