#!/usr/bin/env python3
"""paleo_misfit.py -- the paleo rows' misfit from their recurrence-interval PDFs (gibbs.py --paleo-misfit years).

    python paleo_misfit.py RUPTURE_SET [--out FILE]      (the curves' fit to each site's numbers, as a report)

The inversion's paleo rows (cru_A, cru_D) compare each site's rate of detectable events with the rate the paleoseismic
analysis gives, as a Gaussian: target bestEstimate / sd, sd half the one-sigma range. The rupture set's
paleo_constraint_data.json gives more than that: for each site, bestEstimate, which is 1 / the mode of the recurrence
interval's PDF in years (the analysis was done in years, and its last step took 1 over everything), and the rate's
15.865/84.135% (ONE_SIGMA) and 2.275/97.725% (TWO_SIGMA) points. Those ranges are lopsided: the lower side is longer
within one sigma, the upper tail is long at two (REPORT.md, "The paleo rows' misfit").

Each site gets a sinh-arcsinh curve in log rate u = ln y (Jones and Pewsey, 2009): u = xi + eta sinh((asinh(z) + eps) /
delta), z a standard-normal score, so four parameters. Its PDF of the interval T = 1 / y in years, p_T(T) = p_u(u) / T,
has its mode fixed at 1 / bestEstimate exactly, and the four quantiles are fitted by least squares in u. The misfit of
a predicted rate y is then -2 ln p_T(1 / y), measured from its minimum (0 at y = bestEstimate), on chi2's scale: the
likelihood, as the analysis's PDF in years is (with its flat prior in years). Half of it enters the log posterior.

For the sampler, each site's f(u) = -ln p_T(1/e^u) - min (half the misfit) is tabulated on a grid of u, values and
slopes, for a cubic Hermite interpolant, continued linearly beyond the grid (so a prediction of zero costs infinitely
much, and any positive one a finite amount), with kappa, the largest |f''| of the interpolant: the kernel bounds the
change of f between two predictions from its slope and kappa (gibbs.py, col_dots_lw)."""
import argparse
import json
import os

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import norm

ZQ = norm.ppf([0.02275, 0.15865, 0.84135, 0.97725])     # the quantiles' standard-normal scores
GRID_LO, GRID_HI, GRID_H = -30.0, 14.0, 0.01            # the tables: u - ln(bestEstimate) from -30 to +14, step 0.01
POOR = 0.05                                             # quantile error (decades) above which a site is flagged
PALEO_EPS = 1e-9                                        # the paleo rows' scale in G with the misfit on: out of the Gaussian


PALEO_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'paleo_constraint_data.json')
# the NZSHM22 paleo constraints (PALEO_RI_GEOLOGIC_MAY24, NZSHM22_C_42; from the 211k inversion solution's rupture set), for
# rupture sets without their own: an OpenSHA rupture set made without an inversion has none (630k, November 2026)


SITE_MAX_KM = 5.25                                       # NZSHM22_PaleoRates.fetchConstraints: a site farther than this
R_EARTH = 6371.0072                                      # from every subsection's trace is left out


def _seg_km(lat1, lon1, lat2, lon2, lat3, lon3):
    """LocationUtils.distanceToLineSegmentFast: the point 3's distance to the segment 1-2 (degrees in, km out), flat
    earth with longitudes scaled by the cosine of the weighted mean latitude, as Line2D.ptSegDist."""
    r = np.pi / 180
    l1, l2, l3, o1 = lat1 * r, lat2 * r, lat3 * r, lon1 * r
    sc = np.cos(0.5 * l3 + 0.25 * l1 + 0.25 * l2)
    x2, y2, x3, y3 = (lon2 * r - o1) * sc, l2 - l1, (lon3 * r - o1) * sc, l3 - l1
    ll = x2 * x2 + y2 * y2
    t = np.where(ll > 0, np.clip((x3 * x2 + y3 * y2) / np.where(ll > 0, ll, 1.0), 0.0, 1.0), 0.0)
    return np.hypot(x3 - t * x2, y3 - t * y2) * R_EARTH


def map_sites(data, feats):
    """PALEO_JSON's sites on a rupture set's subsections as NZSHM22 maps them (NZSHM22_PaleoRates.fetchConstraints):
    each site at the subsection whose trace is nearest its dataLocation (LocationList.minDistToLine), left out beyond
    5.25 km; file order kept. Returns the data with sectionIndex and sectionName set, and the sites left out."""
    tr = [np.asarray(f['geometry']['coordinates'], float) for f in feats]
    seg = np.concatenate([np.c_[np.full(len(c) - 1, k), c[:-1, 1], c[:-1, 0], c[1:, 1], c[1:, 0]] for k, c in enumerate(tr)])
    out, gone = [], []
    for c in data['paleoRateConstraints']:
        la, lo = c['dataLocation']
        dk = _seg_km(seg[:, 1], seg[:, 2], seg[:, 3], seg[:, 4], la, lo)
        j = int(np.argmin(dk))                           # the first of equal distances, as the code's strict <
        if dk[j] > SITE_MAX_KM:
            gone.append(c.get('name', '?'))
            continue
        k = int(seg[j, 0])
        c = dict(c, sectionIndex=int(feats[k]['properties']['FaultID']), sectionName=feats[k]['properties']['FaultName'])
        out.append(c)
    return dict(data, paleoRateConstraints=out), gone


def paleo_data(rupture_dir, verbose=True):
    """The paleo constraint data for a rupture set (dict): its own paleo_constraint_data.json, or else PALEO_JSON's sites
    mapped onto its subsections by NZSHM22's rule (map_sites; the 19k rupture set keeps 40 of the 65 sites, the 211k and
    630k all 65, on the same subsections as their solutions' files). The callers check the paleo rows' targets as well."""
    f = os.path.join(rupture_dir, 'paleo_constraint_data.json')
    if os.path.exists(f):
        return json.load(open(f))
    if not os.path.exists(PALEO_JSON):
        raise FileNotFoundError(f'{f}: no paleo constraint data in the rupture set, nor {PALEO_JSON}')
    gj = os.path.join(rupture_dir, 'fault_sections.geojson')
    if not os.path.exists(gj):
        raise FileNotFoundError(f'{f}: no paleo constraint data in the rupture set, and no fault_sections.geojson to map {PALEO_JSON} onto')
    data, gone = map_sites(json.load(open(PALEO_JSON)), json.load(open(gj))['features'])
    if verbose:
        print(f'paleo sites: the rupture set has no paleo_constraint_data.json; {PALEO_JSON}\'s sites mapped onto its '
              f'subsections (nearest trace within {SITE_MAX_KM:g} km, as NZSHM22): {len(data["paleoRateConstraints"])} kept'
              + (f', {len(gone)} left out' if gone else ''))
    return data


def load_sites(rupture_dir, verbose=True):
    """The paleo constraints in file order: name, section index, bestEstimate, one-sigma sd, and the four rate quantiles
    (2.275, 15.865, 84.135, 97.725%); from the rupture set's paleo_constraint_data.json or, without one, PALEO_JSON's
    sites mapped onto its subsections (paleo_data)."""
    C = paleo_data(rupture_dir, verbose)['paleoRateConstraints']
    out = []
    for c in C:
        u = {t['type']: t for t in c['uncertainties']}
        if 'ONE_SIGMA' not in u or 'TWO_SIGMA' not in u:
            raise ValueError(f"{c.get('name')}: needs ONE_SIGMA and TWO_SIGMA uncertainties")
        q = np.array([u['TWO_SIGMA']['lowerBound'], u['ONE_SIGMA']['lowerBound'], u['ONE_SIGMA']['upperBound'],
                      u['TWO_SIGMA']['upperBound']], float)
        b = float(c['bestEstimate'])
        if not (np.all(q > 0) and np.all(np.diff(q) > 0) and q[1] <= b <= q[2]):
            raise ValueError(f"{c.get('name')}: its quantiles and bestEstimate are not in order (or not all above 0)")
        out.append(dict(name=c.get('name', ''), section=int(c.get('sectionIndex', -1)), best=b,
                        sd=float(u['ONE_SIGMA']['stdDev']), q=q))
    return out


def problem_sites(P, rupture_dir, verbose=False):
    """The paleo sites a cleaned problem keeps, with their rows: (sites, rows, the cleaned indices; dropped, the names of
    the sites whose rows cleaning removed). The sites are the inputs' last rows, in the file's order (load_sites); a
    site's row goes when cleaning leaves out every rupture it sees (MMIN above 6.8 can: 2026-11-26), and the site with it.
    The kept rows' targets are checked by the callers (bestEstimate / sd)."""
    sites = load_sites(rupture_dir, verbose)
    nraw = int(P['raw_shape'][0])
    where = {int(o): i for i, o in enumerate(np.asarray(P['keep_rows']))}
    orig = np.arange(nraw - len(sites), nraw)
    keep = [i for i, o in enumerate(orig) if int(o) in where]
    rows = np.array([where[int(orig[i])] for i in keep], dtype=int)
    gone = sorted(set(range(len(sites))) - set(keep))
    return [sites[i] for i in keep], rows, [sites[i]['name'] for i in gone]


def quantile_u(th, z):
    """u at standard-normal scores z: xi + eta sinh((asinh z + eps) / delta), th = (xi, ln eta, eps, ln delta)."""
    return th[0] + np.exp(th[1]) * np.sinh((np.arcsinh(z) + th[2]) / np.exp(th[3]))


def half_misfit(th, u, mode='years'):
    """f(u) = -ln p(u) - u ('years': the interval's density in years at T = e^-u) or -ln p(u) ('log'), up to a constant,
    and its slope f'(u). p is the curve's density in u."""
    xi, eta, eps, dl = th[0], np.exp(th[1]), th[2], np.exp(th[3])
    s = (u - xi) / eta
    A = dl * np.arcsinh(s) - eps
    z = np.sinh(A)
    Ap = dl / (eta * np.sqrt(1.0 + s * s))
    lp = -0.5 * z * z + np.log(np.cosh(A)) + np.log(Ap)          # ln p(u) + ln sqrt(2 pi)
    dlp = (-z * np.cosh(A) + np.tanh(A)) * Ap - s / (eta * (1.0 + s * s))
    if mode == 'years':
        return -lp - u, -dlp - 1.0
    return -lp, -dlp


def fit_site(best, q, mode='years'):
    """The curve through a site's numbers: the mode of its misfit (the PDF's in years, or in log rate) at ln(best)
    exactly, the four quantiles (in u = ln y) by least squares. Returns (th, quantile errors in decades, ok)."""
    Q, ub = np.log(q), np.log(best)
    th0 = least_squares(lambda t: quantile_u(t, ZQ) - Q, [np.mean(Q[1:3]), np.log((Q[2] - Q[1]) / 2), 0.0, 0.0],
                        xtol=1e-14, ftol=1e-14).x
    cons = {'type': 'eq', 'fun': lambda t: half_misfit(t, np.array([ub]), mode)[1][0]}
    r = minimize(lambda t: float(np.sum((quantile_u(t, ZQ) - Q) ** 2)), th0, method='SLSQP', constraints=[cons],
                 options=dict(ftol=1e-15, maxiter=3000))
    th = r.x
    err = (quantile_u(th, ZQ) - Q) / np.log(10)
    # a single minimum, at ln(best): the slope goes from negative to positive once over a wide grid
    u = ub + np.linspace(GRID_LO, GRID_HI, 8801)
    _, fp = half_misfit(th, u, mode)
    sg = np.sign(fp)
    sg = sg[sg != 0]                                              # a grid point exactly at the minimum has slope 0
    sign_changes = int(np.sum(np.diff(sg) != 0))
    # judged by the curve itself (the optimizer may stop at its iteration limit on an already exact fit): its slope 0
    # at ln(best), a single minimum, finite quantile errors
    ok = bool(abs(half_misfit(th, np.array([ub]), mode)[1][0]) < 1e-8 and sign_changes == 1 and np.all(np.isfinite(err)))
    return th, err, ok


def site_misfit(th, best, u, mode='years'):
    """A site's misfit at u = ln(rate), as the sampler scores it: 2 (f(u) - f(ln best)), on chi2's scale, continued
    linearly beyond the tables' grid (ln best + GRID_LO to ln best + GRID_HI), as the kernel's tables are (tables)."""
    ub = np.log(best)
    u = np.asarray(u, float)
    uc = np.clip(u, ub + GRID_LO, ub + GRID_HI)
    f, fp = half_misfit(th, uc, mode)
    with np.errstate(invalid='ignore'):
        f = np.where(u == uc, f, f + fp * (u - uc))
    return 2.0 * (f - half_misfit(th, np.array([ub]), mode)[0][0])


def site_moments(th, best, mode='years', n=6001):
    """The mean and variance of a site's misfit (site_misfit) when the rate is drawn from the site's own curve, u =
    quantile_u(th, z) with z standard normal (for 'years' the interval T = e^-u then has the analysis's PDF in years):
    the site's share of the fit check, as a Gaussian row's is 1 with a variance of 2. Integrated on a grid of z from -9 to 9."""
    z = np.linspace(-9.0, 9.0, n)
    w = norm.pdf(z)
    w /= w.sum()
    m = site_misfit(th, best, quantile_u(th, z), mode)
    E = float(w @ m)
    return E, float(w @ (m - E) ** 2)


def curve_mode(mode):
    """The curve of a paleo misfit mode: 'gaussian+years' -> 'years' (and 'gaussian+log' -> 'log'); 'years', 'log' as they are."""
    return str(mode).split('+')[-1]


def site_misfit_mixed(th, best, sd, y, mode='gaussian+years', b=0.5):
    """A site's misfit at the row's prediction y (rate / sd, as the problem's paleo row has it), on chi2's scale, as the
    sampler scores it with log weight b (cru_common.misfit_log_weight): (1 - b) (y - best / sd)^2, the inputs' Gaussian in
    rate, + b x the curve's (site_misfit, in u = ln(y sd)); b = 1/2 for 'gaussian+years', the geometric mean of the two."""
    y = np.asarray(y, float)
    with np.errstate(divide='ignore'):
        cur = site_misfit(th, best, np.log(np.maximum(y, 1e-300) * sd), curve_mode(mode))
    return (1.0 - b) * (y - best / sd) ** 2 + b * cur


def site_moments_mixed(th, best, sd, mode='gaussian+years', b=0.5, n=8001):
    """A site's share of the fit check with log weight b: the mean and variance of site_misfit_mixed when the rate is drawn
    from the geometric mean, with weights 1 - b and b, of the inputs' Gaussian in rate and the site's curve, both as
    densities in u = ln rate. b = 1: site_moments; b = 0: the Gaussian's 1 and 2 (truncated at rate 0)."""
    cm = curve_mode(mode)
    if b >= 1.0:
        return site_moments(th, best, cm)
    lo = min(float(quantile_u(th, -9.0)), np.log(max(best - 9.0 * sd, best * 1e-6)))
    hi = max(float(quantile_u(th, 9.0)), np.log(best + 9.0 * sd))
    u = np.linspace(lo, hi, n)
    x = np.exp(u)
    lin = ((x - best) / sd) ** 2
    lp_lin = -0.5 * lin + u                                         # the Gaussian in rate, as a density in u
    f, _ = half_misfit(th, u, cm)
    lp_cur = -f - (u if cm == 'years' else 0.0)                     # the curve's density in u (half_misfit's f, undone)
    lw = (1.0 - b) * lp_lin + b * lp_cur
    w = np.exp(lw - lw.max())
    w /= w.sum()
    m = (1.0 - b) * lin + b * site_misfit(th, best, u, cm)
    E = float(w @ m)
    return E, float(w @ (m - E) ** 2)


def tables(sites, mode='years', h=GRID_H):
    """Each site's tabulated half misfit for the kernel: dict of U0 (grid start in u = ln rate), H (step), NG (points
    per site), F and DF (values and slopes, sites one after another; F 0 at the minimum, ln best), KAPPA (the largest
    |f''| of each site's cubic Hermite interpolant), the fits (th, quantile errors, ok) and the report lines."""
    fits = [fit_site(s['best'], s['q'], mode) for s in sites]
    tab = curve_tables([f_[0] for f_ in fits], [s['best'] for s in sites], mode, h)
    tab['fits'] = fits
    return tab


def curve_tables(ths, bests, mode='years', h=GRID_H):
    """Tables for the kernel from given curves (th, each with its minimum at ln best): as tables, without fitting (MFD_GR's
    bins, whose curves cleaning fits to their propagated PDFs, use it too)."""
    n = int(round((GRID_HI - GRID_LO) / h)) + 1
    U0, F, DF, KAP = [], [], [], []
    for th, best in zip(ths, bests):
        ub = np.log(best)
        u = ub + GRID_LO + h * np.arange(n)
        f, fp = half_misfit(th, u, mode)
        f = f - half_misfit(th, np.array([ub]), mode)[0][0]          # 0 at the minimum, ln best
        d = np.diff(f)                                               # the interpolant's f'' at both ends of each step
        c0 = (6.0 * d / h - 4.0 * fp[:-1] - 2.0 * fp[1:]) / h
        c1 = (-6.0 * d / h + 2.0 * fp[:-1] + 4.0 * fp[1:]) / h
        U0.append(u[0]); F.append(f); DF.append(fp); KAP.append(float(max(np.abs(c0).max(), np.abs(c1).max())))
    return dict(U0=np.array(U0), H=float(h), NG=n, F=np.concatenate(F), DF=np.concatenate(DF), KAPPA=np.array(KAP),
                mode=mode)


def report_lines(sites, tab):
    """The fit of each site's curve to its numbers, and the sites flagged (quantile error above POOR decades)."""
    errs = np.array([f[1] for f in tab['fits']])
    worst = np.abs(errs).max(1)
    L = [f"paleo misfit ({tab['mode']}): {len(sites)} sites, each a sinh-arcsinh curve in log rate with the "
         + ('mode of its PDF in years' if tab['mode'] == 'years' else 'mode of its PDF in log rate')
         + ' at 1/bestEstimate exactly and its 2.275/15.865/84.135/97.725% points fitted by least squares; '
         f'worst quantile error per site: median {np.median(worst):.4f} decades, largest {worst.max():.4f} '
         f'({sites[int(np.argmax(worst))]["name"]}); {int(np.sum(worst > POOR))} site(s) above {POOR} decades'
         + ('' if all(f[2] for f in tab['fits']) else '; SOME CURVES FAILED (see below)')]
    for i in np.argsort(-worst):
        if worst[i] <= POOR and tab['fits'][i][2]:
            continue
        e = errs[i]
        L.append(f"   {sites[i]['name'][:60]:60s} errors {e[0]:+.3f} {e[1]:+.3f} {e[2]:+.3f} {e[3]:+.3f} decades"
                 + ('' if tab['fits'][i][2] else '  (FAILED: no single minimum at bestEstimate)'))
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('ruptures', help="the OpenSHA rupture set (its ruptures/ folder, or a solution folder holding one)")
    ap.add_argument('--mode', default='years', choices=['years', 'log'])
    ap.add_argument('--out', default=None, help='report file (default: printed only)')
    a = ap.parse_args()
    rd = a.ruptures if os.path.exists(os.path.join(a.ruptures, 'fault_sections.geojson')) else os.path.join(a.ruptures, 'ruptures')
    sites = load_sites(rd)
    tab = tables(sites, a.mode)
    L = report_lines(sites, tab)
    print('\n'.join(L))
    if a.out:
        open(a.out, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
