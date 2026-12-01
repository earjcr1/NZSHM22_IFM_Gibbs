#!/usr/bin/env python3
"""The checkup: a run's quick health check (the notebook's last step; the_works.py runs it too). Read-only, from the
run's own outputs; a few minutes at 630k.

    python checkup.py RUN [--problem cru_clean.npz] [--out REPORT] [--top 15]

RUN is a gibbs.py run (its --out, e.g. spikeslab/main_rep0). Writes REPORT (default: checkup_report.txt next to RUN),
its flags first. Three parts:

1. Slow modes (the search that found the Wairau / northern Alpine M7.8-8.1 mode in the 480-minute run, 2026-11-25,
   widened), what check_convergence.py does not already cover: split R-hat, effective draws and tau (sweeps) of
   - from the predictions recorded at every draw: each parent fault's mean slip-rate prediction, each paleo site's and
     each bin's predicted rate, and the paleo and MFD misfits (and the summed slip rates' term, when the run has it);
   ranked worst first; then the slowest time-lagged components (TICA) of the log participations from the kept draws
   (each parent fault's summed rate of the ruptures crossing it in each of RANGES, for those carrying at least
   MIN_SHARE of a range's rate), each with its tau, R-hat and the parent-fault ranges that load on it most. Flagged:
   R-hat at or above max(1.01, the noise baseline), or fewer than MIN_ESS effective draws.
   Left to check_convergence.py since 2026-12-01 (the user's request): the misfit, the total rate, the ruptures on and
   each bin's fraction on, and each fault's participation by magnitude range (its regional check).
2. Tension: each data row's posterior median prediction placed in its own target density (its percentile there: the
   exact slip-rate densities, the paleo sites' curves, MFD_GR's bin PDFs; z-scores for rows scored as Gaussians), by
   group (slip rates per section, as the likelihood counts them), the furthest named; and the summed slip-rate strips
   as plate_rate.txt reports them, when the notebook wrote it. Reported, not flagged, for the slip rates (45% of the
   480-minute run's sections sit outside their targets' 2.275-97.725%, a standing trait of the model, not news);
   flagged: a paleo site or bin beyond z TENSION_Z (4). Saved as checkup_report.npz, for comparisons between runs.
3. Drift: each summary's mean over the first and second halves of the chains' recorded draws, their difference in
   units of its Monte Carlo error. Flagged: beyond 4.
"""
import argparse
import json
import os

import numpy as np
import scipy.sparse as sp
from scipy.stats import norm

from cru_common import (ess, ess_many, find_rupture_set, load_kept, load_problem, magnitude_bins, report_to, run_config,
                        split_rhat)
from check_convergence import rhat_noise

RANGES = ((-np.inf, 7.0), (7.0, 7.3), (7.3, 7.6), (7.6, 7.9), (7.9, 8.2), (8.2, np.inf))
MIN_SHARE = 1e-3            # a parent fault's range enters the scan with at least this share of the range's rate
MIN_ESS = 100               # fewer effective draws than this is flagged
N_TICA = 3
TENSION_Z = 4.0           # a paleo site or bin whose median prediction is further out in its target than this is flagged


def range_label(lo, hi):
    return f'M < {hi:.1f}' if not np.isfinite(lo) else f'M >= {lo:.1f}' if not np.isfinite(hi) else f'M{lo:.1f}-{hi:.1f}'


def tau_sweeps(n_draws, e, gap):
    """tau in sweeps: draws per effective draw, times the sweeps between draws."""
    return n_draws / e * gap if e and np.isfinite(e) and e > 0 else np.nan


def scan(names, arr, gap, base):
    """R-hat, effective draws and tau of quantities arr (chains x draws x q), as rows sorted by R-hat."""
    rh, es = split_rhat(arr), ess_many(arr)
    n = arr.shape[0] * arr.shape[1]
    rows = [dict(name=n_, rhat=float(r_), ess=float(e_), tau=tau_sweeps(n, e_, gap))
            for n_, r_, e_ in zip(names, rh, es) if np.isfinite(r_)]
    rows.sort(key=lambda r: -r['rhat'])
    for r in rows:
        r['flag'] = r['rhat'] >= max(1.01, base) or r['ess'] < MIN_ESS
    return rows


def slip_cdf(P, rows, v):
    """Each slip-rate row's exact corrected density's CDF at v (mm/yr, the slip-rate factor in it); NaN without one."""
    out = np.full(len(rows), np.nan)
    if P.get('slip_pdf_key') is None:
        return out
    key = np.asarray(P['slip_pdf_key'])[np.asarray(rows)]
    off, y0, h, g = np.asarray(P['slip_pdf_off'], np.int64), P['slip_pdf_y0'], P['slip_pdf_h'], P['slip_pdf_g']
    f = float(P['slip_pdf_f'])
    for k in np.unique(key[key >= 0]):
        gk = np.asarray(g[off[k]:off[k + 1]], float)
        y = (y0[k] + h[k] * np.arange(len(gk))) * f
        pd_ = np.exp(-0.5 * (gk - gk.min()))
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pd_[1:] + pd_[:-1]) * np.diff(y))])
        cdf = 1e-4 + (1 - 2e-4) * cdf / cdf[-1]
        m = key == k
        out[m] = np.interp(v[m], y, cdf, left=0.0, right=1.0)
    return out


def curve_cdf(th, u):
    """The sinh-arcsinh curves' CDF at u (paleo_misfit.quantile_u inverted): Phi(sinh(delta asinh((u - xi) / eta) - eps))."""
    th = np.atleast_2d(th)
    return norm.cdf(np.sinh(np.exp(th[:, 3]) * np.arcsinh((u - th[:, 0]) / np.exp(th[:, 1])) - th[:, 2]))


def main():
    ap = argparse.ArgumentParser(description='The checkup: a run\'s quick health check (see the module docstring).')
    ap.add_argument('run', help='the gibbs.py run (its --out, e.g. spikeslab/main_rep0)')
    ap.add_argument('--problem', default='cru_clean.npz', help='the cleaned problem the run sampled')
    ap.add_argument('--out', default=None, help='the report (default: checkup_report.txt next to RUN)')
    ap.add_argument('--top', type=int, default=15, help='rows listed per table')
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.run) or '.', 'checkup_report.txt')
    body = []
    say = body.append
    flags = []

    P = load_problem(a.problem)
    G = P['G'].tocsr()
    blk, bnames = np.asarray(P['block']), list(P['block_names'])
    cfg = run_config(None, a.problem) or {}
    slip_name, bin_name = cfg.get('slip_block', 'S'), cfg.get('bin_block', 'MFD')
    srow = np.flatnonzero(blk == bnames.index(slip_name))
    z = np.load(a.run + '.npz')
    thin, burn = int(z['thin']), int(z['burn'])
    w = burn // thin
    K = z['chi2'].shape[0]
    rd = find_rupture_set(cfg['rupture_dir']) if cfg.get('rupture_dir') else None
    sec = np.asarray(P['section'])[srow]
    pname = {}
    if rd is not None:
        feats = json.load(open(os.path.join(rd, 'fault_sections.geojson')))['features']
        for r_, s_ in zip(np.asarray(P['keep_rows'])[srow], sec):
            pname.setdefault(int(s_), feats[int(r_)]['properties']['ParentName'])
    parents = sorted(set(pname.values())) if pname else sorted({f'section {s}' for s in sec})
    par_of_sec = {s: parents.index(pname.get(int(s), f'section {s}')) for s in np.unique(sec)}
    row_par = np.array([par_of_sec[s] for s in sec])

    # ---------------------------------------------------------------- 1. slow modes
    say('1. SLOW MODES')
    y = z['y'] if 'y' in z.files else None            # chains x recorded draws (after burn-in) x rows
    S_ = y.shape[1] if y is not None else z['chi2'].shape[1] - w
    gap = thin
    base_cache = {}
    def base(q):
        if q not in base_cache:
            base_cache[q] = rhat_noise(K, S_, q)
        return base_cache[q]
    tables = []
    summ = {'misfit (as fitted)': z['misfit'] if 'misfit' in z.files else z['chi2'], 'total rate': z['sum_m']}
    for k_ in ('paleo_misfit', 'mfd_misfit', 'slip_sum', 'n_on'):
        if k_ in z.files:
            summ[k_.replace('_', ' ')] = z[k_]
    if 'hyper_pi' in z.files:
        _, _, _, mlo = magnitude_bins(P, bin_name)
        for j in range(z['hyper_pi'].shape[2]):
            summ[f'fraction on, M{mlo[j]:.1f}'] = z['hyper_pi'][:, :, j]
    sn = list(summ)
    sarr = np.stack([summ[k][:, w:] for k in sn], 2)        # all of them for the drift (part 3)
    own = [i for i, k in enumerate(sn) if k in ('paleo misfit', 'mfd misfit', 'slip sum')]   # the rest: check_convergence.py
    if own:
        tables.append(('summaries', scan([sn[i] for i in own], sarr[:, :, own], gap, base(len(own)))))
    if y is not None:
        Ys = y[:, :, srow].astype(np.float64)
        npar = len(parents)
        A = sp.csr_matrix((np.ones(len(srow)), (np.arange(len(srow)), row_par)), shape=(len(srow), npar))
        cnt = np.asarray(A.sum(0)).ravel()
        Yp = (Ys.reshape(-1, len(srow)) @ A).reshape(K, -1, npar) / cnt
        tables.append(('parent faults\' mean slip-rate prediction', scan(parents, Yp, gap, base(npar))))
        if 'paleo_rows' in z.files:
            pr = np.asarray(z['paleo_rows'])
            tables.append(('paleo sites\' predicted rates', scan([f'paleo row {r}' for r in pr], y[:, :, pr].astype(np.float64), gap, base(len(pr)))))
        brows, _, _, mlo = magnitude_bins(P, bin_name)
        tables.append(('bins\' totals', scan([f'M{m:.1f}' for m in mlo], y[:, :, brows].astype(np.float64), gap, base(len(brows)))))
    X, idx = load_kept(a.run)
    tica = None
    if X is not None:
        brows, _, _, mlo = magnitude_bins(P, bin_name)
        inc_b = (G[brows] > 0).tocsc()
        mag_lo = np.asarray(mlo)[np.asarray(inc_b.argmax(0)).ravel()]
        grp = np.full(G.shape[1], -1)
        for g_, (lo, hi) in enumerate(RANGES):
            grp[(mag_lo >= lo - 1e-9) & (mag_lo < hi - 1e-9)] = g_
        nr = len(RANGES)
        Apar = sp.csr_matrix((np.ones(len(srow)), (row_par, np.arange(len(srow)))), shape=(len(parents), len(srow)))
        cross = ((Apar @ (G[srow] > 0).astype(np.float64)) > 0).astype(np.float64).tocoo()   # parents x ruptures
        ok = grp[cross.col] >= 0
        F = sp.csr_matrix((np.ones(ok.sum()), (cross.row[ok] * nr + grp[cross.col[ok]], cross.col[ok])),
                          shape=(len(parents) * nr, G.shape[1]))
        V = np.vstack([(F @ X[c0:c0 + 2000].T.astype(np.float64)).toarray().T for c0 in range(0, X.shape[0], 2000)])
        tot = np.array([np.asarray(X[:, grp == g_].sum(1)).ravel().mean() for g_ in range(nr)])
        m = V.mean(0)
        keep = np.flatnonzero(m >= MIN_SHARE * tot[np.arange(V.shape[1]) % nr])
        ch = np.unique(idx[:, 0])
        per = min(int(np.sum(idx[:, 0] == c)) for c in ch)
        order = [np.flatnonzero(idx[:, 0] == c)[np.argsort(idx[idx[:, 0] == c, 1])][:per] for c in ch]
        arr = np.stack([V[o][:, keep] for o in order])
        kgap = float(np.median(np.diff(np.sort(idx[idx[:, 0] == ch[0], 1])))) * thin
        lab = [f'{parents[k // nr]}, {range_label(*RANGES[k % nr])} ({100 * m[k] / tot[k % nr]:.2g}% of the range)' for k in keep]
        # TICA on the log participations (their R-hat one by one: check_convergence.py's regional check)
        Z = np.log10(arr + 1e-7 * tot.max())
        Z = (Z - Z.mean((0, 1))) / np.where(Z.std((0, 1)) > 0, Z.std((0, 1)), 1)
        q = Z.shape[2]
        C0 = np.einsum('ksi,ksj->ij', Z, Z) / (Z.shape[0] * Z.shape[1])
        Ct = np.einsum('ksi,ksj->ij', Z[:, :-1], Z[:, 1:]) / (Z.shape[0] * (Z.shape[1] - 1))
        Ct = (Ct + Ct.T) / 2
        wv, Vv = np.linalg.eigh(C0 + 1e-3 * np.eye(q))
        Wh = Vv @ np.diag(wv ** -0.5) @ Vv.T
        lam, Q = np.linalg.eigh(Wh @ Ct @ Wh)
        lam, Q = lam[::-1], Q[:, ::-1]
        tica = []
        for c_ in range(min(N_TICA, q)):
            proj = Z @ (Wh @ Q[:, c_])
            e_ = ess(proj)
            corr = np.array([np.corrcoef(proj.ravel(), Z[:, :, i].ravel())[0, 1] for i in range(q)])
            o = np.argsort(-np.abs(corr))[:6]
            tica.append(dict(lam=float(lam[c_]), rhat=float(split_rhat(proj[:, :, None])[0]), ess=float(e_),
                             tau=tau_sweeps(proj.size, e_, kgap), load=[(lab[i].split(' (')[0], float(corr[i])) for i in o]))
    for title, rows in tables:
        nf = sum(r['flag'] for r in rows)
        say(f'\n{title}: {len(rows)} quantities, {nf} flagged; the {min(a.top, len(rows))} worst by R-hat:')
        for r in rows[:a.top]:
            say(f'  {"!" if r["flag"] else " "} {r["name"][:70]:70s} R-hat {r["rhat"]:.3f}  effective draws {r["ess"]:8,.0f}'
                f'  tau {r["tau"]:7,.0f} sweeps')
        if nf:
            flags.append(f'slow mixing, {title.split(" (")[0]}: {nf} of {len(rows)}; worst '
                         + '; '.join(f'{r["name"].split(" (")[0]} R-hat {r["rhat"]:.3f}, tau {r["tau"]:,.0f} sweeps' for r in rows[:3]))
    if tica:
        say(f'\nslowest combinations of the parent faults\' log participation (TICA; kept draws: {len(ch)} chains x {per}, '
            f'{kgap:.0f} sweeps apart):')
        for i, t in enumerate(tica):
            say(f'  component {i + 1}: tau {t["tau"]:,.0f} sweeps, R-hat {t["rhat"]:.3f}, effective draws {t["ess"]:,.0f}; loads on: '
                + '; '.join(f'{n_} {c_:+.2f}' for n_, c_ in t['load']))
        t = tica[0]
        if t['rhat'] >= 1.01:
            flags.append(f'slow mode: TICA component 1, R-hat {t["rhat"]:.3f}, tau {t["tau"]:,.0f} sweeps, on '
                         + ', '.join(n_ for n_, _ in t['load'][:3]))

    # ---------------------------------------------------------------- 2. tension
    say('\n2. TENSION (each row\'s posterior median prediction placed in its own target density)')
    if y is not None:
        med = np.median(y.reshape(-1, y.shape[2]), 0)
        pct = np.full(y.shape[2], np.nan)
        kind = np.full(y.shape[2], '', dtype=object)
        name = np.array([f'row {i}' for i in range(y.shape[2])], dtype=object)
        # slip rates: per section (the likelihood counts a section's rows as one measurement), its rows' mean prediction
        # in mm/yr (plot_slip_rates.py's conversion) against the section's exact density
        sec_u, first = np.unique(sec, return_index=True)
        Asec = sp.csr_matrix((np.ones(len(srow)), (np.searchsorted(sec_u, sec), np.arange(len(srow)))),
                             shape=(len(sec_u), len(srow)))
        Asec = sp.diags(1.0 / np.asarray(Asec.sum(1)).ravel()) @ Asec
        if rd is not None and P.get('slip_pdf_key') is not None:
            from plate_rate import _sections, check_problem, rupture_matrix
            coef = check_problem(P, rupture_matrix(rd, len(_sections(rd)), P.get('slip_along', 'uniform'), P.get('moment_constant')), slip_name)
            ymm = y[:, :, srow].reshape(-1, len(srow)).astype(np.float64) / (coef / 1e3)
            smed = np.median(Asec @ ymm.T, 1)
            spct = slip_cdf(P, srow[first], smed)
        else:
            ysc = y[:, :, srow].reshape(-1, len(srow)).astype(np.float64) - np.asarray(P['d'])[srow]
            spct = norm.cdf(np.median(Asec @ ysc.T, 1))
        # one entry per section, put at its first row; the section's other rows left out
        kind[srow[first]] = 'slip rate'
        pct[srow[first]] = spct
        name[srow[first]] = [parents[row_par[i]] for i in first]
        if 'paleo_th' in z.files:
            pr = np.asarray(z['paleo_rows'])
            rate = med[pr] * np.asarray(z['paleo_best']) / np.asarray(P['d'])[pr]     # rows in units of each site's sd
            pct[pr] = curve_cdf(z['paleo_th'], np.log(np.maximum(rate, 1e-300)))
            kind[pr] = 'paleo'
        brows, R, _, mlo = magnitude_bins(P, bin_name)
        if P.get('mfd_pdf_th') is not None and cfg.get('mfd_misfit') == 'pdf':
            rate = med[brows] * R / np.asarray(P['d'])[brows]
            pct[brows] = curve_cdf(np.asarray(P['mfd_pdf_th'])[brows], np.log(np.maximum(rate, 1e-300)))
        else:
            pct[brows] = norm.cdf(med[brows] - np.asarray(P['d'])[brows])
        kind[brows] = 'bin'
        name[brows] = [f'M{m:.1f}' for m in mlo]
        if 'paleo_rows' in z.files and rd is not None:
            try:
                from paleo_misfit import problem_sites
                sites = problem_sites(P, rd)[0]             # the sites the problem keeps
                if len(sites) == len(pr) and np.allclose([s_['best'] for s_ in sites], z['paleo_best'], rtol=1e-6):
                    name[pr] = [s_['name'] for s_ in sites]
            except Exception:
                pass
        zz = norm.ppf(np.clip(pct, 1e-12, 1 - 1e-12))
        for kd in ('slip rate', 'paleo', 'bin'):
            m_ = (kind == kd) & np.isfinite(zz)
            if not m_.any():
                continue
            out2 = np.mean(np.abs(zz[m_]) > 2.0)
            unit = 'sections' if kd == 'slip rate' else 'sites' if kd == 'paleo' else 'bins'
            say(f'{kd}: {m_.sum()} {unit}; median prediction beyond the target\'s 2.275-97.725%: {100 * out2:.1f}% '
                f'(4.55% if predictions sat at random in their targets; fewer expected, the posterior being pulled towards '
                f'the data); beyond 0.1-99.9%: {int(np.sum(np.abs(zz[m_]) > 3.09))}')
        if (kind == 'slip rate').any():
            gz = {}
            for i in srow[first]:
                if np.isfinite(zz[i]):
                    gz.setdefault(name[i], []).append(zz[i])
        o = np.argsort(-np.abs(np.nan_to_num(zz)))[:a.top]
        say('the furthest out (z of the median prediction in its target):')
        for i in o:
            where = 'beyond its table (below 0.01% or above 99.99%)' if pct[i] <= 1e-4 or pct[i] >= 1 - 1e-4 else f'percentile {100 * pct[i]:.3g}'
            say(f'    {kind[i]:9s} {str(name[i])[:50]:50s} z {zz[i]:+.2f} ({where})')
            if abs(zz[i]) > TENSION_Z and kind[i] != 'slip rate':
                flags.append(f'tension: {kind[i]} {name[i]} at z {zz[i]:+.2f} in its target')
        np.savez(os.path.splitext(out)[0] + '.npz', kind=kind.astype(str), name=name.astype(str), z=zz)
    pr_txt = os.path.join(os.path.dirname(a.run) or '.', 'plate_rate.txt')
    if os.path.exists(pr_txt):                          # the summed slip rates' strips, as the notebook's plate-rate step reported them
        import re
        txt = open(pr_txt).read()
        m_ = re.search(r'the strips furthest from their target sums \(posterior mean; z = [^;]*; (\d+) of (\d+) beyond 2\):\n((?:\s+strip.*\n)+)', txt)
        if m_:
            say(f'summed slip-rate strips: {m_.group(1)} of {m_.group(2)} beyond z 2 (about {0.0455 * int(m_.group(2)):.1f} '
                f'if the posterior sat at random in their targets; plate_rate.txt); the furthest:')
            for ln in m_.group(3).rstrip().split('\n')[:5]:
                say('  ' + ln.strip())
    # ---------------------------------------------------------------- 3. drift
    say('\n3. DRIFT (first against second half of the recorded draws, in Monte Carlo errors)')
    h = sarr.shape[1] // 2
    for i, k in enumerate(sn):
        a1, a2 = sarr[:, :h, i], sarr[:, h:2 * h, i]
        e1, e2 = ess(a1), ess(a2)
        se = np.sqrt(a1.var() / max(e1, 1) + a2.var() / max(e2, 1))
        dz = (a2.mean() - a1.mean()) / se if se > 0 else 0.0
        if abs(dz) > 2 or not k.startswith('fraction'):
            say(f'    {k:28s} {a1.mean():.5g} -> {a2.mean():.5g}  ({dz:+.1f})')
        if abs(dz) > 4:
            flags.append(f'drift: {k} {a1.mean():.5g} -> {a2.mean():.5g} between the halves ({dz:+.1f} Monte Carlo errors)')

    report_to(out)
    print(f'CHECKUP of {a.run}: ' + (f'{len(flags)} flags' if flags else 'nothing flagged'))
    for f_ in flags[:40]:
        print('  - ' + f_)
    if len(flags) > 40:
        print(f'  ... and {len(flags) - 40} more')
    print()
    print('\n'.join(body))
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
