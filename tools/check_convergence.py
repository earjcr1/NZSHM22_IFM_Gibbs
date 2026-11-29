#!/usr/bin/env python3
"""Convergence checks of a result set's replicate runs, with the verdict, PASS or CHECK, against TARGETS.

    python check_convergence.py RUN [RUN ...] --targets exploratory|production|precise [--plan run_plan.json]
                                [--problem cru_clean.npz] [--diag-floor -10] [--out REPORT] [--save STATS]

(--preset quick|conservative|very_conservative, for runs made before November 17th, 2026, takes the targets of that preset:
exploratory, production and precise.)

RUN is a gibbs.py run (its --out, e.g. spikeslab/main_rep0), one per replicate of the result set. Each run is read from
its stored draws (<run>_samples.npy) when it has them, otherwise from the running summaries it wrote
(<run>_stream.npz), which give the same R-hat and effective draws. Log rates below 10^--diag-floor (1e-10, the
notebook's FLOOR) count as equal for every prior.

Prints, and writes to REPORT (default: convergence_report.txt next to the first run):
- per run: chi2 (as fitted: each group scored as the likelihood scores it, the paleo sites by their recurrence-interval
  PDFs and the MFD bins in log10 where the run did so; the Gaussian chi2 for older runs) and the total rate with their
  effective draws; the worst R-hat of the per-rupture log rates and the
  noise baseline, the worst R-hat that independent draws would give over this many rates; how many rates lie above
  it; and the rates' effective draws (median and 5th percentile);
- for spike-and-slab: ruptures on per draw (with its R-hat) and each bin's fraction on (worst R-hat, fewest effective
  draws);
- the fit check: each run's chi2 against the value a model matching the truth would have (as fitted, from the run;
  for older runs from cleaning);
- the verdict against --targets (tools/run_plan.py; docs/TESTING.md, "Convergence"), with the targets missed;
- with --plan (the notebook's run_plan.json), the effective draws the plan predicted against those achieved;
- regional mixing (since 2026-11-25, the user's request, after the 480-minute run passed while the M7.8-8.1 rate through
  the Wairau and northern Alpine sections still differed between its chains by a factor of 2.6): from the kept draws,
  each fault section's participation rate (the summed rate of the ruptures crossing it) in each magnitude range (M < 7.5,
  7.5-8, >= 8), for the sections carrying at least REGIONAL_MIN_SHARE of a range's rate; their worst split R-hat
  against max(1.01, its noise baseline) and their fewest effective draws against a fifth of the total rate's target join
  the verdict (as each bin's fraction on does), with the worst sections named;
- the slow-mixing minority: ruptures whose R-hat exceeds 1.01, or the noise baseline if higher, with their share of the
  total rate; reported apart from the verdict;
- the replicates' agreement, rupture by rupture: standardized differences of mean log rate against the first run.
STATS (default: convergence.npz next to REPORT) keeps each run's per-rupture R-hat and effective draws and its
slow-mixing threshold, for the rupture table that make_tables.py writes; convergence_summary.json beside it each run's
row of the table with its thin and burn-in, for later runs' plans (run_plan.run_record).
"""
import argparse
import json
import os

import numpy as np

from cru_common import load_problem, split_rhat, ess, ess_many, load_stream, stream_rhat, stream_ess, report_to
from run_plan import TARGETS, PRESET_TARGETS, METRICS

SS_KEYS = ('on', 'rhat_on', 'worst_rhat_pi', 'ess_pi_min')
REGIONAL_RANGES = ((-np.inf, 7.5, 'M < 7.5'), (7.5, 8.0, 'M7.5-8'), (8.0, np.inf, 'M >= 8'))
REGIONAL_MIN_SHARE = 1e-3       # a section enters the regional check with at least this share of a range's rate
_RHAT_NOISE = {}


def table(rows):
    """Print a list of dicts as an aligned table."""
    fmt = lambda v: f'{v:.4g}' if isinstance(v, float) else str(v)
    keys = list(rows[0])
    width = {k: max([len(k)] + [len(fmt(r[k])) for r in rows]) for k in keys}
    print('  '.join(k.rjust(width[k]) for k in keys))
    for r in rows:
        print('  '.join(fmt(r[k]).rjust(width[k]) for k in keys))


def rhat_noise(K, D, nq, seed=0):
    """Worst split R-hat expected over nq quantities if every draw were independent (simulated once per shape: the
    replicates share it)."""
    if (K, D, nq, seed) not in _RHAT_NOISE:
        g = np.random.default_rng(seed)
        worst = 0.0
        for j0 in range(0, nq, 2000):
            worst = max(worst, float(np.nanmax(split_rhat(g.standard_normal((K, D, min(2000, nq - j0)))))))
        _RHAT_NOISE[K, D, nq, seed] = worst
    return _RHAT_NOISE[K, D, nq, seed]


def convergence(name, floor, stats):
    """One run's row of the convergence table; its per-rupture statistics go into stats[name]."""
    z = dict(np.load(name + '.npz'))
    if os.path.exists(name + '_samples.npy'):
        S = np.load(name + '_samples.npy', mmap_mode='r')
        K, D, nn = S.shape
        rh, es, mean, var, rate = (np.empty(nn) for _ in range(5))
        clip = 10.0 ** floor                     # rates below this count as equal (diagnostics only; same for every prior)
        for j0 in range(0, nn, 2048):
            X = np.asarray(S[:, :, j0:j0 + 2048], dtype=np.float64)
            L = np.log10(np.maximum(X, clip))
            j1 = j0 + L.shape[2]
            rh[j0:j1], es[j0:j1] = split_rhat(L), ess_many(L)
            flat = L.reshape(K * D, -1)
            mean[j0:j1], var[j0:j1] = flat.mean(0), flat.var(0)
            rate[j0:j1] = X.reshape(K * D, -1).mean(0)       # posterior mean rate (linear)
    else:                                        # no stored draws: the running summaries written during the run
        st = load_stream(name, ('chains', 'n_keep', 's1', 's2', 'cnt', 'bsum', 'bcnt', 'msum', 'clip'))
        K, D, nn = int(st['chains']), int(st['n_keep']), st['s1'].shape[2]
        if abs(np.log10(float(st['clip'])) - floor) > 1e-9:
            print(f'note: {name} was summarized with a clip of {float(st["clip"]):.0e}, not 10^FLOOR (--diag-floor)')
        rh, es = stream_rhat(st), stream_ess(st)
        mean = st['s1'].sum((0, 1)) / (K * D)
        var = st['s2'].sum((0, 1)) / (K * D) - mean ** 2
        rate = st['msum'] / (K * D)                          # posterior mean rate (linear)
    const = ~(var > 1e-12)                               # below the diagnostic floor in every draw: R-hat and effective draws undefined
    rh, es = np.where(const, np.nan, rh), np.where(const, np.nan, es)
    stats[name] = dict(mean=mean, var=var, ess=es, rhat=rh, rate=rate)
    w = int(z['burn']) // int(z['thin'])
    chi, tot = (z['misfit'] if 'misfit' in z else z['chi2'])[:, w:], z['sum_m'][:, w:]   # chi2 as fitted (older runs: chi2)
    stats[name]['fitted'] = 'misfit' in z and not np.array_equal(z['misfit'], z['chi2'])
    stats[name]['expect'] = tuple(float(v) for v in z['misfit_expect']) if 'misfit_expect' in z else None
    base = rhat_noise(K, D, nn)
    stats[name]['slow_at'] = max(1.01, base)            # slow mixing: R-hat above 1.01, or above the noise baseline if higher
    stats[name]['chi2'] = (float(chi.mean()), float(chi.std()))
    stats[name]['thin'], stats[name]['burn'] = int(z['thin']), int(z['burn'])
    row = dict(run=name, chains=K, draws=D, chi2=float(chi.mean()), ess_chi2=float(ess(chi)), ess_total=float(ess(tot)),
               worst_rhat=float(np.nanmax(rh)), noise_rhat=base, rates_above_noise=int(np.sum(rh > base)),
               ess_rate_median=float(np.nanmedian(es)), ess_rate_5pct=float(np.nanpercentile(es, 5)),
               rhat_summaries=max(float(split_rhat(chi[:, :, None])[0]), float(split_rhat(tot[:, :, None])[0])))
    if 'hyper_pi' in z:                   # spike-and-slab: ruptures on per draw, and the fraction on in each bin
        pi, on = z['hyper_pi'][:, w:, :], z['n_on'][:, w:]
        row.update(on=float(on.mean()), rhat_on=float(split_rhat(on[:, :, None])[0]), worst_rhat_pi=float(np.nanmax(split_rhat(pi))),
                   ess_pi_min=float(min(ess(pi[..., k]) for k in range(pi.shape[2]))))
    if 'mfd_gr_b' in z:                   # MFD_GR_TAU: the G-R curve's b and level, each chain's hyperparameters
        cb, cl = z['mfd_gr_b'][:, w:], z['mfd_gr_level'][:, w:]
        row.update(ess_mfd_curve=float(min(ess(cb), ess(cl))),
                   rhat_mfd_curve=max(float(split_rhat(cb[:, :, None])[0]), float(split_rhat(cl[:, :, None])[0])))
    if 'group_w' in z and str(z.get('group_mode', 'learned')) in ('even', 'even-mad'):   # REWEIGHT 'even-RMS', 'even-MAD': frozen
        gw_ = z['group_w'][:, w:, :]                       # after its rounds, the same for every chain: nothing to converge
        row.update(weights={str(n_): float(gw_[..., q].mean()) for q, n_ in enumerate(z['group_names'])})
    elif 'group_w' in z:                  # REWEIGHT 'learned', 'learned-equal': each data group's weight, each chain's own
        gw_ = z['group_w'][:, w:, :]
        row.update(ess_weights=float(min(ess(gw_[..., q]) for q in range(gw_.shape[2]))),
                   rhat_weights=float(np.nanmax(split_rhat(gw_))),
                   weights={str(n_): float(gw_[..., q].mean()) for q, n_ in enumerate(z['group_names'])})
    return row


def regional(run, problem, slip_block='S', bins_block='MFD'):
    """Regional mixing from the run's kept draws (cru_common.load_kept): each fault section's participation in each
    magnitude range, its split R-hat and effective draws over the chains (the draws in recorded order, the same number
    per chain). None without kept draws. Returns dict(n, kept, rhat, ess, worst: [(name, range, R-hat, effective draws,
    share of the range's rate)] for the five worst R-hats, baseline)."""
    import scipy.sparse as sp
    from cru_common import ess_many, find_rupture_set, load_kept, magnitude_bins, run_config
    X, idx = load_kept(run)
    if X is None:
        return None
    P = load_problem(problem)
    G = P['G'].tocsr()
    blk, names = np.asarray(P['block']), list(P['block_names'])
    srow = np.flatnonzero(blk == names.index(slip_block))
    brows, _, _, mlo = magnitude_bins(P, bins_block)
    inc_b = (G[brows] > 0).tocsc()
    mag_lo = np.asarray(mlo)[np.asarray(inc_b.argmax(0)).ravel()]     # each rupture's bin's lower edge
    sec = np.asarray(P['section'])[srow]
    nsec = int(sec.max()) + 1
    A = sp.csr_matrix((np.ones(len(srow)), (sec, np.arange(len(srow)))), shape=(nsec, len(srow)))
    cross = ((A @ (G[srow] > 0).astype(np.float64)) > 0).astype(np.float64).tocoo()   # sections x ruptures
    grp = np.zeros(G.shape[1], int)
    for g_, (lo, hi, _) in enumerate(REGIONAL_RANGES):
        grp[(mag_lo >= lo - 1e-9) & (mag_lo < hi - 1e-9)] = g_
    nr = len(REGIONAL_RANGES)
    F = sp.csr_matrix((np.ones(cross.nnz), (cross.row * nr + grp[cross.col], cross.col)), shape=(nsec * nr, G.shape[1]))
    V = np.vstack([(F @ X[c0:c0 + 2000].T.astype(np.float64)).toarray().T for c0 in range(0, X.shape[0], 2000)])
    tot = np.array([np.asarray(X[:, grp == g_].sum(1)).ravel().mean() for g_ in range(nr)])
    m = V.mean(0)
    keep = np.flatnonzero(m >= REGIONAL_MIN_SHARE * tot[np.arange(V.shape[1]) % nr])
    ch = np.unique(idx[:, 0])
    per = min(int(np.sum(idx[:, 0] == c)) for c in ch)
    arr = np.stack([V[np.flatnonzero(idx[:, 0] == c)[np.argsort(idx[idx[:, 0] == c, 1])][:per]][:, keep] for c in ch])
    rh = split_rhat(arr)
    es = ess_many(arr)
    nm = {}
    cfg = run_config(None, problem) or {}
    rd = find_rupture_set(cfg.get('rupture_dir') or '') if cfg.get('rupture_dir') else None
    if rd is not None:
        feats = json.load(open(os.path.join(rd, 'fault_sections.geojson')))['features']
        for r_, s_ in zip(np.asarray(P['keep_rows'])[srow], sec):
            nm.setdefault(int(s_), feats[int(r_)]['properties']['ParentName'])
    o = np.argsort(-np.nan_to_num(rh, nan=0.0))[:5]
    worst = [(nm.get(int(keep[i] // nr), f'section {int(keep[i] // nr)}'), REGIONAL_RANGES[keep[i] % nr][2], float(rh[i]),
              float(es[i]), float(m[keep[i]] / tot[keep[i] % nr])) for i in o]
    return dict(n=len(keep), kept=int(arr.shape[0] * arr.shape[1]), rhat=float(np.nanmax(rh)), ess=float(np.nanmin(es)),
                worst=worst, baseline=rhat_noise(arr.shape[0], arr.shape[1], len(keep)))


def agreement(a, b, stats):
    A, B = stats[a], stats[b]
    err2 = lambda S_: np.where(S_['var'] > 1e-12, S_['var'] / S_['ess'], 0.0)   # squared Monte Carlo error; 0 if constant
    with np.errstate(invalid='ignore', divide='ignore'):
        z = (B['mean'] - A['mean']) / np.sqrt(err2(A) + err2(B))
    ok = np.isfinite(z)                                  # leaves out only ruptures below the diagnostic floor throughout both runs
    z = z[ok]
    print(f'{a} vs {b}: standardized differences of mean log10 rate over {ok.sum()} ruptures'
          + (f' ({(~ok).sum()} below 10^FLOOR in every draw of both runs left out)' if (~ok).any() else '')
          + f': sd {z.std():.3f} (1 expected), '
          f'|z| > 3: {100 * np.mean(abs(z) > 3):.2f}% (0.27% expected), |z| > 4: {int(np.sum(abs(z) > 4))} '
          f'({6.334e-5 * len(z):.1f} expected)')


def main():
    ap = argparse.ArgumentParser(description='Convergence checks of replicate runs (see the module docstring).')
    ap.add_argument('runs', nargs='+', metavar='RUN', help='the result set\'s replicate runs (gibbs.py --out)')
    tg = ap.add_mutually_exclusive_group(required=True)
    tg.add_argument('--targets', choices=list(TARGETS), help='the verdict\'s targets (the notebook\'s TARGETS; run_plan.py)')
    tg.add_argument('--preset', choices=list(PRESET_TARGETS), help='a run from before November 17th, 2026: its preset\'s '
                    'targets (quick: exploratory, conservative: production, very_conservative: precise)')
    ap.add_argument('--plan', default=None, help='the run plan (the notebook\'s run_plan.json): its predicted effective '
                    'draws reported against those achieved')
    ap.add_argument('--problem', default='cru_clean.npz', help='the cleaned problem the runs sampled, for the fit check')
    ap.add_argument('--diag-floor', type=float, default=-10.0, help='log10 rate below which rates count as equal in R-hat '
                    'and effective draws (default -10; the notebook passes its FLOOR)')
    ap.add_argument('--out', default=None, help='the report (default: convergence_report.txt next to the first run)')
    ap.add_argument('--save', default=None, help='per-rupture R-hat and effective draws (default: convergence.npz next to '
                    'the report)')
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.runs[0]), 'convergence_report.txt')
    report_to(out)
    runs = a.runs
    FIT = load_problem(a.problem)['chi2_expect']        # the fit check: chi2 of a model that matches the truth
    STATS = {}
    rows = [convergence(r, a.diag_floor, STATS) for r in runs]
    show_rhat = lambda r: {k: (f'{v:.4f}' if 'rhat' in k and isinstance(v, float) else v) for k, v in r.items()}   # R-hat to 4 decimals
    table([show_rhat({k: v for k, v in r.items() if k not in SS_KEYS}) for r in rows])
    ssr = [r for r in rows if 'on' in r]
    if ssr:
        print()
        print('spike-and-slab: ruptures on per draw (with its R-hat), and the fraction on in each bin (worst R-hat, fewest effective draws):')
        table([show_rhat({k: r[k] for k in ('run',) + SS_KEYS}) for r in ssr])
    if FIT is not None or any(STATS[r]['expect'] for r in runs):   # the fit check: not part of the verdict
        print()
        for r in runs:
            c_, F_ = STATS[r]['chi2'], STATS[r]['expect'] or FIT
            if F_ is None:
                continue
            asf = ' as fitted' if STATS[r]['fitted'] else ''
            print(f'{r}: fit check: chi2{asf} {c_[0]:.0f} +- {c_[1]:.0f} against {F_[0]:.0f} +- {F_[1]:.0f} expected if the '
                  f'uncertainties are right ({(c_[0] - F_[0]) / F_[1]:+.1f} sd)')
    targets = a.targets or PRESET_TARGETS[a.preset]
    need_rate, need_sum, rhat_sum = TARGETS[targets]   # effective draws: 95% of ruptures, the total rate; R-hat of chi2 and the total
    REG = {}
    for r in rows:                                     # regional mixing, from the kept draws
        g_ = regional(r['run'], a.problem)
        if g_ is None:
            continue
        REG[r['run']] = g_
        r['rhat_regional'], r['ess_regional_min'] = g_['rhat'], g_['ess']
    if REG:
        print()
        print('regional mixing (each fault section\'s participation in M < 7.5, 7.5-8 and >= 8, from the kept draws; the '
              f'sections with at least {REGIONAL_MIN_SHARE:g} of a range\'s rate):')
        for run_, g_ in REG.items():
            print(f'{run_}: {g_["n"]} section-ranges over {g_["kept"]:,} kept draws: worst R-hat {g_["rhat"]:.4f} (noise baseline '
                  f'{g_["baseline"]:.4f}), fewest effective draws {g_["ess"]:,.0f}; the worst: '
                  + '; '.join(f'{n_} {r_} R-hat {h_:.3f}, {e_:,.0f} effective draws, {100 * s_:.2g}% of the range' for n_, r_, h_, e_, s_ in g_['worst']))
    print(f'\nthe verdict against TARGETS {targets!r}' + (f' (preset {a.preset!r})' if a.preset else '') + ':')
    for r in rows:
        why, modes = [], False
        if r['ess_rate_5pct'] < need_rate:
            why.append(f"95% of ruptures need {need_rate:,} effective draws (5th percentile {r['ess_rate_5pct']:,.0f})")
        if r['ess_total'] < need_sum:
            why.append(f"the total rate needs {need_sum:,} effective draws ({r['ess_total']:,.0f})")
        if r['rhat_summaries'] >= rhat_sum:
            why.append(f"R-hat of chi2 or the total rate {r['rhat_summaries']:.4f} (below {rhat_sum} needed)")
            modes = True
        if 'ess_mfd_curve' in r:          # MFD_GR_TAU: the curve's b and level, held to the total rate's targets
            if r['ess_mfd_curve'] < need_sum:
                why.append(f"the MFD curve's b and level need {need_sum:,} effective draws (fewest {r['ess_mfd_curve']:,.0f})")
            if r['rhat_mfd_curve'] >= rhat_sum:
                why.append(f"R-hat of the MFD curve's b or level {r['rhat_mfd_curve']:.4f} (below {rhat_sum} needed)")
                modes = True
        if 'ess_weights' in r:            # DATATYPES_EQUAL 'learned': the data groups' weights, as the fractions on
            if r['rhat_weights'] >= rhat_sum:
                why.append(f"R-hat of a data group's learned weight {r['rhat_weights']:.4f} (below {rhat_sum} needed)")
                modes = True
            if r['ess_weights'] < need_sum / 5:
                why.append(f"each data group's learned weight needs {need_sum / 5:,.0f} effective draws (fewest {r['ess_weights']:,.0f})")
        if 'on' in r:
            if max(r['rhat_on'], r['worst_rhat_pi']) >= 1.01:
                why.append(f"R-hat of the ruptures on or of a bin's fraction on {max(r['rhat_on'], r['worst_rhat_pi']):.4f} (below 1.01 needed)")
            if r['ess_pi_min'] < need_sum / 5:
                why.append(f"each bin's fraction on needs {need_sum / 5:,.0f} effective draws (fewest {r['ess_pi_min']:,.0f})")
        if r['run'] in REG:
            g_ = REG[r['run']]
            if g_['rhat'] >= max(1.01, g_['baseline']):
                why.append(f"R-hat of a section's participation in a magnitude range {g_['rhat']:.4f} ({g_['worst'][0][0]}, "
                           f"{g_['worst'][0][1]}; below {max(1.01, g_['baseline']):.4f} needed)")
                modes = True
            if g_['ess'] < need_sum / 5:
                why.append(f"each section's participation in a magnitude range needs {need_sum / 5:,.0f} effective draws "
                           f"(fewest {g_['ess']:,.0f})")
        print(f"{r['run']}: " + ('PASS' if not why else 'CHECK: ' + '; '.join(why) + ': run longer (more sweeps)'
                                 + ('; if this persists with dispersed starts (the notebook\'s DISPERSED_STARTS; gibbs.py --init FILE.npy), the chains may sit in separate modes' if modes else '')))
    if a.plan and os.path.exists(a.plan):                # the plan's prediction against what the runs achieved
        pl = json.load(open(a.plan))
        if pl.get('predicted'):
            print(f"\nthe plan's prediction (from {os.path.basename(str(pl.get('reference')))}"
                  + (', whose settings differ in ' + ', '.join(pl['reference_differs']) if pl.get('reference_differs') else '')
                  + '), effective draws per replicate:')
            for r in rows:
                print(f"{r['run']}: " + '; '.join(f'{lab} predicted {pl["predicted"][m]:,.0f}, achieved {r[m]:,.0f} '
                                                 f'({r[m] / pl["predicted"][m]:.2f} x)' for m, lab in METRICS
                                                 if m in pl['predicted'] and m in r))
        else:
            print('\nthe plan made no prediction (no earlier run in DATA_DIR with a convergence report)')
    print()
    pct = lambda x: f'{100 * x:.2g}%' if 100 * x < 10 else f'{100 * x:.0f}%'
    for r in runs:                                        # the slow-mixing minority, reported apart from the verdict
        st_ = STATS[r]
        slow = st_['rhat'] > st_['slow_at']
        if slow.any():
            print(f"{r}: slow-mixing minority: {slow.sum()} ruptures ({pct(slow.mean())}) with R-hat > {st_['slow_at']:.4f} (worst {np.nanmax(st_['rhat']):.4f}), "
                  f"carrying {pct(st_['rate'][slow].sum() / st_['rate'].sum())} of the total rate; their effective draws: "
                  f"median {np.median(st_['ess'][slow]):,.0f}, fewest {np.min(st_['ess'][slow]):,.0f}")
        else:
            print(f"{r}: no ruptures with R-hat > {st_['slow_at']:.4f}")
    if any((STATS[r]['rhat'] > STATS[r]['slow_at']).any() for r in runs):
        print('(The threshold is 1.01, or the noise baseline if higher.) These ruptures mix slowly (under theta and spike-and-slab, '
              'mostly ruptures switching on and off), so their means and exceedance probabilities are less precise (the rupture '
              "table gives each one's R-hat and effective draws). Longer runs help them only slowly; moves that exchange the active "
              'role between alternative ruptures would. The replicate comparison below shows whether their stated errors hold.')
    print()
    for r in runs[1:]:
        agreement(runs[0], r, STATS)
    save = a.save or os.path.join(os.path.dirname(out), 'convergence.npz')
    np.savez(save, runs=np.array(runs), rhat=np.array([STATS[r]['rhat'] for r in runs]),
             ess=np.array([STATS[r]['ess'] for r in runs]), slow_at=np.array([STATS[r]['slow_at'] for r in runs]))
    summ = os.path.join(os.path.dirname(save), 'convergence_summary.json')    # for later runs' plans (run_plan.run_record)
    json.dump(dict(targets=targets, runs=[dict({k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                                for k, v in r.items()}, thin=STATS[r['run']]['thin'], burn=STATS[r['run']]['burn'])
                                           for r in rows]), open(summ, 'w'), indent=1)
    print(f'\nwrote {out}, {save} (per-rupture R-hat and effective draws, for make_tables.py) and {summ}')


if __name__ == '__main__':
    main()
