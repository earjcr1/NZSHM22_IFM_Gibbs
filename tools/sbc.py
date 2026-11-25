#!/usr/bin/env python3
"""Simulation-based calibration (SBC; Talts et al. 2018) of the whole sampler, end to end (2026-11-25, the user's request;
docs/THE_WORKS.md). Standalone, overnight, best at 19,000 ruptures.

    python sbc.py OUTDIR --problem cru_clean.npz --rupture-set DIR [--reps 200] [--workers 4] [--sweeps 8000] ...
    python sbc.py OUTDIR --report-only

1. Truths: a long run of the sampler with the data's terms switched off (gibbs.py --sbc-prior): the spike-and-slab
   prior, the summed slip rates' term (here part of the prior) and the hard constraints (positivity, the monotonic MFD,
   the plate rate). One truth every --spacing sweeps of a chain, each with its fractions on; the chains' starts from
   dispersed_starts.py, as the notebook makes them.
2. Replicates: for each truth, gibbs.py --sbc-truth simulates every data row's observation from the likelihood as coded
   (each row's own term, drawn about the truth's prediction; gibbs.sbc_setup) and samples the posterior with the run's
   settings (--gibbs-args, the notebook's by default), its chains started from other prior draws (half-way between
   truths, from other chains). --workers replicates at a time, one thread each; resumable (OUTDIR/ranks/).
3. Ranks: each summary's truth ranked among --draws posterior draws evenly spaced over the kept draws after burn-in.
   If the sampler and the code are right, every summary's ranks are uniform over 0..draws. Summaries: the total rate,
   the ruptures on, each bin's total and fraction on, each slip-rate section's mean prediction and participation rate
   (the summed rate of the ruptures crossing it), each paleo row's prediction.
4. Report (sbc_report.txt, sbc_ranks.png): per summary, a chi-square test of the ranks in 10 bins and their mean and
   sd against uniform's (0.5, 0.289 on 0-1); per family, the share of summaries below p 0.05 against the 5% expected;
   the replicates' fewest effective draws (ranks from draws with fewer effective draws than --draws are biased to the
   ends). Reading: ranks piled at both ends, posterior too narrow; in the middle, too wide; to one end, biased.
What SBC can and cannot see: any inconsistency between the prior run and the posterior runs (wrong weights, Jacobians,
tables, constraints handled differently, recording); not a bug both share (a wrong prior coded the same way in both),
and not whether the model is right. Each slip-rate row is simulated as its own observation (a section's copies get
independent draws); the sampler itself is unchanged by that.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cru_common import as_dense, ess, load_kept, load_problem, magnitude_bins  # noqa: E402

MODEL_ARGS = ('--prior spikeslab:-10:soft --diag-floor=-10 --slip-block S --bins-block MFD --no-samples --swap-cos 0.99 '
              '--swap-cos-cross 0.99 --hyper-every 1 --all-positive --paleo-misfit years --mfd-misfit pdf --slip-misfit exact '
              '--mfd-monotonic --group-weights equal --plate-rate 0.8 --slip-sum --slip-sum-l0 100 --cross-sections between')
STARTS_FIT = ('--paleo-misfit years --mfd-misfit pdf --slip-misfit exact --slip-block S --mfd-monotonic --plate-rate 0.8 '
              '--slip-sum --slip-sum-l0 100 --cross-sections between')


def summaries_setup(P):
    """The summaries' definitions: (names, family of each, f(X) -> (draws x summaries)), X a CSR matrix of rates (draws x
    kept ruptures); the fractions on are added by the caller."""
    G = P['G'].tocsr()
    blk, bn = np.asarray(P['block']), list(P['block_names'])
    srow = np.flatnonzero(blk == bn.index('S'))
    brows, R, _, mlo = magnitude_bins(P, 'MFD')
    prow = np.setdiff1d(np.flatnonzero(np.asarray(P['d']) > 0), np.r_[srow, brows])
    sec = np.asarray(P['section'])[srow]
    su = np.unique(sec)
    A = sp.csr_matrix((np.ones(len(srow)), (np.searchsorted(su, sec), np.arange(len(srow)))), shape=(len(su), len(srow)))
    Am = sp.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A                       # each section's mean over its rows
    cross = ((A @ (G[srow] > 0).astype(np.float64)) > 0).astype(np.float64).tocsr()   # sections x ruptures
    Bm = (G[brows] > 0).astype(np.float64).tocsr()                               # bins x ruptures
    Gs, Gp = G[srow], G[prow]
    names = (['total rate', 'ruptures on'] + [f'bin M{m:.1f} total' for m in mlo]
             + [f'section {s} slip' for s in su] + [f'section {s} participation' for s in su]
             + [f'paleo row {r}' for r in prow])
    fam = (['total', 'total'] + ['bin totals'] * len(mlo) + ['section slip'] * len(su) + ['section participation'] * len(su)
           + ['paleo'] * len(prow))

    def f(X):
        X = sp.csr_matrix(X, dtype=np.float64)
        tot = np.asarray(X.sum(1)).ravel()
        non = np.diff(X.indptr).astype(float)
        bt = (Bm @ X.T).T.toarray()
        sl = (Am @ (Gs @ X.T)).T.toarray()
        pa = (cross @ X.T).T.toarray()
        pp = (Gp @ X.T).T.toarray()
        return np.column_stack([tot, non, bt, sl, pa, pp])
    return names, fam, f, len(mlo)


def run(cmd, log):
    with open(log, 'w') as fh:
        return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser(description='Simulation-based calibration of the sampler (see the module docstring).')
    ap.add_argument('outdir')
    ap.add_argument('--problem', default='cru_clean.npz')
    ap.add_argument('--rupture-set', default=None)
    ap.add_argument('--reps', type=int, default=200)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--chains', type=int, default=4, help='chains per replicate')
    ap.add_argument('--sweeps', type=int, default=8000)
    ap.add_argument('--burn', type=int, default=1000)
    ap.add_argument('--thin', type=int, default=10)
    ap.add_argument('--draws', type=int, default=99, help='posterior draws each truth is ranked among')
    ap.add_argument('--prior-chains', type=int, default=8)
    ap.add_argument('--prior-burn', type=int, default=2000)
    ap.add_argument('--spacing', type=int, default=1000, help='sweeps between truths in a chain of the prior run')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--gibbs-args', default=MODEL_ARGS, help='the model\'s gibbs.py arguments (default: the notebook\'s)')
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.outdir, 'ranks'), exist_ok=True)
    os.makedirs(os.path.join(a.outdir, 'work'), exist_ok=True)
    cfgf = os.path.join(a.outdir, 'sbc_config.json')
    if os.path.exists(cfgf):                       # a resumed calibration keeps its own settings
        cfg = json.load(open(cfgf))
    else:
        if not a.rupture_set:
            raise SystemExit('--rupture-set is needed for a new calibration')
        cfg = dict(problem=os.path.abspath(a.problem), rupture_set=os.path.abspath(a.rupture_set), reps=a.reps,
                   chains=a.chains, sweeps=a.sweeps, burn=a.burn, thin=a.thin, draws=a.draws, prior_chains=a.prior_chains,
                   prior_burn=a.prior_burn, spacing=a.spacing, seed=a.seed, gibbs_args=a.gibbs_args)
        json.dump(cfg, open(cfgf, 'w'), indent=1)
    if not a.report_only:
        simulate(cfg, a.outdir, a.workers)
    report(cfg, a.outdir)


def simulate(cfg, out, workers):
    py, gibbs = sys.executable, os.path.join(HERE, 'gibbs.py')
    model = ['--problem', cfg['problem'], '--rupture-set', cfg['rupture_set']] + cfg['gibbs_args'].split()
    P = load_problem(cfg['problem'])
    work = os.path.join(out, 'work')
    prior = os.path.join(out, 'prior')
    per_chain = int(np.ceil(cfg['reps'] / cfg['prior_chains']))
    sweeps_p = cfg['prior_burn'] + (per_chain + 1) * cfg['spacing']
    if not os.path.exists(prior + '_kept.npz'):
        starts = os.path.join(out, 'prior_starts.npy')
        if not os.path.exists(starts):
            t0 = time.time()
            rc = run([py, os.path.join(HERE, 'dispersed_starts.py'), '--problem', cfg['problem'], '--chains',
                      str(cfg['prior_chains']), '--seed', str(cfg['seed']), '--workers', str(workers), '--out', starts,
                      '--floor', '1e-10', '--bins-block', 'MFD', '--fit-args', '--bins-block', 'MFD', '--floor', '1e-10',
                      '--snap-floor', '--rupture-set', cfg['rupture_set']] + STARTS_FIT.split(),
                     os.path.join(out, 'prior_starts_log.txt'))
            if rc:
                raise SystemExit(f'dispersed_starts.py failed: see {out}/prior_starts_log.txt')
            print(f'prior starts: {time.time() - t0:.0f} s')
        t0 = time.time()
        rc = run([py, gibbs] + model + ['--chains', str(cfg['prior_chains']), '--threads', str(min(workers, 4)),
                                        '--sweeps', str(sweeps_p), '--burn', str(cfg['prior_burn']), '--thin',
                                        str(cfg['thin']), '--seed', str(cfg['seed']), '--init', starts, '--keep-draws',
                                        'all', '--sbc-prior', '--out', prior], prior + '_log.txt')
        if rc:
            raise SystemExit(f'the prior run failed: see {prior}_log.txt')
        print(f'prior run: {cfg["prior_chains"]} chains x {sweeps_p} sweeps in {time.time() - t0:.0f} s')
    Xp, ip = load_kept(prior)
    zp = np.load(prior + '.npz')
    hp = zp['hyper_pi']
    st = cfg['spacing'] // cfg['thin']             # records between truths
    first = cfg['prior_burn'] // cfg['thin'] + st
    truths, pool = [], []
    for c in range(cfg['prior_chains']):
        rec = ip[ip[:, 0] == c, 1]
        pos = {int(r): int(k) for k, r in zip(np.flatnonzero(ip[:, 0] == c), rec)}
        for j in range(per_chain + 1):            # truths every st records; starts half-way between them
            rt, rs = first + j * st, first + j * st - st // 2
            if rt in pos and j < per_chain:
                truths.append((c, rt, pos[rt]))
            if rs in pos:
                pool.append((c, rs, pos[rs]))
    truths = truths[:cfg['reps']]
    print(f'{len(truths)} truths from the prior run ({cfg["spacing"]} sweeps apart in a chain), {len(pool)} starts')
    rng = np.random.default_rng([cfg['seed'], 77])
    queue = []
    for i, (c, rt, k) in enumerate(truths):
        if os.path.exists(os.path.join(out, 'ranks', f'rep{i:04d}.npz')):
            continue
        tf = os.path.join(work, f'truth{i:04d}.npy')
        np.save(tf, as_dense(Xp[k]).astype(np.float64).ravel())
        cand = [p for p in pool if p[0] != c]
        pick = rng.choice(len(cand), cfg['chains'], replace=len(cand) < cfg['chains'])
        sf = os.path.join(work, f'starts{i:04d}.npy')
        np.save(sf, np.vstack([as_dense(Xp[cand[q][2]]).astype(np.float64).ravel() for q in pick]))
        queue.append((i, tf, sf, hp[c, rt]))
    names, fam, f, nb = summaries_setup(P)
    running, t0, done = [], time.time(), 0
    while queue or running:
        while queue and len(running) < workers:
            i, tf, sf, pi_t = queue.pop(0)
            o = os.path.join(work, f'rep{i:04d}')
            cmd = [py, gibbs] + model + ['--chains', str(cfg['chains']), '--threads', '1', '--sweeps', str(cfg['sweeps']),
                                         '--burn', str(cfg['burn']), '--thin', str(cfg['thin']), '--seed',
                                         str(1000 + i), '--init', sf, '--keep-draws', 'all', '--sbc-truth', tf,
                                         '--sbc-seed', str(i), '--out', o]
            fh = open(o + '_log.txt', 'w')
            running.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT), fh, i, tf, sf, pi_t, o))
        time.sleep(2)
        for item in list(running):
            p_, fh, i, tf, sf, pi_t, o = item
            if p_.poll() is None:
                continue
            fh.close()
            running.remove(item)
            if p_.returncode:
                print(f'replicate {i} failed (see {o}_log.txt); left for a rerun')
                continue
            rank_one(i, tf, o, pi_t, f, cfg, out)
            for g_ in glob.glob(o + '*'):
                if not g_.endswith('_log.txt'):
                    os.remove(g_)
            os.remove(tf)
            os.remove(sf)
            done += 1
            el = time.time() - t0
            print(f'replicate {i} done ({done} this session, {el / done:.0f} s each with {workers} at a time)', flush=True)


def rank_one(i, tf, o, pi_t, f, cfg, out):
    """Ranks of truth i's summaries among the replicate's posterior draws, with their effective draws."""
    x = np.load(tf)
    X, idx = load_kept(o)
    z = np.load(o + '.npz')
    hp = z['hyper_pi']
    ch = np.unique(idx[:, 0])
    per = min(int(np.sum(idx[:, 0] == c)) for c in ch)
    order = np.concatenate([np.flatnonzero(idx[:, 0] == c)[np.argsort(idx[idx[:, 0] == c, 1])][:per] for c in ch])
    S = f(X[order])                                        # chains*per x summaries, chain-major
    S = np.column_stack([S, hp[idx[order, 0], idx[order, 1]]])
    st = np.concatenate([f(sp.csr_matrix(x[None, :]))[0], pi_t])
    arr = S.reshape(len(ch), per, -1)
    es = np.array([ess(arr[:, :, j]) for j in range(arr.shape[2])])
    pick = np.linspace(0, len(order) - 1, cfg['draws']).round().astype(int)
    D = S[pick]
    rng = np.random.default_rng([cfg['seed'], i, 5])
    less = np.sum(D < st[None, :], 0)
    ties = np.sum(D == st[None, :], 0)
    rank = less + np.floor(rng.random(len(st)) * (ties + 1)).astype(int)   # ties broken at random (zeros, exact repeats)
    np.savez(os.path.join(out, 'ranks', f'rep{i:04d}.npz'), rank=rank, ess=es, truth=st)


def report(cfg, out):
    from scipy.stats import chi2 as chi2d
    P = load_problem(cfg['problem'])
    names, fam, _, nb = summaries_setup(P)
    names = names + [f'bin {j} fraction on' for j in range(nb)]
    fam = fam + ['fractions on'] * nb
    files = sorted(glob.glob(os.path.join(out, 'ranks', 'rep*.npz')))
    if not files:
        print('no replicates yet')
        return
    R = np.array([np.load(f_)['rank'] for f_ in files])
    E = np.array([np.load(f_)['ess'] for f_ in files])
    L = cfg['draws']
    n = len(R)
    nbins = 10
    u = (R + 0.5) / (L + 1)
    H = np.array([np.histogram(u[:, j], bins=nbins, range=(0, 1))[0] for j in range(R.shape[1])])
    ex = n / nbins
    X2 = ((H - ex) ** 2 / ex).sum(1)
    p = chi2d.sf(X2, nbins - 1)
    lines = [f'SBC: {n} replicates ({cfg["chains"]} chains x {cfg["sweeps"]} sweeps, burn {cfg["burn"]}), each truth ranked among '
             f'{L} posterior draws; {R.shape[1]} summaries', '']
    low = np.median(E, 0)
    lines.append(f'effective draws per replicate (median over replicates): fewest {low.min():.0f} ({names[int(np.argmin(low))]}); '
                 f'replicates with some summary below {L}: {int(np.sum((E < L).any(1)))} of {n}')
    lines.append('')
    lines.append('per family: summaries with p < 0.05 (5% expected), < 0.01 (1%); mean rank and its sd (0.500, 0.289 if uniform)')
    for fm in dict.fromkeys(fam):
        j = [k for k, f_ in enumerate(fam) if f_ == fm]
        lines.append(f'  {fm:24s} {len(j):4d} summaries: {np.mean(p[j] < 0.05):5.1%} below 0.05, {np.mean(p[j] < 0.01):5.1%} '
                     f'below 0.01; mean rank {u[:, j].mean():.3f}, sd {u[:, j].std():.3f}')
    lines.append('')
    lines.append('the 20 summaries least like uniform (chi-square over 10 bins; Bonferroni bar p < '
                 f'{0.01 / len(p):.1e}):')
    for k in np.argsort(p)[:20]:
        lines.append(f'  {"!" if p[k] < 0.01 / len(p) else " "} {names[k][:40]:40s} p {p[k]:.2e}  mean {u[:, k].mean():.3f} '
                     f'sd {u[:, k].std():.3f}  counts ' + ' '.join(f'{c_:3d}' for c_ in H[k]))
    txt = '\n'.join(lines)
    print(txt)
    open(os.path.join(out, 'sbc_report.txt'), 'w').write(txt + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import binom
    show = [0, 1] + list(np.argsort(p)[:10])
    show = list(dict.fromkeys(show))[:12]
    fig, axs = plt.subplots(3, 4, figsize=(11, 7.5), constrained_layout=True)
    lo_, hi_ = binom.ppf(0.005, n, 1 / nbins), binom.ppf(0.995, n, 1 / nbins)
    for ax, k in zip(axs.ravel(), show):
        ax.axhspan(lo_, hi_, color='#d9d8d4', lw=0)
        ax.axhline(ex, color='#6e6d69', lw=0.8)
        ax.bar((np.arange(nbins) + 0.5) / nbins, H[k], width=0.9 / nbins, color='#0060c0')
        ax.set_title(f'{names[k][:34]}\np {p[k]:.1e}', fontsize=8)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=7)
    for ax in axs.ravel()[len(show):]:
        ax.axis('off')
    fig.suptitle(f'SBC rank histograms: {n} replicates; grey: 99% range for each bar if uniform', fontsize=10)
    fig.savefig(os.path.join(out, 'sbc_ranks.png'), dpi=130)
    print(f'wrote {out}/sbc_report.txt and sbc_ranks.png')


if __name__ == '__main__':
    main()
