"""NEUTRAL_PRIOR (2026-11-27): per-rupture weights on spike-and-slab's prior odds, so that the prior pulls the slip rates
nowhere in particular.

Spike-and-slab treats every rupture in a magnitude bin alike: each is on with its bin's fraction and, when on, has the
bin's slab. The slip-rate profile that prior implies (each rupture its equal share R_b / n_b of its bin's target, summed
over the ruptures covering a subsection) follows the rupture set's combinatorics, not the data: a fault's middle is
covered by more ruptures than its ends (Field, Milner & Page 2021, BSSA 111, p. 4), and junctions crowded with
near-duplicate ruptures collect more prior mass. At 630k that profile gives the Alpine Fault's Resolution - Five Fingers
section 0.30 of its target, and its log ratio to the targets correlates at 0.69 with the posterior's (2026-11-27).

The neutral prior reweights the ruptures' prior odds of being on, logit pi_r = logit pi_b + o_r, o_r = ln w_r, with the
weights w closest to uniform (least relative entropy, sum w ln w - w + 1) such that
  - in each bin the weights average 1 (sum over b's ruptures of w_r = n_b), so the bin's fraction on keeps its meaning
    and the bins' totals are untouched, and
  - the slip-rate profile the weighted prior implies, sum_r G_sr (R_b / n_b) w_r, matches the targets' shape: kappa d_s,
    kappa the unweighted prior's overall level against the targets (only the shape is matched, not the level), to a
    relative tolerance TOL (a Gaussian penalty, so that targets no weighting can reach cost a finite amount).
The prior uses the targets' central values only, not their uncertainties; it adds no likelihood term.

Solved through its dual, a smooth concave problem in one multiplier per slip-rate row (the bins' multipliers in closed
form): w_r = n_b exp(a_r) / sum_{r' in b} exp(a_r'), a = A^T lam, A_sr = G_sr e_r / (kappa d_s); maximize
sum_s lam_s - TOL^2 |lam|^2 / 2 - sum_b n_b ln(sum_{r in b} exp(a_r) / n_b), by L-BFGS. The offsets are rounded to
OFFSET_STEP (so the sampler's update of each bin's fraction is exact over a short table of distinct values) and clipped
to +-OFFSET_MAX.

    python neutral_prior.py --problem cru_clean.npz --out neutral_prior.npz [--tol 0.05]

writes neutral_prior.npz (offsets, one per column of the cleaned problem; the profile before and after; the settings)
and prints a summary; gibbs.py and dispersed_starts.py take it with --neutral-prior FILE."""
import argparse
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cru_common import bin_targets, load_problem   # noqa: E402

TOL = 0.05             # the profile's relative tolerance against the targets' shape
THREADS = 4            # threads for the sparse products (2026-11-27: 86% of the solve; bit-identical to scipy's)

_MV_SRC = r"""
#include <stdint.h>
/* y[i] = sum_p data[p] x[indices[p]] over rows r0..r1-1 of a CSR matrix, each row summed in order from 0, as scipy's
   csr_matvec does, so a product split over threads by rows equals scipy's bit for bit */
void csr_matvec_rows(int64_t r0, int64_t r1, const int64_t *indptr, const int32_t *indices, const double *data,
                     const double *x, double *y) {
    for (int64_t i = r0; i < r1; i++) {
        double s = 0.0;
        for (int64_t p = indptr[i]; p < indptr[i + 1]; p++) s += data[p] * x[indices[p]];
        y[i] = s;
    }
}
"""
_MV = {}


def _mv_lib():
    """The threaded product's C function, compiled once (cached by source hash, as gibbs.py's kernel), or None."""
    if 'lib' in _MV:
        return _MV['lib']
    import ctypes, hashlib, subprocess
    try:
        h = hashlib.sha1(_MV_SRC.encode()).hexdigest()[:12]
        cache = os.path.join(os.path.expanduser('~'), '.cache', 'cru_gibbs')
        os.makedirs(cache, exist_ok=True)
        lib = os.path.join(cache, f'csrmv_{h}' + ('.dylib' if sys.platform == 'darwin' else '.so'))
        if not os.path.exists(lib):
            src = os.path.join(cache, f'csrmv_{h}.c')
            open(src, 'w').write(_MV_SRC)
            subprocess.run([os.environ.get('CC', 'cc'), '-O3', '-shared', '-fPIC', '-o', lib, src], check=True,
                           capture_output=True)
        L = ctypes.CDLL(lib)
        P, I = ctypes.c_void_p, ctypes.c_int64
        L.csr_matvec_rows.argtypes = [I, I, P, P, P, P, P]
        L.csr_matvec_rows.restype = None
        _MV['lib'] = L
    except Exception:                                   # no compiler: scipy's product, single-threaded
        _MV['lib'] = None
    return _MV['lib']


class _ThreadedCSR:
    """A CSR matrix's product with a vector, its rows split over THREADS threads (ctypes releases the GIL), each row
    summed as scipy sums it; falls back to scipy's product without a compiler."""

    def __init__(self, M, threads=THREADS):
        M = sp.csr_matrix(M)
        M.sort_indices()
        self.M = M
        self.indptr = np.ascontiguousarray(M.indptr, np.int64)
        self.indices = np.ascontiguousarray(M.indices, np.int32)
        self.data = np.ascontiguousarray(M.data, np.float64)
        self.shape = M.shape
        nnz_cum = self.indptr                            # the rows split so that each thread has about equal entries
        cuts = np.searchsorted(nnz_cum, np.linspace(0, nnz_cum[-1], threads + 1)[1:-1])
        self.bounds = np.r_[0, cuts, M.shape[0]].astype(np.int64)
        self.lib = _mv_lib() if threads > 1 else None

    def __matmul__(self, x):
        if self.lib is None:
            return self.M @ x
        import threading
        x = np.ascontiguousarray(x, np.float64)
        y = np.empty(self.shape[0])
        P_ = lambda a: a.ctypes.data
        args = (P_(self.indptr), P_(self.indices), P_(self.data), P_(x), P_(y))
        th = [threading.Thread(target=self.lib.csr_matvec_rows, args=(int(r0), int(r1), *args))
              for r0, r1 in zip(self.bounds[:-1], self.bounds[1:]) if r1 > r0]
        [t.start() for t in th]
        [t.join() for t in th]
        return y
OFFSET_STEP = 0.01     # offsets rounded to this (natural log units)
OFFSET_MAX = 7.0       # and clipped to +-this (a factor of about 1100 either way)
IRLS_ROUNDS = 30       # the log penalty's reweighting rounds, at most (30 since 2026-11-27, the user's choice)
OFFSET_SETTLE = 0.005  # the rounds stop once no offset moves by more than this (half OFFSET_STEP; the user, 2026-11-27)


def _bins(P, rows):
    Gr = P['G'].tocsr()
    bins = np.full(P['G'].shape[1], -1, np.int64)
    for k, j in enumerate(rows):
        bins[Gr.indices[Gr.indptr[j]:Gr.indptr[j + 1]]] = k
    return bins


def slip_rows(P):
    """The cleaned problem's slip-rate rows (block 'S')."""
    names = list(P['block_names'])
    if 'S' not in names:
        raise SystemExit("neutral prior: the problem has no slip-rate block 'S'")
    return np.flatnonzero(np.asarray(P['block']) == names.index('S'))


def weights(P, tol=TOL, bins_block='MFD', maxiter=200, verbose=True):
    """The neutral prior's offsets (see the module's docstring) and a summary dict. The dual, in one multiplier per
    slip-rate row, is solved by Newton's method with a trust region (scipy's trust-ncg), the Hessian applied as
    tol^2 I + A (D - sum_b w_b w_b' / n_b) A' (D = diag(w), w_b the weights of bin b's ruptures), two sparse products."""
    Rb, brows = bin_targets(P, bins_block)
    bins = _bins(P, brows)
    if (bins < 0).any():
        raise SystemExit(f'neutral prior: {int((bins < 0).sum())} ruptures are in no bin')
    B = len(brows)
    nb = np.bincount(bins, minlength=B).astype(float)
    e = Rb[bins] / nb[bins]                                  # each rupture's equal share of its bin's target
    rows = slip_rows(P)
    d = P['d'][rows]
    Gs = sp.csr_matrix(P['G'])[rows]
    pred0 = Gs @ e                                           # the unweighted prior's profile
    ok = (d > 0) & (pred0 > 0)
    kappa = pred0[ok].sum() / d[ok].sum()
    A0 = sp.csr_matrix(sp.diags(1.0 / (kappa * d[ok])) @ Gs[ok] @ sp.diags(e))
    A, At = _ThreadedCSR(A0), _ThreadedCSR(A0.T.tocsr())   # the products threaded, bit-identical to scipy's
    order = np.argsort(bins, kind='stable')
    starts = np.searchsorted(bins[order], np.arange(B))
    cache = {}

    def w_of(lam):
        key = lam.tobytes()
        if cache.get('key') != key:
            a = At @ lam
            mx = np.maximum.reduceat(a[order], starts)       # per-bin max, for a stable log-sum-exp
            ex = np.exp(a - mx[bins])
            S_ = np.bincount(bins, weights=ex, minlength=B)
            cache.update(key=key, w=nb[bins] * ex / S_[bins], lse=np.log(S_ / nb) + mx)
        return cache['w'], cache['lse']

    t2 = np.full(A.shape[0], tol ** 2)                       # each row's tolerance^2 (reweighted below)

    def f(lam):                                              # the dual's negative, to minimize
        w, lse = w_of(lam)
        return -(lam.sum() - 0.5 * lam @ (t2 * lam) - nb @ lse)

    def jac(lam):
        w, _ = w_of(lam)
        return -(1.0 - t2 * lam - A @ w)

    def hessp(lam, v):
        w, _ = w_of(lam)
        u = At @ v
        wu = w * u
        cb = np.bincount(bins, weights=wu, minlength=B) / nb  # each bin's share: sum_b w_b (w_b' u) / n_b
        return t2 * v + A @ (wu - w * cb[bins])

    from scipy.optimize import minimize
    lam, nit, o_prev, rounds = np.zeros(A.shape[0]), 0, None, 0
    for it in range(IRLS_ROUNDS):                            # the log penalty, sum ln(pred / target)^2 / (2 tol^2), by
        res = minimize(f, lam, jac=jac, hessp=hessp, method='trust-ncg',   # iteratively reweighted linear ones: each
                       options=dict(maxiter=maxiter, gtol=1e-6))           # row's tolerance set so that its linear
        lam, nit = res.x, nit + int(res.nit)                               # penalty equals its log one where it stands
        w, _ = w_of(lam)
        rounds = it + 1
        o_now = np.clip(np.log(np.maximum(w, 1e-300)), -OFFSET_MAX, OFFSET_MAX)   # the offsets as the sampler would take
        dmax = np.inf if o_prev is None else float(np.max(np.abs(o_now - o_prev)))   # them, before rounding
        o_prev = o_now
        x = np.maximum(A @ w, 1e-12)                         # pred / target
        om = np.where(np.abs(x - 1) > 1e-6, (np.log(x) / np.where(np.abs(x - 1) > 1e-6, x - 1, 1.0)) ** 2, 1.0)
        t2_new = tol ** 2 / np.maximum(om, 1e-6)
        if verbose:
            print(f'  round {it + 1}: rms of ln(profile / targets) {np.sqrt(np.mean(np.log(x) ** 2)):.3f} ({res.nit} Newton '
                  f'iterations; offsets moved at most {dmax:.4f})', flush=True)
        if np.allclose(t2_new, t2, rtol=1e-3) or dmax < OFFSET_SETTLE:   # settled: no offset moved by half the rounding
            break                                                         # step, so the rounded offsets are those of more rounds
        t2 = np.sqrt(t2 * t2_new)                            # half a step, in log: undamped, the rounds oscillate
        cache.clear()
    res.nit = nit
    w, _ = w_of(lam)
    off = np.clip(np.round(np.log(w) / OFFSET_STEP) * OFFSET_STEP, -OFFSET_MAX, OFFSET_MAX)
    for _ in range(3):                                       # each bin's mean back to 1 after rounding and clipping
        w_used = np.exp(off)
        w_used *= (nb / np.bincount(bins, weights=w_used, minlength=B))[bins]
        off = np.clip(np.round(np.log(w_used) / OFFSET_STEP) * OFFSET_STEP, -OFFSET_MAX, OFFSET_MAX)
    w_used = np.exp(off)
    pred1 = Gs @ (e * w_used)
    r0 = np.log(pred0[ok] / (kappa * d[ok]))
    r1 = np.log(pred1[ok] / (kappa * d[ok]))
    info = dict(kappa=float(kappa), tol=float(tol), iterations=int(res.nit), converged=bool(res.success),
                gnorm=float(np.abs(jac(lam)).max()),
                rows=int(ok.sum()), rms_before=float(np.sqrt(np.mean(r0 ** 2))), rms_after=float(np.sqrt(np.mean(r1 ** 2))),
                within10_before=float(np.mean(np.abs(r0) < np.log(1.1))), within10_after=float(np.mean(np.abs(r1) < np.log(1.1))),
                off_q=np.percentile(off, [0.1, 1, 10, 50, 90, 99, 99.9]), clipped=int((np.abs(off) >= OFFSET_MAX).sum()),
                kl_per_rupture=float(np.mean(w_used * np.log(w_used) - w_used + 1)),
                bin_mean=float(np.abs(np.bincount(bins, weights=w_used, minlength=B) / nb - 1).max()))
    if verbose:
        print(f'neutral prior: {len(off)} ruptures in {B} bins, {info["rows"]} slip-rate rows; the unweighted prior\'s '
              f'profile at {kappa:.3g} x the targets overall; Newton (trust-ncg) {info["iterations"]} iterations, largest '
              f'gradient {info["gnorm"]:.1e}' + ('' if info['converged'] else f' (not converged: {res.message})'))
        print(f'  profile against the targets\' shape, rms of ln ratio: {info["rms_before"]:.3f} -> {info["rms_after"]:.3f}; '
              f'rows within 10%: {100 * info["within10_before"]:.0f}% -> {100 * info["within10_after"]:.0f}%')
        q = info['off_q']
        print(f'  offsets ln w: 0.1/1/10/50/90/99/99.9%: ' + ' '.join(f'{v:+.2f}' for v in q)
              + f'; {info["clipped"]} at +-{OFFSET_MAX:g}; mean relative entropy {info["kl_per_rupture"]:.3f}; each bin\'s '
              f'mean weight within {info["bin_mean"]:.1e} of 1')
    return off, dict(info, pred0=pred0, pred1=pred1, d=d, kappa_d=kappa * d, rows=rows, ok=ok, bins=bins)


def load_offsets(path, n):
    """--neutral-prior FILE: the offsets, checked against the problem's columns."""
    z = np.load(path)
    off = np.ascontiguousarray(z['offset'], np.float64)
    if off.shape != (n,):
        raise SystemExit(f'{path}: {off.shape[0]} offsets for {n} ruptures; make it again for this problem')
    return off


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--problem', default='cru_clean.npz')
    ap.add_argument('--out', default='neutral_prior.npz')
    ap.add_argument('--tol', type=float, default=TOL, help=f'the profile\'s relative tolerance ({TOL:g})')
    ap.add_argument('--bins-block', default='MFD')
    a = ap.parse_args()
    P = load_problem(a.problem)
    off, info = weights(P, a.tol, a.bins_block)
    np.savez(a.out, offset=off, tol=a.tol, kappa=info['kappa'], rows=info['rows'], pred0=info['pred0'],
             pred1=info['pred1'], kappa_d=info['kappa_d'], rms_before=info['rms_before'], rms_after=info['rms_after'])
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
