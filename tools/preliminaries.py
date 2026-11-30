#!/usr/bin/env python3
"""preliminaries.py -- load, clean and characterise the inverse problem  G m ~ d,  lo <= m <= hi.

    python preliminaries.py --A cru_A.txt --d cru_D.txt --out cru_clean.npz

Cleaning: (1) rows containing any entry with |value| > --huge (the 1e20/1e21 penalty rows that force parameters
to zero) are removed from G and d, together with the parameters they apply to; (2) all-zero rows and columns are
removed (rows that constrained only removed parameters, or were empty to begin with: they add only a constant to
chi^2), so N counts only rows that carry data.  --keep-empty-rows keeps them: same posterior, larger N.
Between the two, a row after the slip-rate rows with a target of 0 and a single entry left is a soft zero-forcing
penalty on that parameter (1e4 in the NZSHM22 inputs, a legacy weight): its parameter is forced to zero as the penalty
rows' are, and removed with the row. In the corrected 2e4 inputs every such row is on a parameter a penalty row already
removes; in the 211k inputs 301 are not. --keep-soft-penalties keeps them as the inputs give them (soft caps).
Slip-rate sections (--slip-sections, 'auto' by default): a fault section's slip rate, copied to each of its k
subsections, is one measurement, so the rows of each run of copies (identical targets and identical coefficients for
the ruptures they share) are divided by sqrt(k) and the measurement counts once; rows unlike their neighbours (k = 1,
as in a geodetic model) are unchanged. 'none' keeps every row as its own measurement (the inputs as given; a
sensitivity test); a file of 'original_row section' lines sets the sections instead. The cleaned problem records each
row's scale, its section and the expected chi^2 of a model that matches the truth (the fit check).
MFD uncertainty (--mfd-uncertainty, 'as-given' by default): the magnitude bins' uncertainties as the inputs give them,
each bin its own measurement. 'two-measurements' counts the bins as the projection of two measurements they are, the
rate of M>=5 earthquakes and the b-value, so that together they carry two measurements' worth of information, not one
per bin: every bin's uncertainty is multiplied by sqrt(B / 2) for B bins (3 for 18), that is, its row of G and d is
divided by it, as a slip-rate section's copies are divided by sqrt(k). A number sets the relative uncertainty (one sd)
of the M7.0-7.1 bin (0.1 reproduces the NZSHM22 inputs). Either way the bin-to-bin shape of the inputs' uncertainties is
kept (it is set where the inputs are built). Magnitudes count the bin rows up from --lowest-bin (6.80-6.90) in
steps of --bin-width (0.1) in their original order, as plot_rate_magnitude.py does. The cleaned problem records the
setting and the multiplier (mfd_uncertainty, mfd_scale), and row_scale includes it. The fit check still counts one
measurement per bin: a draw's bin totals scatter independently, within their widened uncertainties.
Writes the cleaned problem (--out), all diagnostics (prelim_results.npz), a summary (prelim_summary.txt), with --figure
a figure of the diagnostics (prelim.png: on request since 2026-11-17, the notebook does not ask for it) and, in a folder of its own next to --out, nnls/, the best fit as rate vectors (nnls_vectors.npz: a
`mean` column in the original rupture numbering, as the notebook's rate vectors, for plot_rate_magnitude.py,
plot_slip_rates.py, plot_paleo_rates.py and make_solution.py; nnls_vectors.csv: the same as a table with the rows of
rate_vectors.csv, one per rupture of the inputs, columns rupture, penalised and best_fit, removed ruptures 0); for
--out other than cru_clean.npz these names get the --out stem as a prefix. Copies left beside --out by the layout
before nnls/ are removed.
Nothing here forms a dense copy of G or anything n x n: the near-duplicate search compares each column only with the
columns that can pass its cosine threshold (an exact pruning), the best fit works on the sparse G with an updated QR
factorization, and the resolution diagonal takes G a block of columns at a time. At 2e5 ruptures (2,395 rows) the
whole step takes about a minute on an M2, with 3 GB of memory: the best fit 25 s, the near-duplicate search 13 s.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from scipy.linalg import qr, qr_delete, qr_insert, solve_triangular
from scipy.sparse.csgraph import connected_components

from cru_common import (fmt_rate, load_colt_sparse, load_vector, save_problem, load_problem, column_norms, describe, detect_bin_rows,
                        check_bin_rows, check_slip_rows, relabel_rows, slip_sections, chi2_expectation, mfd_uncertainty,
                        scale_rows, magnitude_bins)

LOG = []


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# --------------------------------------------------------------------------- cleaning
def clean(A, d, huge, drop_empty_rows=True, force_soft=True, drop_rows=(), drop_cols=()):
    """0) remove drop_rows and drop_cols (CSEP_REGION's: the slip-rate rows of the subsections, and the ruptures,
    entirely outside the CSEP region); a row left empty by them alone goes too, as an empty row;
    1) remove the penalty rows (any |entry| > huge) from G and d, and the parameters (columns) they apply to;
    1b) after the slip-rate rows (which end at the first zero-forcing row), a row with a target of 0 and a single entry
    left is a soft zero-forcing penalty on that parameter: if force_soft, the parameter is forced to zero as the penalty
    rows' are (removed), and the row with it;
    2) remove all-zero columns, and all-zero rows if drop_empty_rows.  Returns G, d, kept indices, info."""
    A = sp.csr_matrix(A)
    N, n = A.shape
    pen_r = np.flatnonzero(np.asarray((abs(A) > huge).sum(1)).ravel() > 0)
    pen_c = np.unique(A[pen_r].indices)
    raw_empty = np.flatnonzero(np.diff(A.indptr) == 0)
    drop_rows, drop_cols = np.asarray(drop_rows, int), np.asarray(drop_cols, int)
    drop_emptied = np.zeros(0, int)                      # rows whose every entry is on a dropped column
    if len(drop_cols):
        on_drop = np.zeros(n, bool)
        on_drop[drop_cols] = True
        nz = np.diff(A.indptr)
        cnt = np.zeros(N, int)
        cnt[nz > 0] = np.add.reduceat(on_drop[A.indices].astype(int), A.indptr[:-1][nz > 0])
        drop_emptied = np.setdiff1d(np.flatnonzero((cnt == nz) & (nz > 0)), drop_rows)
    keep_r = np.setdiff1d(np.arange(N), np.union1d(pen_r, drop_rows))
    keep_c = np.setdiff1d(np.arange(n), np.union1d(pen_c, drop_cols))
    G = A[keep_r][:, keep_c].tocsr()
    step1 = G.shape
    zr = np.flatnonzero(np.diff(G.indptr) == 0)
    emptied = np.setdiff1d(keep_r[zr], np.union1d(raw_empty, drop_emptied))
    cand = np.concatenate([pen_r, raw_empty, emptied])   # zero-forcing rows so far (target 0): the first ends the slip rates
    cand = cand[d[cand] == 0]
    first = int(cand.min()) if cand.size else 0
    one = keep_r[np.diff(G.indptr) == 1]
    soft_r = one[(d[one] == 0) & (one >= first)]
    soft_c = np.unique(A[soft_r][:, keep_c].indices) if len(soft_r) else np.zeros(0, int)
    soft = dict(soft_r=soft_r, soft_c=keep_c[soft_c] if len(soft_r) else soft_c, soft_forced=bool(force_soft),
                soft_values=np.unique(A[soft_r][:, keep_c].data) if len(soft_r) else np.array([]))
    if force_soft and len(soft_r):
        keep_r = np.setdiff1d(keep_r, soft_r)
        keep_c = np.setdiff1d(keep_c, soft['soft_c'])
        G = A[keep_r][:, keep_c].tocsr()
        zr = np.flatnonzero(np.diff(G.indptr) == 0)
    zc = np.flatnonzero(np.diff(G.tocsc().indptr) == 0)
    info = dict(pen_r=pen_r, pen_c=pen_c, pen_values=np.unique(A[pen_r].data), step1=step1, raw_empty=raw_empty,
                emptied=emptied, emptied_entries=np.unique(A[emptied].data) if len(emptied) else np.array([]),
                emptied_on_removed=bool(np.isin(A[emptied].indices, pen_c).all()) if len(emptied) else True,
                zero_rows=keep_r[zr], zero_cols=keep_c[zc], chi2_const=float(np.sum(d[keep_r[zr]] ** 2)),
                step1b=G.shape, drop_rows=drop_rows, drop_cols=drop_cols, drop_emptied=drop_emptied, **soft)
    if drop_empty_rows:
        keep_r = np.delete(keep_r, zr)
    keep_c = np.delete(keep_c, zc)
    G = A[keep_r][:, keep_c].tocsc()
    info['negatives'] = int(np.sum(G.data < 0))
    return G, d[keep_r], keep_r, keep_c, info


def detect_slip_rows(d_raw, info, keep_r):
    """The slip-rate rows: the leading rows of the raw matrix, up to the first zero-forcing penalty row, that is, the
    first row whose right-hand side is 0 and whose entries are all on penalised ruptures (or which has none). A
    slip-rate row with a zero right-hand side still involves unpenalised ruptures, so it does not end the block.
    Returns (cleaned indices of the block's rows, original boundary row, first zero in the raw d) or None."""
    cand = np.concatenate([np.asarray(info[k], dtype=int).ravel() for k in ('emptied', 'raw_empty', 'pen_r')])
    cand = cand[d_raw[cand] == 0] if cand.size else cand
    if cand.size == 0 or cand.min() == 0:
        return None
    end = int(cand.min())
    rows = np.flatnonzero(keep_r < end)
    zeros = np.flatnonzero(d_raw == 0)
    return (rows, end, int(zeros[0]) if zeros.size else None) if rows.size else None


def row_blocks(G, keep_r, spec=None, min_rows=5):
    """Row blocks for reporting.  spec 'S=0-387,MFD=695-713,...' (original row numbers) names them explicitly;
    otherwise contiguous runs of rows whose nonzeros share one value ('const') or vary ('var'), with runs shorter
    than min_rows merged into the preceding block.  All-zero rows always form one block named 'empty'."""
    nr = G.shape[0]
    Gr = sp.csr_matrix(G)
    empty = np.diff(Gr.indptr) == 0
    block = np.full(nr, -1, dtype=np.int32)
    names, ranges = [], []
    if spec:
        for b, item in enumerate(spec.split(',')):
            nm, rg = item.split('=')
            a, z = map(int, rg.split('-'))
            block[(keep_r >= a) & (keep_r <= z) & ~empty] = b
            names.append(nm.strip())
            ranges.append(rg.strip())
        if ((block < 0) & ~empty).any():
            block[(block < 0) & ~empty] = len(names)
            names.append('other')
            ranges.append('rest')
    else:
        kind = []
        for j in range(nr):
            v = Gr.data[Gr.indptr[j]:Gr.indptr[j + 1]]
            kind.append('empty' if len(v) == 0 else ('const' if np.ptp(v) <= 1e-9 * abs(v).max() else 'var'))
        runs = []                                   # [start, stop, kind] over non-empty rows
        prev = None
        for j in np.flatnonzero(~empty):
            if runs and kind[j] == runs[-1][2] and keep_r[j] == keep_r[prev] + 1 and prev == j - 1:
                runs[-1][1] = j + 1
            else:
                runs.append([j, j + 1, kind[j]])
            prev = j
        merged = []
        for r in runs:
            adj = merged and keep_r[r[0]] == keep_r[merged[-1][1] - 1] + 1 and r[0] == merged[-1][1]
            if adj and (r[1] - r[0] < min_rows or r[2] == merged[-1][2]):
                merged[-1][1] = r[1]
            else:
                merged.append(list(r))
        for b, (a, z, k) in enumerate(merged):
            block[a:z] = b
            names.append(f'B{b}:{k}')
            ranges.append(f'{keep_r[a]}-{keep_r[z - 1]}')
    if empty.any():
        block[empty] = len(names)
        names.append('empty')
        ranges.append(f'{int(empty.sum())} rows')
    return block, names, ranges


# --------------------------------------------------------------------------- best fit
def nnls_lawson_hanson(G, d, tol=None, max_outer=None, threads=None):
    """Lawson-Hanson active-set NNLS for a wide G (N << n), sparse or dense. Never forms G^T G or a dense copy of G: the
    gradients are sparse products, split by column blocks over threads (the same sums as G.T @ r), the predictions sum
    over the nonzero rates only (the same sums as G @ x, without the zero terms), and the passive set's least-squares
    problem is solved from a QR factorization of its columns, updated as columns enter and leave (scipy.linalg.qr_insert
    / qr_delete) rather than recomputed."""
    G = sp.csc_matrix(G)
    N, n = G.shape
    threads = threads or min(4, os.cpu_count() or 1)
    cuts = np.linspace(0, n, threads + 1).astype(int)
    GT = [sp.csr_matrix(G[:, c0:c1].T) for c0, c1 in zip(cuts[:-1], cuts[1:])]
    x = np.zeros(n)
    P = np.zeros(n, bool)
    idx, QR = [], [None, None]                       # passive columns, in factorization order, and the QR of G[:, idx]

    def insert(j):                                   # returns False if column j is numerically dependent on the others
        u = G[:, j].toarray().ravel()
        if idx:
            QR[:] = qr_insert(QR[0], QR[1], u, len(idx), which='col', overwrite_qru=True, check_finite=False)
        else:
            QR[:] = qr(u[:, None], check_finite=False)
        idx.append(j)
        return abs(QR[1][len(idx) - 1, len(idx) - 1]) > 1e-12 * np.linalg.norm(u)

    def delete(p):
        if len(idx) == 1:
            QR[:] = [None, None]
        else:
            QR[:] = qr_delete(QR[0], QR[1], p, which='col', overwrite_qr=True, check_finite=False)
        del idx[p]

    def solve():
        k = len(idx)
        return solve_triangular(QR[1][:k, :k], QR[0][:, :k].T @ d, check_finite=False)

    with ThreadPoolExecutor(threads) as pool:
        def gradient(res):                           # G^T res, one block of columns per thread
            w = np.empty(n)

            def part(k):
                w[cuts[k]:cuts[k + 1]] = GT[k] @ res
            list(pool.map(part, range(threads)))
            return w

        w = gradient(d)
        if tol is None:
            tol = 1e-9 * np.abs(w).max()
        tabu = -1
        for it in range(max_outer or 3 * n):
            wc = np.where(P, -np.inf, w)
            if tabu >= 0:
                wc[tabu] = -np.inf
            j = int(np.argmax(wc))
            if not wc[j] > tol:
                break
            P[j] = True
            independent = insert(j)
            first = True
            while True:
                if not idx:                          # every passive column left: the solution is 0, as an empty solve gives
                    x[:] = 0.0
                    break
                s = solve() if independent else None
                if s is not None and np.all(s > 0):
                    x[:] = 0.0
                    x[idx] = s
                    tabu = -1
                    break
                if first and (s is None or s[-1] <= 0):  # numerically degenerate entry (j is the last column): skip it this round
                    delete(len(idx) - 1)
                    P[j] = False
                    tabu = j
                    break
                first = False
                ia = np.array(idx)
                neg = s <= 0
                xi = x[ia]
                ratio = xi[neg] / (xi[neg] - s[neg])
                alpha = np.min(ratio)
                x[ia] = xi + alpha * (s - xi)
                x[ia[np.flatnonzero(neg)[ratio == alpha]]] = 0.0     # the blocking rates leave exactly: rounding cannot leave
                for p in np.flatnonzero(x[ia] <= 0)[::-1]:   # from the end, so the positions of the others stay valid
                    P[idx[p]] = False
                    delete(int(p))
                x[~P] = 0.0
            nz = np.flatnonzero(x)
            w = gradient(d - G[:, nz] @ x[nz])
    return x, it


# --------------------------------------------------------------------------- near-duplicate columns
def near_duplicates(G, cn, thresholds=(0.99, 0.999, 0.9999), chunk=4096, low=None, keep_low=None):
    """Pairs of columns with cosine similarity above min(thresholds), and the groups they tie together at each threshold.
    Exact, without comparing every pair: two unit columns with cosine above t differ by less than delta = sqrt(2 (1 - t))
    in every entry, so every column that pairs with a column holding an entry of at least delta (a heavy entry) is
    nonzero in that entry's row. Each column with a heavy entry is filed under its heavy row with the fewest columns and
    compared with that row's columns only, over the rows its chunk of columns touches (the only rows its cosines need);
    flat columns (no heavy entry) are compared with one another. Never forms a dense copy of G.
    low, keep_low (--dup-cross-cos): pairs with cosine above low but not above min(thresholds) are kept only where
    keep_low(i, j) is True (the search's bound then uses low); the groups at each threshold are as without them."""
    N, n = G.shape
    Gn = sp.csc_matrix(sp.csc_matrix(G) @ sp.diags(1.0 / np.where(cn > 0, cn, 1.0)))
    Gn.sort_indices()
    Gr = sp.csr_matrix(Gn)                           # each row's columns
    tmain = min(thresholds)
    tmin = tmain if low is None else min(low, tmain)
    delta = np.sqrt(2.0 * (1.0 - tmin))
    lens = np.diff(Gn.indptr)
    seg = np.repeat(np.arange(n), lens)              # each entry's column
    rc = np.diff(Gr.indptr)                          # each row's number of columns
    hv = np.flatnonzero(Gn.data >= delta)            # heavy entries
    hv = hv[np.lexsort((Gn.indices[hv], rc[Gn.indices[hv]], seg[hv]))]   # by column, then fewest columns, then row
    first = hv[np.unique(seg[hv], return_index=True)[1]]
    frow = np.full(n, -1)
    frow[seg[first]] = Gn.indices[first]             # each column's filing row: its heavy row with the fewest columns
    flat = (frow < 0) & (lens > 0)
    pos = np.full(N, -1)                             # the rows in use, numbered
    I, J, C, work = [], [], [], [0]

    def dense(S, U):                                 # sparse columns S on the rows U, as a dense array
        k = pos[S.indices]
        ok = k >= 0
        D = np.zeros((len(U), S.shape[1]))
        D[k[ok], np.repeat(np.arange(S.shape[1]), np.diff(S.indptr))[ok]] = S.data[ok]
        return D

    def compare(A, B, keep):                         # cosines of columns A against columns B; keep(i, j) selects pairs
        for a0 in range(0, len(A), chunk):
            a = A[a0:a0 + chunk]
            Sa = Gn[:, a]
            U = np.unique(Sa.indices)                # the rows these columns touch
            pos[U] = np.arange(len(U))
            Da = dense(Sa, U)
            for b0 in range(0, len(B), 4 * chunk):
                b = B[b0:b0 + 4 * chunk]
                Cb = Da.T @ dense(Gn[:, b], U)
                work[0] += Cb.size
                ii, jj = np.nonzero(Cb > tmin)
                ok = keep(a[ii], b[jj])
                if keep_low is not None:             # below the main threshold: only the pairs keep_low selects
                    lo_ = Cb[ii, jj] <= tmain
                    ok &= ~lo_ | keep_low(a[ii], b[jj])
                I.append(a[ii[ok]]), J.append(b[jj[ok]]), C.append(Cb[ii[ok], jj[ok]])
            pos[U] = -1

    order = np.argsort(frow, kind='stable')          # columns with a heavy entry, grouped by filing row
    nf = order[frow[order] >= 0]
    for A in np.split(nf, np.flatnonzero(np.diff(frow[nf])) + 1):
        if A.size:
            r = frow[A[0]]
            compare(A, Gr.indices[Gr.indptr[r]:Gr.indptr[r + 1]], lambda i, j: (j > i) | flat[j])  # each pair once; a flat
    F = np.flatnonzero(flat)                                                                     # partner never finds it
    if F.size:
        compare(F, F, lambda i, j: j > i)
    I = np.concatenate(I) if I else np.zeros(0, int)
    J = np.concatenate(J) if J else np.zeros(0, int)
    C = np.concatenate(C) if C else np.zeros(0)
    I, J = np.minimum(I, J), np.maximum(I, J)
    s = np.lexsort((J, I))                           # by first column, then second, as a full search lists them
    I, J, C = I[s], J[s], C[s]
    out = {'pairs_i': I, 'pairs_j': J, 'pairs_cos': C, 'flat_columns': int(F.size),
           'computed': work[0] / max(n * (n - 1) / 2, 1)}   # cosines computed, as a share of a full search's
    for t in thresholds:
        sel = C > t
        _, roots = connected_components(sp.coo_matrix((np.ones(sel.sum()), (I[sel], J[sel])), shape=(n, n)), directed=False)
        sizes = np.bincount(roots)
        sizes = sizes[sizes > 1]
        out[f'cos>{t}'] = dict(pairs=int(sel.sum()), cols_in_groups=int(sizes.sum()), groups=int(len(sizes)),
                               largest=int(sizes.max()) if len(sizes) else 0)
    out['exact_proportional_pairs'] = int(np.sum(C > 1 - 1e-12))
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--A', default='cru_A.txt')
    ap.add_argument('--d', default='cru_D.txt')
    ap.add_argument('--from-rupture-set', default=None, metavar='RUPTURE_DIR',
                    help='build G and d from the OpenSHA rupture set instead of reading --A and --d (rupture_set_inputs.py: '
                         'the inputs\' slip-rate, minimum-magnitude, magnitude-bin and paleo rows; the notebook with MFD_GR)')
    ap.add_argument('--nzshm22-n5', type=float, default=None, metavar='N5',
                    help='a rupture set without an inversion: NZSHM22\'s run N5 for the bins NZSHM22 would build (the inputs\' '
                         'bins and the comparison with them; default mfd_gr.NZSHM22_RUN, 3.4; 3.92 for the 19k, 211k and first '
                         '630k inputs)')
    ap.add_argument('--no-nnls', action='store_true',
                    help='skip the best nonnegative least-squares fit (and its nnls/ outputs; the notebook since 2026-11-21)')
    ap.add_argument('--out', default='cru_clean.npz')
    ap.add_argument('--figure', action='store_true', help='also draw the diagnostics (prelim.png: per-rupture scales, the '
                    'spectrum, the resolution diagonal, the best fit\'s residuals)')
    ap.add_argument('--bins-block', default='MFD', help='name of the magnitude-bin rows (detected automatically if --blocks does not name them)')
    ap.add_argument('--diag-floor', type=float, default=-10.0, help='log10 of the diagnostic and reporting cutoff (the notebook\'s '
                    'FLOOR, -10 by default), compared with the collective negligibility scale')
    ap.add_argument('--slip-block', default='S', help='name of the slip-rate rows, checked for plausibility if named in --blocks')
    ap.add_argument('--slip-sections', default='auto',
                    help="how the slip-rate rows count as measurements: 'auto' (default): each run of subsections holding copies "
                    "of one slip rate (identical targets, identical coefficients for the ruptures they share) is one "
                    "section's measurement, so its k rows are divided by sqrt(k); rows unlike their neighbours are "
                    "unchanged; 'none': every row its own measurement (the inputs as given; a sensitivity test); or a file "
                    "of 'original_row section' lines giving every slip-rate row's section")
    ap.add_argument('--mfd-gr', default=None, metavar='B10,B,B90,N10,N,N90,S_LO,S_HI[,M1,M2,M3]',
                    help='the magnitude bins\' targets replaced by PDFs: the on-fault supra-seismogenic MFD that NZSHM22\'s '
                    'OpenSHA code derives from a regional rate of M>=5 earthquakes N and a b-value, propagated from b (its 10th '
                    'percentile, mean and 90th percentile, a split normal), the mean N conditioned on each of those (N and b '
                    'correlated), the N scaling (its 2-sigma values about 1, a factor on the whole MFD) and optionally a further factor on N for the '
                    'catalogue\'s magnitude uncertainties (three values of equal weight; RECONSIDER_MAGUNCERT) (mfd_gr.py; MFD_GR in '
                    'the notebook), with the rupture set\'s sections from an inversion solution (--rupture-set, or the one beside '
                    '--A); each bin\'s row its target at b\'s mean, s = 1 and m\'s middle value over its propagated sd, its curve saved for gibbs.py '
                    '--mfd-misfit pdf and its 84.135%% point for the prior\'s soft top; the inputs\' bins otherwise')
    ap.add_argument('--mfd-uncertainty', default='as-given',
                    help="the magnitude bins' uncertainty level, their bin-to-bin shape kept as the inputs give it: "
                    "'as-given' (default): the inputs' uncertainties, each bin its own measurement; 'two-measurements': "
                    "the bins are a projection of two measurements (the rate of M>=5 and the b-value), so every bin's "
                    "uncertainty is multiplied by sqrt(bins / 2) and together they count as two measurements; or a number: "
                    "the relative uncertainty (one sd) of the M7.0-7.1 bin (0.1 reproduces the NZSHM22 inputs)")
    ap.add_argument('--lowest-bin', type=float, default=6.8, help='lower magnitude edge of the lowest bin row left after '
                    'cleaning (default 6.8), for finding the M7.0-7.1 bin, as in plot_rate_magnitude.py')
    ap.add_argument('--min-mag', type=float, default=None, metavar='MMIN',
                    help='with --from-rupture-set: the smallest magnitude kept (MMIN, the notebook\'s; default 6.8, '
                    'NZSHM22\'s): each section\'s minimum magnitude is at least this, and every rupture binned below its '
                    'sections\' minimum is left out, as NZSHM22\'s rule (rupture_set_inputs.build_inputs)')
    ap.add_argument('--bin-width', type=float, default=0.1, help='magnitude width of every bin (default 0.1)')
    ap.add_argument('--dup-cos', type=float, default=0.99, metavar='C',
                    help='keep near-duplicate pairs with cosine above C (default 0.99), within a '
                         'magnitude bin and across, for gibbs.py --swap-cos and --swap-cos-cross; a lower C finds more pairs, '
                         'with more memory and time')
    ap.add_argument('--dup-cross-cos', type=float, default=None, metavar='C',
                    help='also keep near-duplicate pairs with cosine above C (below 0.99) whose ruptures are in different '
                         'magnitude bins, for gibbs.py --swap-cos-cross (the notebook: 0.95); same-bin pairs stay at 0.99')
    ap.add_argument('--no-duplicates', action='store_true', help='skip the near-duplicate search (about 13 s at 2e5 '
                    'ruptures); gibbs.py --swap-cos then finds no pairs')
    ap.add_argument('--cfm-sliprates', default=None, metavar='CSV',
                    help='rebuild the slip-rate rows from the NZ Community Fault Model (NZ_CFM_v1_0.csv: SR_pref, SR_min, '
                         'SR_max per parent fault), each a split normal in mm/yr with its mode at the inputs\' factor (0.8) '
                         'x SR_pref (cfm_sliprates.py); needs --rupture-set')
    ap.add_argument('--rupture-set', default=None, help='the OpenSHA rupture set (for --cfm-sliprates)')
    ap.add_argument('--moment-constant', type=float, default=None, metavar='C',
                    help='the constant c in M0 = 10^(1.5 Mw + c) N m for the ruptures\' average slips, D = M0 / (mu A) from each '
                         'rupture\'s magnitude and area (MOMENT_CONSTANT, 2026-11-25; default: the rupture set\'s '
                         'average_slips.csv, made with NZSHM22\'s 9.05; 9.1 raises every slip by 12.2%%); needs --from-rupture-set')
    ap.add_argument('--slip-along', default='uniform', choices=['uniform', 'tapered'],
                    help='each rupture\'s slip along its subsections in the slip-rate rows: uniform (default; NZSHM22\'s Dsr '
                         'Uniform, as the inputs have it), or tapered (UCERF3\'s sqrt-sine taper by area along the rupture, '
                         'its average slip unchanged; plate_rate.slip_taper); needs --rupture-set')
    ap.add_argument('--cfm-timeframe', default=None, metavar='CSV',
                    help='--cfm-sliprates: each fault\'s slip rate corrected for its timeframe (Coffey et al.; the table '
                         'timeframe_sliprates.py writes, data/cfm_timeframe_sliprates.csv): its mode, 2.5%% and 97.5%% points '
                         'in place of SR_pref, SR_min and SR_max, with no --cfm-rounding and the mode as the mode')
    ap.add_argument('--cfm-template-rho', type=float, default=None, metavar='RHO',
                    help='--cfm-sliprates: faults of QualCode 2-5 sharing an identical SR_pref / SR_min / SR_max treated as '
                         'correlated (rho): each one\'s rows weighted 1 / sqrt(1 + (n - 1) rho) for a group of n; 1: a group '
                         'counts as one measurement (default: off)')
    ap.add_argument('--cfm-rate-sources', default=None, metavar='CSV',
                    help='--cfm-template-rho: the faults whose identical triple is a coincidence, their rate their own or '
                         'borrowed from a named fault (a CSV: Name, kind, source, evidence; e.g. data/cfm_rate_sources.csv), '
                         'left out of the templates; with --cfm-rate-links a borrowed one is linked to its source')
    ap.add_argument('--cfm-rate-links', action='store_true',
                    help='--cfm-template-rho: also the faults whose rate the CFM borrowed from another\'s, of any QualCode '
                         '(named in its comment as the source, or an identical triple on an adjacent trace or a fault of the '
                         'same name: cfm_sliprates.rate_links), each fault weighted 1 / sqrt(1 + m rho) for the m faults it '
                         'shares a template or a cluster of links with; the links listed in cfm_rate_links.csv')
    ap.add_argument('--slip-rate-factor', type=float, default=None,
                    help='the assumed fraction of each fault\'s slip rate the ruptures take up, scaling each slip-rate '
                         'distribution as a whole, target and sd alike (default: the inputs\' own, 0.8 in NZSHM22; the '
                         'inputs put it on their targets only); with --cfm-sliprates only')
    ap.add_argument('--csep-region', action='store_true',
                    help='leave out the subsections and ruptures entirely outside the CSEP region (CSEP_REGION, '
                    'csep_region.py): the outside subsections\' slip-rate rows and the ruptures with no subsection inside; '
                    'a rupture partly outside stays, its magnitude and bin from its whole area; needs --from-rupture-set')
    ap.add_argument('--trace-jump-max', type=float, default=None, metavar='KM',
                    help='leave out every rupture with a jump between faults over KM km trace to trace (TRACE_JUMP_MAX, '
                    'rupture_jumps.py; NZSHM22 limits jumps to 15 km in 3D, so faults dipping toward each other link with '
                    'traces further apart); written as 0; needs --from-rupture-set')
    ap.add_argument('--turn-max', type=float, default=None, metavar='DEG',
                    help='leave out every rupture that turns more than DEG degrees from one subsection\'s orientation to the '
                    'next\'s, along the rupture (TURN_MAX, rupture_turns.py; 150: halfway between conjugate faults\' 120 and '
                    'doubling back); written as 0; needs --from-rupture-set')
    ap.add_argument('--keep-empty-rows', action='store_true',
                    help='keep all-zero rows (same posterior; N and a constant chi^2 change)')
    args = ap.parse_args()
    # fixed since 2026-11-23 (their options removed, the user's request): the problem's scale and box, the penalty rows'
    # threshold, the row groups detected (no --blocks), the soft zero-forcing rows forced to 0, and the CFM's reading: SR_min
    # and SR_max at 2 sd, SR_pref the mode, no rounding, the timeframe-corrected split normals fitted to 16/50/84%
    args.huge, args.sigma, args.lo, args.hi, args.blocks, args.keep_soft_penalties = 1e10, 1.0, 0.0, 1.0, None, False
    args.cfm_sigmas, args.cfm_pref, args.cfm_rounding, args.cfm_timeframe_shape = 2.0, 'mode', False, 'fit'
    t0 = time.time()
    sig, u = args.sigma, args.hi - args.lo
    stem = os.path.splitext(args.out)[0]                 # side outputs are named after --out
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    pre = '' if os.path.basename(stem) == 'cru_clean' else stem + '_'
    f_res, f_sum, f_png, old_vec, old_csv = (os.path.join(os.path.dirname(stem), pre + f) if not pre else pre + f
                                             for f in ('prelim_results.npz', 'prelim_summary.txt', 'prelim.png',
                                                       'nnls_vectors.npz', 'nnls_vectors.csv'))
    d_nnls = os.path.join(os.path.dirname(stem), 'nnls')   # the best fit's outputs, in a folder of their own
    f_vec, f_csv = (os.path.join(d_nnls, os.path.basename(p)) for p in (old_vec, old_csv))

    if args.nzshm22_n5 is not None:                    # NZSHM22's run, for a rupture set without an inversion
        import mfd_gr
        if not args.nzshm22_n5 > 0:
            raise SystemExit('--nzshm22-n5 must be positive')
        mfd_gr.NZSHM22_RUN['n5'] = float(args.nzshm22_n5)
    if args.moment_constant is not None and not args.from_rupture_set:
        raise SystemExit('--moment-constant needs --from-rupture-set (the average slips are rebuilt from the rupture set)')
    if args.moment_constant is not None:
        from cru_common import MOMENT_C_NZSHM22
        say(f'== average slips: M0 = 10^(1.5 Mw + {args.moment_constant:g}) N m (--moment-constant; the rupture set\'s '
            f'average_slips.csv has {MOMENT_C_NZSHM22:g}), so every slip x {10 ** (args.moment_constant - MOMENT_C_NZSHM22):.4f}')
    if args.from_rupture_set:                          # G and d from the rupture set, as the inputs give them
        from rupture_set_inputs import build_inputs
        t_rs = time.time()
        if args.min_mag is not None and args.min_mag < args.lowest_bin - 1e-9:
            raise SystemExit(f'--min-mag {args.min_mag:g} is below the lowest bin ({args.lowest_bin:g}): the ruptures below it '
                             'would have no bin row')
        A, d_raw, rsi = build_inputs(args.from_rupture_set, args.lowest_bin, args.bin_width, moment_c=args.moment_constant,
                                     **({} if args.min_mag is None else {'min_mag': args.min_mag}))
        args.rupture_set = args.rupture_set or args.from_rupture_set
        say(f'== inputs from the rupture set {args.from_rupture_set} (rupture_set_inputs.py; cru_A and cru_D not read; '
            f'{time.time() - t_rs:.0f}s): {rsi["slip_rows"][1]} slip-rate rows (average slips over the SD; rates from '
            f'{rsi["slip_source"]}), 1 penalty row ({rsi["n_penalised"]:,} ruptures below their sections\' minimum magnitude), '
            f'{rsi["bin_rows"][1] - rsi["bin_rows"][0]} magnitude bins ({rsi["mfd_source"]}) and '
            f'{rsi["paleo_rows"][1] - rsi["paleo_rows"][0]} paleo rows (the UCERF3 visibility over each site\'s sd; sites from '
            f'{rsi["paleo_source"]})')
    else:
        A = load_colt_sparse(args.A)
        d_raw = load_vector(args.d)
    say(f'== raw: G {A.shape[0]} x {A.shape[1]}, nnz {A.nnz}; d {d_raw.shape}; min entry {A.data.min():.4g}, max {A.data.max():.4g}')
    assert A.shape[0] == len(d_raw), 'rows of G must match length of d'
    L2_raw = H2_raw = None                               # --cfm-sliprates: the split misfit's weights, per raw row
    PDF = None                                           # --cfm-timeframe: each raw slip row's exact density (slip_pdf_*)
    T_raw = None                                         # --cfm-template-rho: each raw slip row's template weight
    corr_t = None                                        # ... each raw slip row's fault and each fault's correlated faults
    if not args.cfm_sliprates and args.slip_rate_factor is not None:
        raise SystemExit('--slip-rate-factor acts on the CFM\'s slip rates (--cfm-sliprates); the inputs\' own slip-rate '
                         'Gaussians are no longer rescaled (2026-11-23: the workflow always takes the CFM\'s)')
    if args.cfm_sliprates:
        from cfm_sliprates import rebuild
        from cru_common import find_rupture_set
        what = '--cfm-sliprates'
        rd_c = find_rupture_set(args.rupture_set) if args.rupture_set else None
        if rd_c is None:
            raise SystemExit(f'{what} needs --rupture-set (the OpenSHA rupture set: its fault_sections.geojson, '
                             'indices.csv and average_slips.csv)')
        if args.slip_rate_factor is not None and not args.slip_rate_factor > 0:
            raise SystemExit('--slip-rate-factor must be positive')
        if args.cfm_timeframe:
            if not args.cfm_sliprates:
                raise SystemExit('--cfm-timeframe needs --cfm-sliprates (the CFM\'s faults, quality codes and templates)')
            if args.cfm_rounding or args.cfm_pref != 'mode':
                raise SystemExit('--cfm-timeframe carries its own widths and centres: give it without --cfm-rounding and '
                                 'with --cfm-pref mode')
        try:
            if args.cfm_sliprates:
                A, d_raw, L2_raw, H2_raw, tab_c, lines_c = rebuild(A, d_raw, rd_c, args.cfm_sliprates, args.cfm_sigmas,
                                                                   args.slip_rate_factor, args.cfm_pref, args.cfm_rounding,
                                                                   timeframe=args.cfm_timeframe,
                                                                   timeframe_shape=args.cfm_timeframe_shape,
                                                                   moment_c=args.moment_constant)
                if args.cfm_timeframe:                   # each slip row's exact corrected density (gibbs --slip-misfit exact)
                    from cfm_sliprates import slip_pdfs
                    PDF, line_p = slip_pdfs(tab_c, args.cfm_timeframe, args.cfm_sliprates, A.shape[0])
                    lines_c = lines_c + [line_p]
                if args.cfm_template_rho is not None:
                    from cfm_sliprates import template_factors
                    from cfm_sliprates import load_rate_sources
                    t_sub, lines_t, links_t, corr_t = template_factors(args.cfm_sliprates, rd_c, args.cfm_template_rho,
                                                               links=args.cfm_rate_links,
                                                               sources=load_rate_sources(args.cfm_rate_sources)
                                                               if args.cfm_rate_sources else None)
                    if args.cfm_rate_links:
                        f_links = os.path.join(os.path.dirname(stem), 'cfm_rate_links.csv') if not pre else pre + 'cfm_rate_links.csv'
                        with open(f_links, 'w', newline='') as fh:
                            w_ = csv.writer(fh)
                            w_.writerow(['rule', 'fault', 'source', 'evidence'])
                            w_.writerows(links_t)
                        lines_t = lines_t + [f'   the links: {f_links}']
                    T_raw = np.ones(A.shape[0])
                    T_raw[:len(t_sub)] = t_sub
                    lines_c = lines_c + lines_t
        except ValueError as e:
            raise SystemExit(f'{what}: {e}')
        for ln in lines_c:
            say(ln)
    if args.cfm_template_rho is not None and not args.cfm_sliprates:
        raise SystemExit('--cfm-template-rho needs --cfm-sliprates (the CFM\'s quality codes and slip-rate triples)')
    W_taper = None                                       # --slip-along tapered: each slip row's taper on each rupture
    if args.slip_along == 'tapered':
        from cru_common import find_rupture_set
        from plate_rate import _sections, slip_taper
        from make_solution import read_rupture_set
        rd_t = find_rupture_set(args.rupture_set) if args.rupture_set else None
        if rd_t is None:
            raise SystemExit('--slip-along tapered needs --rupture-set (its indices.csv and fault_sections.geojson)')
        ns_t = len(_sections(rd_t))
        _, ptr_t, idx_t = read_rupture_set(rd_t)
        if len(ptr_t) - 1 != A.shape[1]:
            raise SystemExit(f'--slip-along tapered: the inputs have {A.shape[1]} ruptures and the rupture set {len(ptr_t) - 1}')
        col_t = np.repeat(np.arange(len(ptr_t) - 1), np.diff(ptr_t))
        w_t = slip_taper(rd_t, ptr_t, idx_t)
        W_taper = sp.csr_matrix((w_t, (idx_t, col_t)), shape=(ns_t, A.shape[1]))
        A = sp.csr_matrix(A)
        top = A[:ns_t]
        pat = sp.csr_matrix((np.ones(len(w_t)), (idx_t, col_t)), shape=top.shape)
        if top.nnz != pat.nnz or abs(top).multiply(pat).nnz != top.nnz:
            raise SystemExit('--slip-along tapered: the first rows of --A are not the rupture set\'s subsections\' slip-rate '
                             'rows (their ruptures differ from indices.csv\'s)')
        A = sp.vstack([top.multiply(W_taper).tocsr(), A[ns_t:]]).tocsr()
        say(f'== slip along the ruptures: tapered (UCERF3\'s sqrt-sine by area, each rupture\'s average slip unchanged): '
            f'the {ns_t} subsections\' rows reweighted, factors {w_t.min():.3f}-{w_t.max():.3f} (ruptures of one '
            f'subsection: 1); {int((np.diff(ptr_t) > 1).sum()):,} ruptures tapered')
    if args.cfm_rate_links and args.cfm_template_rho is None:
        raise SystemExit('--cfm-rate-links needs --cfm-template-rho (the correlation)')

    from junction_cuts import marker as jc_marker      # JUNCTION_CUTS (2026-11-26): a rupture set with cut ruptures added
    jc_rec = jc_marker(args.from_rupture_set) if args.from_rupture_set else None
    if jc_rec and jc_rec.get('kind') == 'turn_pieces':   # turn_pieces.py (2026-12-01): the flagged ruptures' pieces added
        say(f'== turn pieces (turn_pieces.py): {jc_rec["added"]:,} ruptures added after the original {jc_rec["base_ruptures"]:,}, '
            f'the parts of the {jc_rec["flagged"]:,} ruptures turning over {jc_rec["limit"]:g} degrees cut at their chokepoints '
            f'(turns over {jc_rec["limit"]:g}, jumps over {jc_rec["jmax"]:g} km' + ('' if jc_rec.get('mmin') is None else f'; M >= {jc_rec["mmin"]:g}') + ', each through the turn '
            'filter itself); the sections\' minimum magnitudes from the original ruptures'
            + ('' if args.turn_max == jc_rec['limit'] else f'; WARNING: TURN_MAX is {args.turn_max}, not the set\'s '
               f'{jc_rec["limit"]:g}, so the flagged originals are not all removed'))
    elif jc_rec:
        say(f'== junction cuts (junction_cuts.py): {jc_rec["added"]:,} ruptures added after the original '
            f'{jc_rec["base_ruptures"]:,} (alpha {jc_rec["alpha"]:g}, M >= {jc_rec["mmin"]:g}; {len(jc_rec["flagged"])} of '
            f'{jc_rec["junctions"]} junctions flagged); the sections\' minimum magnitudes from the original ruptures')
    drop_r = drop_c = ()
    if args.csep_region:                                # CSEP_REGION (2026-11-26): what lies entirely outside the region
        if not args.from_rupture_set:
            raise SystemExit('--csep-region needs --from-rupture-set (the subsections\' geometry and the slip-rate rows\' order)')
        from csep_region import outside, KEEP
        t_e = time.time()
        o_e = outside(args.from_rupture_set)
        if len(o_e['rup']) != A.shape[1]:
            raise SystemExit(f'--csep-region: the inputs have {A.shape[1]} ruptures and the rupture set {len(o_e["rup"])}')
        drop_r, drop_c = np.flatnonzero(o_e['sec']), np.flatnonzero(o_e['rup'])   # row i is subsection i's slip rate
        say(f'== the CSEP region (--csep-region, csep_region.py; {time.time() - t_e:.0f}s): {len(o_e["parents"])} faults '
            f'left out, {len(drop_r)} of {len(o_e["sec"])} subsections and {len(drop_c):,} of {A.shape[1]:,} ruptures (written '
            f'as 0): faults entirely outside it (every subsection\'s trace touching no cell of the grid) whose ruptures '
            f'reach no fault inside it; faults partly outside, or linked to the region by a rupture, kept whole, and the '
            f'whole of {", ".join(KEEP)} ({o_e["kept_whole"]} subsections)')
        say('   left out: ' + (', '.join(f'{a_} {b_}' for a_, b_ in o_e['parents']) or 'none'))
        say(f'   kept though entirely outside, for their ruptures into the region: {len(o_e["linked"])} faults; partly '
            f'outside: {len(o_e["partly"])}')
    drop_c_pre = np.asarray(drop_c, int)                 # the columns left out before the rupture filters (CSEP_REGION)
    new_f = np.zeros(0, int)                             # the columns the rupture filters (jumps, turns) leave out besides
    if args.trace_jump_max is not None:                 # TRACE_JUMP_MAX (2026-11-26): jumps over it, trace to trace
        if not args.from_rupture_set:
            raise SystemExit('--trace-jump-max needs --from-rupture-set (the subsections\' traces and the ruptures\' sections)')
        from rupture_jumps import max_jumps, report as jump_report
        t_j = time.time()
        mj_j = max_jumps(args.from_rupture_set)
        if len(mj_j[0]) != A.shape[1]:
            raise SystemExit(f'--trace-jump-max: the inputs have {A.shape[1]} ruptures and the rupture set {len(mj_j[0])}')
        pm_j = os.path.join(args.from_rupture_set, 'properties.csv')
        say(f'== jumps between faults, trace to trace (--trace-jump-max {args.trace_jump_max:g}, rupture_jumps.py; '
            f'{time.time() - t_j:.0f}s): every rupture with a jump over {args.trace_jump_max:g} km left out (written as 0)')
        bad_j = jump_report(args.from_rupture_set, args.trace_jump_max, say=say, jumps=mj_j,
                            mags=np.loadtxt(pm_j, delimiter=',', skiprows=1)[:, 1] if os.path.exists(pm_j) else None)
        new_j = np.setdiff1d(np.flatnonzero(bad_j), np.asarray(drop_c, int))
        if len(drop_c):
            say(f'   {int(bad_j.sum()) - len(new_j):,} of them already left out with the CSEP region')
        new_f = np.union1d(new_f, new_j)
        drop_c = np.union1d(np.asarray(drop_c, int), np.flatnonzero(bad_j))
    if args.turn_max is not None:                       # TURN_MAX (2026-11-30): turns over it, fault orientation to orientation
        if not args.from_rupture_set:
            raise SystemExit('--turn-max needs --from-rupture-set (the subsections\' traces and the ruptures\' sections)')
        from rupture_turns import max_turns, report as turn_report
        t_t = time.time()
        mt_t = max_turns(args.from_rupture_set)
        if len(mt_t[0]) != A.shape[1]:
            raise SystemExit(f'--turn-max: the inputs have {A.shape[1]} ruptures and the rupture set {len(mt_t[0])}')
        pm_t = os.path.join(args.from_rupture_set, 'properties.csv')
        say(f'== turns along the ruptures (--turn-max {args.turn_max:g}, rupture_turns.py; {time.time() - t_t:.0f}s): every rupture '
            f'turning more than {args.turn_max:g} degrees from one subsection\'s orientation to the next\'s left out (written as 0)')
        bad_t = turn_report(args.from_rupture_set, args.turn_max, say=say, turns=mt_t,
                            mags=np.loadtxt(pm_t, delimiter=',', skiprows=1)[:, 1] if os.path.exists(pm_t) else None)
        new_t = np.setdiff1d(np.flatnonzero(bad_t), np.asarray(drop_c, int))
        if len(drop_c):
            say(f'   {int(bad_t.sum()) - len(new_t):,} of them already left out (the CSEP region, or a jump over the limit)')
        new_f = np.union1d(new_f, new_t)
        drop_c = np.union1d(np.asarray(drop_c, int), np.flatnonzero(bad_t))
    G, d, keep_r, keep_c, info = clean(A, d_raw, args.huge, not args.keep_empty_rows, not args.keep_soft_penalties,
                                       drop_r, drop_c)
    if len(new_f) and len(info['emptied']):              # TRACE_JUMP_MAX, TURN_MAX: rows whose every rupture is gone
        lost_j = info['emptied'][d_raw[info['emptied']] != 0]
        # only the rows the filters empty: ruptures that would otherwise survive cleaning (not penalised, not forced to
        # zero, not outside the CSEP region), every one of them left out by a filter (2026-11-30: rows whose ruptures were
        # all below the smallest magnitude anyway were counted too, 27 rows on 12 faults at 630k against the filter's 14 on 6)
        A_j = sp.csr_matrix(A)
        gone_ = np.union1d(np.union1d(info['pen_c'], info.get('soft_c', np.zeros(0, int))), drop_c_pre)
        new_set = set(new_f.tolist())
        def _lost_by_filter(r_):
            surv = np.setdiff1d(A_j.indices[A_j.indptr[r_]:A_j.indptr[r_ + 1]], gone_)
            return len(surv) > 0 and all(c_ in new_set for c_ in surv.tolist())
        lost_j = np.array([r_ for r_ in lost_j if _lost_by_filter(r_)], int)
        if len(lost_j):
            import json as _json
            _pn = [f_['properties']['ParentName'] for f_ in _json.load(open(os.path.join(args.from_rupture_set, 'fault_sections.geojson')))['features']]
            say(f'   {len(lost_j)} data rows lost every rupture they had (the rest penalised, below the smallest magnitude): '
                f'original rows {lost_j.tolist()[:20]}' + (' (subsections of ' + ', '.join(sorted({_pn[r_] for r_ in lost_j if r_ < len(_pn)})) + ')'
                                                          if lost_j.max() < len(_pn) else '') + '; left out with their targets')
    if len(info['drop_emptied']):
        say(f'   {len(info["drop_emptied"])} rows had every entry on those ruptures (original rows '
            f'{info["drop_emptied"].tolist()[:20]}), so they go too')
    N, n = G.shape
    pr = info['pen_r']
    say(f'== cleaning step 1: {len(pr)} penalty rows contain entries > {args.huge:g} (values {info["pen_values"]}; original rows '
        f'{pr.tolist() if len(pr) <= 20 else f"{pr.min()}-{pr.max()}"}); they apply to {len(info["pen_c"])} parameters.')
    say(f'   removing those rows from G and d and those parameters from G: {info["step1"][0]} x {info["step1"][1]}')
    if len(info['soft_r']):
        sr = info['soft_r']
        say(f'== cleaning step 1b: {len(sr)} rows after the slip-rate rows have a target of 0 and a single entry left (values '
            f'{info["soft_values"]}; original rows {sr.min()}-{sr.max()}): soft zero-forcing penalties on {len(info["soft_c"])} '
            'parameters that no penalty row covers')
        say(f'   forcing those parameters to zero, as the penalty rows do, and removing them and the rows: {info["step1b"][0]} x '
            f'{info["step1b"][1]}' if info['soft_forced'] else '   kept as the inputs give them (--keep-soft-penalties): each caps '
            'its parameter softly, and the fit check leaves them out, since they hold no data')
    say(f'== cleaning step 2: {len(info["zero_rows"])} all-zero rows and {len(info["zero_cols"])} all-zero columns remain')
    if len(info['raw_empty']):
        say(f'   {len(info["raw_empty"])} rows were empty in the raw matrix (original rows {info["raw_empty"].tolist()}, d = {d_raw[info["raw_empty"]].tolist()})')
    if len(info['emptied']):
        say(f'   {len(info["emptied"])} rows (original {info["emptied"].min()}-{info["emptied"].max()}) held only entries {info["emptied_entries"]} '
            f'on removed parameters{"" if info["emptied_on_removed"] else " (and others!)"}, d = {np.unique(d_raw[info["emptied"]])}: a second zero-forcing penalty')
    say(f'   all-zero rows add a constant chi^2 = {info["chi2_const"]:.1f} that no model can change; '
        + ('they are kept (--keep-empty-rows), so N counts them' if args.keep_empty_rows else 'they are removed (default)'))
    say(f'   cleaned G: {N} x {n}, nnz {G.nnz} (density {G.nnz / N / n:.3f}); negative entries {info["negatives"]}')
    block, bnames, branges = row_blocks(G, keep_r, args.blocks)
    det = detect_bin_rows(G, d)                          # magnitude-bin rows: constant coefficients partitioning the ruptures
    if args.bins_block in bnames:
        named = np.flatnonzero(block == bnames.index(args.bins_block))
        if det is not None and not np.array_equal(np.sort(named), np.sort(det)):
            raise SystemExit(f'row block {args.bins_block!r} as named in --blocks (original rows {keep_r[named].min()}-{keep_r[named].max()}, '
                             f'{len(named)} rows) differs from the rows detected as magnitude bins (original rows '
                             f'{keep_r[det].min()}-{keep_r[det].max()}, {len(det)} rows); fix --blocks, or leave the bins out of it')
        say(f'   magnitude-bin rows: block {args.bins_block!r} as named'
            + (', confirmed by automatic detection' if det is not None else ' (automatic detection found no unique set to compare)'))
    elif det is not None:
        block, bnames, branges = relabel_rows(block, bnames, branges, det, args.bins_block, keep_r)
        say(f'   magnitude-bin rows detected automatically: original rows {keep_r[det].min()}-{keep_r[det].max()} '
            f'({len(det)} rows), labelled {args.bins_block!r}')
    else:
        say('   no magnitude-bin rows detected; the per-bin and hierarchical priors need them named in --blocks')
    mfd_gr_info = None
    if args.mfd_gr:                                      # MFD_GR: each bin's target PDF from correlated (b, N) and the N scaling
        if args.bins_block not in bnames:
            raise SystemExit('--mfd-gr: there are no magnitude-bin rows to set')
        from cru_common import find_rupture_set
        import mfd_gr
        try:
            rd_g = find_rupture_set(args.rupture_set) if args.rupture_set else find_rupture_set(os.path.dirname(os.path.abspath(args.A)))
        except ValueError as e:
            raise SystemExit(f'--mfd-gr: {e}')
        if rd_g is None:
            raise SystemExit('--mfd-gr: no rupture set (--rupture-set, or one beside --A)')
        try:
            parts = mfd_gr.load_parts(rd_g)
            GB = mfd_gr.gr_bins(parts, args.mfd_gr)
        except (OSError, ValueError) as e:
            raise SystemExit(f'--mfd-gr: {e}')
        Pg = dict(G=G, d=d, block=block, block_names=bnames, keep_rows=keep_r)
        brows, R_in, orig_b, lo_b = magnitude_bins(Pg, args.bins_block, args.lowest_bin, args.bin_width)
        ib = [mfd_gr.ci(l_ + args.bin_width / 2) for l_ in lo_b]
        if args.bin_width != mfd_gr.DELTA or any(abs(mfd_gr.X[i] - (l_ + args.bin_width / 2)) > 1e-6 for i, l_ in zip(ib, lo_b)):
            raise SystemExit(f'--mfd-gr: the bins ({lo_b[0]:.2f}-{lo_b[-1] + args.bin_width:.2f} in steps of {args.bin_width:g}) '
                             'are not the OpenSHA MFD\'s 0.1 bins')
        R_new, s_new = GB['R'][ib], GB['sd'][ib]
        if not (np.all(R_new > 1e-19) and np.all(s_new > 0) and np.all(np.isfinite(GB['th'][ib]))):
            raise SystemExit('--mfd-gr: some bin gets no target, sd or curve (' + ', '.join(f'{lo_b[k]:.2f}' for k in
                             np.flatnonzero(~((R_new > 1e-19) & (s_new > 0)))) + ')')
        st_b = parts['stored']['supra'][ib]
        rel_in = 1.0 / np.asarray(d, float)[brows]       # the inputs' sigma / target per bin, before the rows are replaced
        G = sp.csr_matrix(G)
        for k, r_ in enumerate(brows):                   # each bin row: coefficient 1/sigma_j, target R_j/sigma_j (sigma_j the
            G.data[G.indptr[r_]:G.indptr[r_ + 1]] = 1.0 / s_new[k]     # propagated sd: the row's units and the prior's soft
            d[r_] = R_new[k] / s_new[k]                                 # top; the likelihood scores the bin by its PDF)
        G = sp.csc_matrix(G)
        for line in mfd_gr.report_lines(parts, GB, lo_b[0]):
            say(line)
        say('   the inputs\' bins against ' + ('the solution\'s stored target' if parts.get('source') == 'solution' else
            f'NZSHM22\'s bins at N5 {parts["n5_run"]:g}, b {parts["b_run"]:g}, built here') + f': ratio {np.min(R_in / st_b):.6f}-{np.max(R_in / st_b):.6f}'
            + ('' if np.allclose(R_in, st_b, rtol=1e-9) else ' (not the same: cru_D was not built with these MFDs)'))
        say(f'   the {len(brows)} bin rows (original rows {orig_b[0]}-{orig_b[-1]}) replaced: targets (at b\'s mean, N(b), s = 1 and m\'s middle value) '
            f'{R_new.sum():.5g} per year in all (the inputs\' {R_in.sum():.5g}), sd / target {np.min(s_new / R_new):.3f}-'
            f'{np.max(s_new / R_new):.3f} (the inputs\' {rel_in.min():.3f}-{rel_in.max():.3f}); the sampler scores each bin by its '
            'PDF (gibbs.py --mfd-misfit pdf; the curves saved with the problem as mfd_pdf_th and mfd_pdf_best), and the '
            'prior\'s soft top has each bin\'s upper spread, its 84.135% point over its target '
            f'({np.min(GB["q84"][ib] / R_new):.3f}-{np.max(GB["q84"][ib] / R_new):.3f}; mfd_pdf_q84)')
        pdf_th, pdf_best, pdf_q84 = np.full((len(d), 4), np.nan), np.full(len(d), np.nan), np.full(len(d), np.nan)
        pdf_th[brows], pdf_best[brows], pdf_q84[brows] = GB['th'][ib], GB['best'][ib], GB['q84'][ib]
        bgrid, lnsh = mfd_gr.joint_grid(parts, GB['knobs'])   # each bin's G-R shape as b varies, for MFD_GR_TAU (gibbs.py
        if not np.all(np.isfinite(lnsh[ib])):                # --mfd-gr-tau: the bins scored jointly about each draw's curve)
            raise SystemExit('--mfd-gr: some bin has no G-R shape over b\'s range (mfd_gr.joint_grid)')
        shape_rows = np.full((len(d), len(bgrid)), np.nan)
        shape_rows[brows] = lnsh[ib]
        in_rel = np.full(len(d), np.nan)                 # the inputs' (NZSHM22's) sigma / target per bin, for the figures'
        in_rel[brows] = rel_in                           # comparison with the NZSHM22 bins (plot_rate_magnitude.py), and
        in_R = np.full(len(d), np.nan)                   # their targets per year
        in_R[brows] = R_in
        mfd_gr_info = (args.mfd_gr, pdf_th, pdf_best, pdf_q84, bgrid, shape_rows, in_rel, in_R)
    mfd_fixed_info = None                                # MFD_MONOTONIC (since 2026-11-30, the user's): the MFD's fixed parts,
    if args.from_rupture_set and args.bins_block in bnames:   # off-fault and sub-seismogenic, so the sampler can keep the
        import mfd_gr as mg_f                              # whole MFD non-increasing (cru_common.mfd_monotonic)
        try:
            parts_f = parts if args.mfd_gr else mg_f.load_parts(args.from_rupture_set)
            if args.mfd_gr:                              # the central partition, as the bins' targets: b's mean, N(b) there,
                kn_f = GB['knobs']                       # s = 1, m's middle value
                b_f = float(kn_f['b'][1])
                n5_f = float(mg_f.n_of_b(kn_f, b_f)) * (float(kn_f['m'][1]) if kn_f.get('m') else 1.0)
            else:                                        # NZSHM22's run, as its bins' targets
                n5_f, b_f = float(parts_f['n5_run']), float(parts_f['b_run'])
            c_f = mg_f.components(parts_f, n5_f, b_f)
            fix_f = c_f['off'] + c_f['sub']
            Pf = dict(G=G, d=d, block=block, block_names=bnames, keep_rows=keep_r)
            rows_f, R_f, _, lo_f = magnitude_bins(Pf, args.bins_block, args.lowest_bin, args.bin_width)
            ib_f = [mg_f.ci(l_ + args.bin_width / 2) for l_ in lo_f]
            dev_f = float(np.max(np.abs(c_f['supra'][ib_f] / R_f - 1.0)))
            say(f'== the MFD\'s fixed parts (for MFD_MONOTONIC: the whole MFD, the model\'s bins plus these, kept non-increasing; '
                f'mfd_gr.py): off-fault and sub-seismogenic rates of the partition at N5 {n5_f:.4g}, b {b_f:.4g}; '
                f'{fix_f[ib_f[0] - 1]:.3e} per year at M{mg_f.X[ib_f[0] - 1]:.2f} below the lowest bin, {fix_f[ib_f[0]]:.3e} at '
                f'M{mg_f.X[ib_f[0]]:.2f}, 0 from M{mg_f.X[np.flatnonzero(fix_f > 0).max() + 1]:.2f}; its supra-seismogenic part '
                f'against the bins\' targets: largest relative difference {dev_f:.1e}')
            if dev_f > 1e-3:
                say('   WARNING: the bins\' targets are not this partition\'s supra-seismogenic MFD; MFD_MONOTONIC\'s whole MFD '
                    'would mix two partitions')
            mfd_fixed_info = (mg_f.X.copy(), fix_f, n5_f, b_f)
        except (OSError, ValueError) as e:
            say(f'   the MFD\'s fixed parts not found ({e}); MFD_MONOTONIC will need them')
    sd = detect_slip_rows(d_raw, info, keep_r)          # slip-rate rows: leading rows up to the first zero-forcing row
    if sd is not None and det is not None and np.intersect1d(sd[0], det).size:
        sd = None                                        # overlaps the bin rows: not a usable detection
    if args.slip_block in bnames:
        named = np.flatnonzero(block == bnames.index(args.slip_block))
        if sd is not None and not np.array_equal(np.sort(named), np.sort(sd[0])):
            raise SystemExit(f'row block {args.slip_block!r} as named in --blocks (original rows {keep_r[named].min()}-{keep_r[named].max()}, '
                             f'{len(named)} rows) differs from the rows detected as slip rates (original rows {keep_r[sd[0]].min()}-'
                             f'{keep_r[sd[0]].max()}, {len(sd[0])} rows, ending before the first zero-forcing penalty row, original '
                             f'{sd[1]}); fix --blocks, or leave the slip-rate rows out of it')
        say(f'   slip-rate rows: block {args.slip_block!r} as named'
            + (', confirmed by automatic detection' if sd is not None else ' (automatic detection found no boundary to compare)'))
    elif sd is not None:
        srows, send, fz = sd
        block, bnames, branges = relabel_rows(block, bnames, branges, srows, args.slip_block, keep_r)
        say(f'   slip-rate rows detected automatically: original rows {keep_r[srows].min()}-{keep_r[srows].max()} ({len(srows)} rows), '
            f'ending before the first zero-forcing penalty row (original {send}), labelled {args.slip_block!r}'
            + ('' if fz in (None, send) else f'; note: the first zero right-hand side, original row {fz}, is a slip-rate row with '
               'zero slip (it involves unpenalised ruptures), so it does not end the block'))
    if args.slip_block in bnames:
        try:
            say('   slip-rate rows: ' + check_slip_rows(dict(G=G, d=d, block=block, block_names=bnames, keep_rows=keep_r), args.slip_block))
        except ValueError as e:
            raise SystemExit(f'slip-rate rows: {e}; fix --blocks')
    else:
        say(f'   no slip-rate rows detected and none named {args.slip_block!r}: name them in --blocks for the subsection summaries and transfer moves')
    for b, (nm, rg) in enumerate(zip(bnames, branges)):
        k = block == b
        say(f'   row block {nm:9s} {"original rows " + rg if nm != "empty" else "all-zero rows":22s}: {k.sum():3d} rows, d in [{d[k].min():.3g}, {d[k].max():.3g}], ||d||^2 = {d[k] @ d[k]:.0f}')

    # ---- slip-rate sections: one measurement per section (copies of a section's slip rate divided by sqrt(k))
    row_scale, section = np.ones(N), np.full(N, -1, np.int64)
    nonempty = np.diff(sp.csr_matrix(G).indptr) > 0
    n_soft = 0 if info['soft_forced'] else int(np.isin(keep_r, info['soft_r']).sum())   # kept soft penalties: no data
    const = info['chi2_const'] if args.keep_empty_rows else 0.0
    spec = args.slip_sections
    t_keep = None if T_raw is None else T_raw[keep_r]
    par_s = None
    if args.slip_block in bnames:
        srows = np.flatnonzero(block == bnames.index(args.slip_block))
        par_note = None                                  # each slip row's parent fault (par_s): sections stop at faults' ends
        if spec in ('auto', 'none'):
            from cru_common import find_rupture_set
            try:
                rd_s = find_rupture_set(args.rupture_set) if args.rupture_set else find_rupture_set(os.path.dirname(os.path.abspath(args.A)))
            except ValueError as e:
                rd_s, par_note = None, str(e)
            if rd_s is not None:
                from cfm_sliprates import load_subsections
                sub_par = np.array(load_subsections(rd_s)['parent'], dtype=object)
                raw_s = np.asarray(keep_r)[srows]
                if raw_s.max() < len(sub_par) and len(srows) >= 0.9 * len(sub_par):
                    par_s = sub_par[raw_s]
                else:
                    par_note = (f'the slip-rate rows (original rows up to {raw_s.max()}) do not match the rupture set\'s '
                                f'{len(sub_par)} subsections in {rd_s}')
            elif par_note is None:
                par_note = 'no rupture set given or found beside --A'
        G_grp = G                                       # the grouping sees each copy's uniform coefficients
        if W_taper is not None:
            Wc = sp.csr_matrix(W_taper[np.asarray(keep_r)[srows]][:, keep_c])
            Wc.data = 1.0 / Wc.data
            Gr_ = sp.csr_matrix(G)
            sel = sp.csr_matrix((np.ones(len(srows)), (srows, np.arange(len(srows)))), shape=(Gr_.shape[0], len(srows)))
            mask = np.ones(Gr_.shape[0])
            mask[srows] = 0.0
            G_grp = (sp.diags(mask) @ Gr_ + sel @ Gr_[srows].multiply(Wc)).tocsr()
        try:
            sec, kr, notes = slip_sections(G_grp, d, srows, keep_r, spec, parents=par_s)
        except (OSError, ValueError) as e:
            raise SystemExit(f'--slip-sections: {e}')
        if par_s is not None:
            sec0 = slip_sections(G_grp, d, srows, keep_r, spec)[0]
            n_split = int(sum(1 for k_ in np.unique(sec0) if len(set(par_s[sec0 == k_])) > 1))
            notes = [f'sections stop at each parent fault\'s end (the rupture set\'s fault names): {n_split} runs of copies '
                     f'that spanned two or more faults are split, {int(sec.max()) - int(sec0.max())} sections more'] + notes
        elif par_note:
            notes = [f'sections may span parent faults ({par_note})'] + notes
        section[srows] = sec
        ks = np.bincount(sec)
        weigh = spec != 'none'
        tfac = np.ones(N) if T_raw is None else T_raw[keep_r]   # --cfm-template-rho: each row's template weight (1 if off)
        if T_raw is not None and weigh:                  # with sections, the correlation counted between sections
            from cfm_sliprates import section_factors
            par_raw, mates_t = corr_t
            raw_s = np.asarray(keep_r)[srows]
            tfac[srows], n_inside = section_factors(sec, [par_raw[r] if r < len(par_raw) else None for r in raw_s],
                                                    mates_t, args.cfm_template_rho)
            if n_inside:                                 # only where sections span faults (no rupture set, or a file)
                say(f'   correlation counted between slip-rate sections: {n_inside} sections hold two or more correlated faults, '
                    'whose copies their 1/sqrt(k) already counts once, so those faults are not counted as correlated again')
        t_sec = np.bincount(sec, weights=tfac[srows]) / np.maximum(ks, 1)   # each section's (its rows share one fault)
        if T_raw is not None:
            t_keep = tfac                                # the weights as applied, recorded with the problem
        if weigh or T_raw is not None:
            row_scale[srows] = (1.0 / np.sqrt(kr) if weigh else 1.0) * tfac[srows]
        first = np.r_[0, np.flatnonzero(np.diff(sec)) + 1] if spec in ('auto', 'none') else np.unique(sec, return_index=True)[1]
        _, inv, cnt = np.unique(np.round(d[srows[first]], 12), return_inverse=True, return_counts=True)
        shared = int(np.sum(cnt[inv] > 1))               # sections whose target another section also has
        how = 'runs of subsections holding copies of one slip rate' if spec in ('auto', 'none') else f'from {spec}'
        sizes = (f'{len(ks)} sections ({how}: {int((ks > 1).sum())} with 2-{ks.max()} subsections, median {np.median(ks[ks > 1]):.0f}; '
                 f'{int((ks == 1).sum())} single subsections)' if (ks > 1).any() else f'{len(ks)} sections, all single subsections')
        if weigh:
            say(f'== slip-rate sections ({spec!r}): {len(srows)} rows in {sizes}; each section\'s rows are divided by sqrt(k), so its '
                'measurement counts once; single subsections are unchanged')
        else:
            say(f'== slip-rate sections ({spec!r}): every slip-rate row counts as its own measurement (the inputs as given), so in '
                f'{len(srows)} rows each of the {sizes} counts its measurement once per subsection')
        if spec == 'auto' and shared:
            say(f'   note: {shared} sections share their target with another section; some may be one section split in two, or '
                'neighbouring sections whose slip rates happen to be equal; a mapping file (--slip-sections FILE) settles it')
        for nt in notes:
            say('   note: ' + nt)
        if weigh or T_raw is not None:
            G = sp.csc_matrix(sp.diags(row_scale) @ G)
            d = d * row_scale
        n_other = int(nonempty.sum()) - len(srows) - n_soft
        chi2_exp = chi2_expectation(ks, (1.0 / np.sqrt(ks) if weigh else np.ones(len(ks))) * (t_sec if T_raw is not None else 1.0),
                                    n_other, const)
        say(f'   fit check: if the uncertainties are right, the chi^2 of a draw should be near {chi2_exp[0]:.0f} +- {chi2_exp[1]:.0f} '
            + (f'({len(ks)} slip-rate measurements, one per section'
               + (f', counted as {chi2_exp[0] - n_other - const:.0f} with the template groups\'' + (' and borrowed rates\'' if args.cfm_rate_links else '') + ' correlation' if T_raw is not None else '')
               + f', and {n_other} other rows' if weigh else
               f'({len(srows)} slip-rate rows, whose copies of one section share its error, which widens the spread, and {n_other} other rows')
            + (f', plus a constant {const:g} from the all-zero rows kept' if const else '')
            + (f'; the {n_soft} soft zero-forcing rows kept are left out' if n_soft else '') + '; assuming each section\'s slip rate is uniform along it)')
    else:
        chi2_exp = chi2_expectation([], [], int(nonempty.sum()) - n_soft, const)
        say(f'   fit check: if the uncertainties are right, the chi^2 of a draw should be near {chi2_exp[0]:.0f} +- {chi2_exp[1]:.0f} (every row its own measurement)')

    # ---- MFD uncertainty: the bins' overall level, their bin-to-bin shape as the inputs give it
    mfd_spec, mfd_c = str(args.mfd_uncertainty), 1.0
    if args.bins_block in bnames:
        Pb = dict(G=G, d=d, block=block, block_names=bnames, keep_rows=keep_r)
        try:
            M = mfd_uncertainty(Pb, mfd_spec, args.bins_block, args.lowest_bin, args.bin_width)
        except ValueError as e:
            raise SystemExit(f'--mfd-uncertainty: {e}')
        mfd_c, B, lo, ri, ro = M['scale'], M['bins'], M['lo'], M['rel_in'], M['rel_out']
        w = args.bin_width
        rng = lambda k: f'{lo[k]:.2f}-{lo[k] + w:.2f}'
        top, low = int(np.argmax(M['R'])), int(np.argmin(M['R']))
        at = lambda r: ((f'{100 * r[M["ref"]]:.1f}% at {rng(M["ref"])} (' if M['ref'] is not None else '(')
                        + f'from {100 * r[top]:.1f}% at the highest-rate bin, {rng(top)}, to {100 * r[low]:.1f}% at the lowest-rate '
                        f'bin, {rng(low)})')
        shape = ('' if M['power'] is None else
                 f', growing as R_j^-{M["power"]:.3f} towards the rarer bins'
                 + (' (exactly)' if M['power_resid'] < 1e-6 else f' (roughly: residual sd {M["power_resid"]:.2g} in ln)'))
        say(f'== MFD uncertainty ({mfd_spec!r}): the inputs give the {B} magnitude bins (original rows {M["orig"][0]}-'
            f'{M["orig"][-1]}, {rng(0)} to {rng(B - 1)}) relative uncertainties of {at(ri)}{shape}')
        implied = lambda tot, sl, short=False: f'+-{100 * tot:.1f}%' + ('' if sl is None else
                                                                        f' and +-{sl:.3f}' if short else
                                                                        f' and their slope to +-{sl:.3f} in b')
        if mfd_spec.lower() == 'as-given':
            say(f'   every bin counts as its own measurement (the inputs as given): the bin rows alone pin the bins\' total rate '
                f'to {implied(M["total_in"], M["slope_in"])}')
        else:
            why = (f'the bins are a projection of two measurements (the rate of M>=5 earthquakes and the b-value), so together '
                   f'they should carry two measurements\' worth of information, not one per bin: every bin\'s uncertainty is '
                   f'multiplied by sqrt({B}/2) = {mfd_c:.3f}' if mfd_spec.lower() == 'two-measurements' else
                   f'the {rng(M["ref"])} bin\'s relative uncertainty set to {100 * float(mfd_spec):.3g}%: every bin\'s '
                   f'uncertainty is multiplied by {mfd_c:.3f}')
            say(f'   {why} (its row divided by it), keeping the inputs\' bin-to-bin shape: {at(ro)}')
            say(f'   the bin rows alone now pin the bins\' total rate to {implied(M["total_out"], M["slope_out"])} (the inputs: '
                f'{implied(M["total_in"], M["slope_in"], True)}); the soft top\'s width, log10(1 + the bin\'s relative '
                f'uncertainty), follows: {np.log10(1 + ro.min()):.3f}-{np.log10(1 + ro.max()):.3f} decades')
        if args.slip_block in bnames:                    # the magnitudes rest on the bins' order: check it against sizes
            Gc = sp.csr_matrix(G)
            sr = np.flatnonzero(block == bnames.index(args.slip_block))
            nsub = np.asarray((Gc[sr] != 0).sum(0)).ravel()
            of = np.asarray((Gc[M['rows']] != 0).astype(np.int8).argmax(0)).ravel()
            med = np.array([np.median(nsub[of == k]) if np.any(of == k) else np.nan for k in range(B)])
            ok_ = np.isfinite(med)
            rk = lambda v: np.argsort(np.argsort(v, kind='stable'), kind='stable')
            rho = (float(np.corrcoef(rk(np.flatnonzero(ok_)), rk(med[ok_]))[0, 1])
                   if ok_.sum() > 2 and np.ptp(med[ok_]) > 0 else float('nan'))
            if not rho > 0.5:
                say(f'   WARNING: rupture sizes do not rise with the bins\' original order (rank correlation {rho:+.2f}); '
                    'the magnitudes above, and the M7.0-7.1 bin, may be wrong: check --lowest-bin and --bin-width')
        if mfd_c != 1.0:
            G, d, row_scale = scale_rows(G, d, row_scale, M['rows'], 1.0 / mfd_c)
    elif mfd_spec.lower() not in ('as-given', 'two-measurements'):
        raise SystemExit(f'--mfd-uncertainty {mfd_spec}: there are no magnitude-bin rows to set it for')
    elif mfd_spec.lower() != 'as-given':
        say(f'   no magnitude-bin rows, so --mfd-uncertainty {mfd_spec!r} has nothing to do')
    bins_lowest = None                                   # the lowest bin left after cleaning (MMIN above 6.8 empties the lower ones)
    if args.from_rupture_set and args.bins_block in bnames and rsi.get('bin_lo'):
        b_orig = np.asarray(keep_r)[block == bnames.index(args.bins_block)]
        k_ = b_orig - rsi['bin_rows'][0]
        if len(k_) and k_.min() >= 0 and k_.max() < len(rsi['bin_lo']):
            bins_lowest = float(min(rsi['bin_lo'][int(j)] for j in k_))
            if abs(bins_lowest - args.lowest_bin) > 1e-6:
                say(f'   the lowest bin left: {bins_lowest:.2f}-{bins_lowest + args.bin_width:.2f} (the ones below it hold no '
                    'ruptures after cleaning)')
            elif args.min_mag is None:
                bins_lowest = None                       # as before MMIN: nothing to record
    save_problem(args.out, G, d, sig, args.lo, args.hi, keep_r, keep_c, block, bnames, branges, raw_shape=A.shape,
                 row_scale=row_scale, section=section, slip_sections=str(spec), chi2_expect=np.array(chi2_exp),
                 mfd_uncertainty=mfd_spec, mfd_scale=mfd_c,
                 mfd_gr=None if mfd_gr_info is None else mfd_gr_info[0],
                 mfd_pdf_th=None if mfd_gr_info is None else mfd_gr_info[1], mfd_pdf_best=None if mfd_gr_info is None else mfd_gr_info[2],
                 mfd_pdf_q84=None if mfd_gr_info is None else mfd_gr_info[3],
                 mfd_gr_bgrid=None if mfd_gr_info is None else mfd_gr_info[4],
                 mfd_gr_shape=None if mfd_gr_info is None else mfd_gr_info[5],
                 mfd_in_rel=None if mfd_gr_info is None else mfd_gr_info[6],
                 mfd_in_R=None if mfd_gr_info is None else mfd_gr_info[7],
                 mfd_fixed_x=None if mfd_fixed_info is None else mfd_fixed_info[0],     # MFD_MONOTONIC's fixed parts
                 mfd_fixed=None if mfd_fixed_info is None else mfd_fixed_info[1],         # (off-fault + sub-seismogenic)
                 mfd_fixed_n5=None if mfd_fixed_info is None else mfd_fixed_info[2],      # per 0.1 bin, and the partition's
                 mfd_fixed_b=None if mfd_fixed_info is None else mfd_fixed_info[3],       # N5 and b
                 split_lo2=None if L2_raw is None else L2_raw[keep_r], split_hi2=None if H2_raw is None else H2_raw[keep_r],
                 **({} if PDF is None else dict(slip_pdf_key=PDF['key'][keep_r], slip_pdf_mode=PDF['mode'][keep_r],
                                                slip_pdf_slo=PDF['slo'][keep_r], slip_pdf_shi=PDF['shi'][keep_r],
                                                **{'slip_pdf_' + k_: v_ for k_, v_ in PDF['tables'].items()})),
                 cfm_sliprates=None if L2_raw is None else np.array([os.path.basename(args.cfm_sliprates),
                                                                    f'{args.cfm_sigmas:g}',
                                                                    '1',   # the sd multiplier, always 1 (option removed 2026-11-23)
                                                                    args.cfm_pref, 'rounding' if args.cfm_rounding else '',
                                                                    os.path.basename(args.cfm_timeframe) if args.cfm_timeframe else '',
                                                                    args.cfm_timeframe_shape if args.cfm_timeframe else '']),
                 slip_rate_factor=args.slip_rate_factor, slip_sd_multiplier=1.0 if args.cfm_sliprates else None,
                 template_scale=t_keep, cfm_template_rho=args.cfm_template_rho,
                 cfm_rate_links=True if args.cfm_rate_links else None,
                 sections_by_fault=True if par_s is not None else None,
                 slip_along='tapered' if W_taper is not None else None,
                 moment_constant=args.moment_constant, csep_region=True if args.csep_region else None,
                 trace_jump_max=np.nan if args.trace_jump_max is None else args.trace_jump_max,
                 turn_max=np.nan if args.turn_max is None else args.turn_max,
                 junction_alpha=jc_rec.get('alpha') if jc_rec else None, junction_base=jc_rec['base_ruptures'] if jc_rec else None,
                 mmin=args.min_mag, bins_lowest=bins_lowest)
    say(f'   saved cleaned problem -> {args.out}   ({time.time() - t0:.1f}s)')
    from cru_common import removed_columns, removed_path, save_removed
    f_rm = removed_path(args.out)                  # the filters' ruptures on the kept rows, for the fit figures' references
    try:                                           # (2026-11-30: NZSHM22's solution predicted from all of its ruptures)
        cols_rm = np.setdiff1d(new_f, np.union1d(info['pen_c'], info.get('soft_c', np.zeros(0, int))))   # the filters' alone
        G_rm, c_rm = removed_columns(A, G, keep_r, keep_c, cols_rm)
        save_removed(f_rm, G_rm, c_rm)
        say(f'   the {len(c_rm):,} ruptures the rupture filters removed, on the kept rows ({G_rm.nnz:,} entries, scaled as '
            f'the cleaned rows) -> {f_rm}, for the fit figures\' references')
    except ValueError as e:
        if os.path.exists(f_rm):
            os.remove(f_rm)                        # never one from another cleaning
        say(f'   the removed ruptures\' rows not kept ({e}): the fit figures\' references leave those ruptures out')
    say('   magnitude-bin rows, checked on the saved problem: ' + check_bin_rows(load_problem(args.out), args.bins_block))
    if args.bins_block in bnames:                  # the bins' edges against the ruptures' magnitudes, when a rupture set is at hand
        from cru_common import find_rupture_set, check_bin_magnitudes
        try:
            rd_m = find_rupture_set(args.rupture_set) if args.rupture_set else find_rupture_set(os.path.dirname(os.path.abspath(args.A)))
        except ValueError:
            rd_m = None
        if rd_m is not None and os.path.exists(os.path.join(rd_m, 'properties.csv')):
            try:
                say('   magnitude-bin edges: ' + check_bin_magnitudes(load_problem(args.out), rd_m, args.bins_block,
                                                                    args.lowest_bin, args.bin_width))
            except ValueError as e:
                raise SystemExit(f'magnitude bins: {e}')
        else:
            say('   magnitude-bin edges: not checked against the ruptures\' magnitudes (no rupture set with properties.csv)')

    # ---- scales
    cn = column_norms(G)
    s_cond = sig / cn
    nnzc = np.diff(G.indptr)
    say('== scales (sigma = %g, box [%g, %g])' % (sig, args.lo, args.hi))
    say('   ' + describe(cn, '||G_i||'))
    say('   ' + describe(s_cond, 'conditional sd s_i = sigma/||G_i||'))
    say('   ' + describe(u * cn / sig, 'rho_i = (hi-lo)||G_i||/sigma'))
    say('   ' + describe(nnzc, 'nonzeros per column', '%d'))
    rowsum = np.asarray(abs(G).sum(1)).ravel()
    collective = 0.1 * sig / rowsum.max()           # with every rupture at this rate, no prediction moves by more than 0.1 sigma
    say(f'   collective negligibility: with every rupture at the same rate, no prediction moves by more than 0.1 sigma below '
        f'{collective:.2g} (0.01 sigma below {collective / 10:.2g}; busiest row: original row {keep_r[int(np.argmax(rowsum))]}); '
        f"the floor 1e{args.diag_floor:g} is {'below' if 10.0 ** args.diag_floor <= collective else 'ABOVE'} this scale")
    Gr = G.tocsr()
    cap = np.full(n, np.inf)
    spread = np.full(n, np.inf)
    if info['negatives'] == 0:
        rowsum = np.asarray(G.sum(1)).ravel()
        for j in range(N):
            lo_, hi_ = Gr.indptr[j], Gr.indptr[j + 1]
            cols = Gr.indices[lo_:hi_]
            if hi_ == lo_:
                continue
            cap[cols] = np.minimum(cap[cols], (d[j] + 3 * sig) / Gr.data[lo_:hi_])
            spread[cols] = np.minimum(spread[cols], max(d[j], 0) / rowsum[j])
        say('   ' + describe(cap, 'data cap (d_j + 3 sigma)/G_ji (G >= 0 so m_i cannot exceed this)'))
        say(f'   -> upper bound hi = {args.hi:g} binds for {np.sum(cap > args.hi)} parameters')
        say('   ' + describe(spread, 'even-share rate: min_j d_j / sum_k G_jk'))
        say('   ' + describe(spread / s_cond, 'even-share rate / conditional sd'))

    # ---- spectrum, resolution, HMC stiffness
    GGt = (Gr @ Gr.T).toarray()
    lam, U = np.linalg.eigh(GGt)
    lam, U = lam[::-1], U[:, ::-1]
    sv = np.sqrt(np.clip(lam, 0, None))
    rank = int(np.sum(lam > 1e-12 * lam[0]))
    n_data = int(np.sum(np.diff(Gr.indptr) > 0))
    say('== spectrum: singular values s_1 = %.4g, s_%d = %.4g, numerical rank %d of %d rows (%d non-empty)' % (sv[0], rank, sv[rank - 1], rank, N, n_data))
    say('   s_k at k = 1, 10, 50, 100, 200, 300, 400: ' + ', '.join('%.3g' % sv[k - 1] for k in [1, 10, 50, 100, 200, 300, 400] if k <= N))
    Us = np.ascontiguousarray(U[:, :rank].T) / sv[:rank, None]   # contiguous: @ on the reversed view of U bypasses BLAS
    Gc, R = G.tocsc(), np.empty(n)
    for c0 in range(0, n, 1024):                     # R_ii = ||S^-1 U^T G_i||^2 by column blocks, with no dense copy of G,
        Sb = Gc[:, c0:c0 + 1024]                     # over the rows each block touches (about a fifth of them at 2e5)
        rows = np.unique(Sb.indices)
        Wb = Us[:, rows] @ Sb[rows].toarray()
        R[c0:c0 + 1024] = np.einsum('ij,ij->j', Wb, Wb)
    say('   ' + describe(R, 'resolution diagonal R_ii') + f';  sum = {R.sum():.1f} (= rank)')
    Gn = Gr @ sp.diags(1.0 / cn)
    ev_n = np.linalg.eigvalsh((Gn @ Gn.T).toarray())[::-1]
    say('   cosine-Gram eigenvalues (diag(G^T G)-scaled): top %s; omega_max = %.1f for HMC with mass diag(G^T G)/sigma^2'
        % (np.round(ev_n[:4], 1), np.sqrt(ev_n[0])))

    # ---- duplicates
    dup = None
    if not 0.0 < args.dup_cos < 1.0:
        raise SystemExit(f'--dup-cos {args.dup_cos:g}: give a cosine between 0 and 1 (0.99 by default)')
    dup_th = tuple(sorted({float(args.dup_cos), 0.99, 0.999, 0.9999} - {t_ for t_ in (0.99, 0.999, 0.9999) if t_ < args.dup_cos}))
    if not args.no_duplicates:
        t = time.time()
        if args.dup_cross_cos is not None and args.bins_block in bnames:   # each column's bin: its bin row's index
            Gbr = sp.csr_matrix(G)[np.flatnonzero(block == bnames.index(args.bins_block))]
            cbin = np.full(G.shape[1], -1, np.int64)
            for k_ in range(Gbr.shape[0]):
                cbin[Gbr.indices[Gbr.indptr[k_]:Gbr.indptr[k_ + 1]]] = k_
            dup = near_duplicates(G, cn, thresholds=dup_th, low=args.dup_cross_cos,
                                  keep_low=lambda i, j: (cbin[i] != cbin[j]) & (cbin[i] >= 0) & (cbin[j] >= 0))
        else:
            dup = near_duplicates(G, cn, thresholds=dup_th)
        took = time.time() - t
        flat_txt = f', {dup["flat_columns"]} flat columns compared with one another' if dup['flat_columns'] else ''
        say(f'== near-duplicate columns (cosine similarity; {100 * dup["computed"]:.1f}% of the cosines a full search computes, '
            f'the others ruled out exactly{flat_txt}; {took:.1f}s)')
        for k in [k for k in dup if k.startswith('cos>')]:
            v = dup[k]
            say(f'   {k:10s}: {v["pairs"]:7d} pairs, {v["cols_in_groups"]:6d} columns in {v["groups"]:5d} groups, largest group {v["largest"]}')
        say(f'   exactly proportional pairs (cos > 1 - 1e-12): {dup["exact_proportional_pairs"]}')
        if args.dup_cross_cos is not None and args.bins_block in bnames:
            nx_ = int(np.sum(dup['pairs_cos'] <= min(dup_th)))
            say(f'   cos>{args.dup_cross_cos:g} across magnitude bins (--dup-cross-cos, for gibbs.py --swap-cos-cross): {nx_} more '
                f'pairs, between ruptures in different bins')

    # ---- best fit (no prior: the data's own tension), unless --no-nnls
    m_nnls = r = chi2_min = None
    if args.no_nnls:
        say('== no best fit (--no-nnls)')
    else:
      t = time.time()
      m_nnls, its = nnls_lawson_hanson(G, d)
      r = G @ m_nnls - d
      grad = G.T @ r / sig ** 2
      chi2_min = float(r @ r) / sig ** 2
      say(f'== best fit (Lawson-Hanson NNLS, {its} outer iterations, {time.time() - t:.1f}s)')
      say(f'   chi^2_min = {chi2_min:.2f} for N = {N} rows, {n_data} non-empty (chi^2/N = {chi2_min / N:.3f}); nonzeros {np.sum(m_nnls > 0)}; '
          f'max m = {m_nnls.max():.3g} (hi = {args.hi:g} {"binds!" if m_nnls.max() > args.hi else "does not bind"}); sum m = {m_nnls.sum():.4g}')
      for b, nm in enumerate(bnames):
          k = block == b
          say(f'   block {nm:9s}: chi^2 = {r[k] @ r[k] / sig ** 2:7.2f} over {k.sum():3d} rows, max |r|/sigma = {abs(r[k]).max() / sig:.2f}')
      tol = 1e-9 * np.abs(G.T @ d).max() / sig ** 2       # nnls_lawson_hanson's default stopping tolerance, as a gradient
      say(f'   KKT: min gradient on zero set = {grad[m_nnls == 0].min():.3g} (>= 0 required, to within the stopping tolerance '
          f'{tol:.2g}), max |gradient| on support = {abs(grad[m_nnls > 0]).max():.2g}')
      if args.bins_block in bnames:                        # the best fit's bin totals: the data's own tension, with no prior
          brow = np.flatnonzero(block == bnames.index(args.bins_block))
          Gb = sp.csr_matrix(G)[brow]
          coef = np.array([Gb.data[Gb.indptr[k]] for k in range(len(brow))])
          tgt, tot = d[brow] / coef, (Gb @ m_nnls) / coef
          rr = tot / tgt - 1
          say(f'   magnitude bins in the best fit: totals {100 * rr.min():+.1f}% to {100 * rr.max():+.1f}% of their targets (median '
              f'{100 * np.median(rr):+.1f}%), within {np.abs(rr * d[brow]).max():.2f} of their uncertainties; total {tot.sum():.4g} '
              f'against {tgt.sum():.4g} ({100 * (tot.sum() / tgt.sum() - 1):+.1f}%)')

    np.savez(f_res, cn=cn, s_cond=s_cond, collective=collective, cap=cap, spread=spread, sv=sv, R=R, ev_n=ev_n,
             **({} if m_nnls is None else dict(m_nnls=m_nnls, r_nnls=r, chi2_min=chi2_min)), block=block,
             dup_i=dup['pairs_i'] if dup else np.zeros(0, int), dup_j=dup['pairs_j'] if dup else np.zeros(0, int),
             dup_cos=dup['pairs_cos'] if dup else np.zeros(0),
             dup_cross_cos=np.nan if args.dup_cross_cos is None else float(args.dup_cross_cos), dup_cos_min=float(min(dup_th)))
    if m_nnls is not None:
        m_orig = np.zeros(A.shape[1])                    # the best fit as rate vectors (original rupture numbering, removed
        m_orig[keep_c] = m_nnls                          # ruptures 0), for the fit figures (plot_*.py)
        pen = np.ones(A.shape[1], int)
        pen[keep_c] = 0
        os.makedirs(d_nnls, exist_ok=True)
        np.savez(f_vec, mean=m_orig, penalised=pen, model='best fit (NNLS)')
        with open(f_csv, 'w', newline='') as fh:         # and as a table with the rows of make_tables.py's rate_vectors.csv
            wr = csv.writer(fh)
            wr.writerow(['rupture', 'penalised', 'best_fit'])
            wr.writerows([i, pen[i], fmt_rate(m_orig[i])] for i in range(len(m_orig)))
    for f in (old_vec, old_csv) + ((f_vec, f_csv) if m_nnls is None else ()):
        if os.path.exists(f):                            # an earlier cleaning's best fit would not match this problem
            os.remove(f)
    open(f_sum, 'w').write('\n'.join(LOG) + '\n')

    # ---- figure (on request)
    if not args.figure or m_nnls is None:
        if os.path.exists(f_png):                     # an earlier cleaning's, which would not match this one
            os.remove(f_png)
        say(f'== done in {time.time() - t0:.1f}s: {args.out}, {f_res}, {f_sum}' + ('' if m_nnls is None else f', {f_vec}, {f_csv}'))
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    bins = np.linspace(-9, 0, 91)
    ax[0, 0].hist(np.log10(s_cond), bins, alpha=.6, label=r'conditional sd $\sigma/\|G_i\|$')
    if np.isfinite(cap).all():
        ax[0, 0].hist(np.log10(cap), bins, alpha=.6, label=r'data cap $(d_j+3\sigma)/G_{ji}$')
        ax[0, 0].hist(np.log10(spread), bins, alpha=.6, label='even-share rate')
    ax[0, 0].axvline(np.log10(args.hi), color='k', ls='--', lw=1, label=f'upper bound {args.hi:g}')
    ax[0, 0].set_xlabel(r'$\log_{10}$ (model units)'); ax[0, 0].set_ylabel('parameters'); ax[0, 0].legend(fontsize=8)
    ax[0, 0].set_title('Scales per parameter')
    ax[0, 1].semilogy(np.arange(1, N + 1), np.maximum(sv, 1e-3), '.', ms=3)
    ax[0, 1].set_xlabel('k'); ax[0, 1].set_ylabel('singular value'); ax[0, 1].set_title(f'Spectrum of G (rank {rank})')
    ax[1, 0].hist(np.log10(np.clip(R, 1e-6, 1)), 60)
    ax[1, 0].set_xlabel(r'$\log_{10} R_{ii}$'); ax[1, 0].set_ylabel('parameters'); ax[1, 0].set_title('Resolution diagonal')
    for b, nm in enumerate(bnames):
        k = np.flatnonzero(block == b)
        ax[1, 1].plot(k, r[k] / sig, '.', ms=3, label=nm)
    ax[1, 1].axhline(0, color='k', lw=.5)
    ax[1, 1].set_xlabel('row (cleaned index)'); ax[1, 1].set_ylabel(r'residual $(Gm-d)/\sigma$'); ax[1, 1].set_ylim(-3, 2)
    ax[1, 1].set_title(rf'NNLS best fit, $\chi^2_{{min}}$ = {chi2_min:.1f}'); ax[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f_png, dpi=120)
    say(f'== done in {time.time() - t0:.1f}s: {args.out}, {f_res}, {f_sum}, {f_png}'
        + f', {f_vec}, {f_csv}')


if __name__ == '__main__':
    main()
