"""Shared I/O and MCMC diagnostics for the workflow's scripts (preliminaries.py, gibbs.py and the others), and the notebook's
log of everything it prints.

Problem convention throughout: minimise ||G m - d||^2 / (2 sigma^2) with lo <= m <= hi, i.e. the target
density is exp(-||G m - d||^2 / (2 sigma^2) - beta . m) on the box (beta = 0 is the flat prior).
"""
import glob
import io
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import scipy.sparse as sp


# --------------------------------------------------------------------------- I/O
def load_colt_sparse(path):
    """Read a Colt-style sparse dump: header 'N x n sparse matrix, nnz = k', then '(i,j)<TAB>value' lines, 0-based."""
    import pandas as pd
    with open(path) as f:
        header = f.readline()
        body = f.read()
    m = re.search(r'(\d+)\s*x\s*(\d+).*?nnz\s*=\s*(\d+)', header)
    if not m:
        raise ValueError(f'unrecognised header in {path!r}: {header[:80]!r}')
    N, n, nnz = map(int, m.groups())
    body = body.replace('(', '').replace(')', '').replace(',', '\t')
    df = pd.read_csv(io.StringIO(body), sep='\t', header=None, names=['r', 'c', 'v'],
                     dtype={'r': np.int64, 'c': np.int64, 'v': np.float64})
    if len(df) != nnz:
        print(f'warning: header says nnz = {nnz} but {len(df)} entries were read')
    A = sp.csc_matrix((df.v.values, (df.r.values, df.c.values)), shape=(N, n))
    A.sum_duplicates()
    return A


def load_vector(path):
    """Read d from a JSON/Python-style list '[a, b, ...]' or from whitespace/comma separated text."""
    txt = open(path).read().strip()
    try:
        return np.asarray(json.loads(txt), dtype=np.float64)
    except json.JSONDecodeError:
        return np.array(re.split(r'[\s,\[\]]+', txt.strip('[] \n')), dtype=np.float64)


def save_problem(path, G, d, sigma, lo, hi, keep_rows, keep_cols, block, block_names, block_rows, raw_shape=None, **fields):
    """fields: optional extra arrays, e.g. row_scale, section, slip_sections and chi2_expect (see slip_sections)."""
    G = sp.csc_matrix(G)
    extra = {} if raw_shape is None else {'raw_shape': np.array(raw_shape)}
    extra.update({k: np.asarray(v) for k, v in fields.items() if v is not None})
    np.savez(path, data=G.data, indices=G.indices, indptr=G.indptr, shape=np.array(G.shape),
             d=d, sigma=sigma, lo=lo, hi=hi, keep_rows=keep_rows, keep_cols=keep_cols,
             block=block, block_names=np.array(block_names), block_rows=np.array(block_rows), **extra)


def load_problem(path):
    """Load the cleaned problem written by preliminaries.py. Problems written before slip-rate sections existed load
    with row_scale 1, no sections (-1), slip_sections 'none' and chi2_expect None; problems written before the MFD
    uncertainty setting existed load with mfd_uncertainty 'as-given' and mfd_scale 1 (the inputs' bin uncertainties).

    row_scale is the factor cleaning multiplied each row by, relative to the inputs: 1/sqrt(k) for a slip-rate
    section's k rows, and 1/mfd_scale for the magnitude-bin rows, whose uncertainties cleaning multiplied by mfd_scale
    (preliminaries.py --mfd-uncertainty); dividing a row's target and predictions by it gives them in the inputs' units."""
    z = np.load(path, allow_pickle=False)
    G = sp.csc_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
    N = G.shape[0]
    names = [str(s) for s in z['block_names']]
    return dict(G=G, d=z['d'].astype(np.float64), sigma=float(z['sigma']), lo=float(z['lo']), hi=float(z['hi']),
                keep_rows=z['keep_rows'], keep_cols=z['keep_cols'], block=z['block'],
                block_names=names, block_rows=[str(s) for s in z['block_rows']],
                raw_shape=tuple(int(v) for v in z['raw_shape']) if 'raw_shape' in z.files else None,
                row_scale=z['row_scale'].astype(np.float64) if 'row_scale' in z.files else np.ones(N),
                section=z['section'].astype(np.int64) if 'section' in z.files else np.full(N, -1, np.int64),
                slip_sections=str(z['slip_sections']) if 'slip_sections' in z.files else 'none',
                chi2_expect=tuple(float(v) for v in z['chi2_expect']) if 'chi2_expect' in z.files else None,
                mfd_uncertainty=str(z['mfd_uncertainty']) if 'mfd_uncertainty' in z.files else 'as-given',
                mfd_scale=float(z['mfd_scale']) if 'mfd_scale' in z.files else 1.0,
                split_lo2=z['split_lo2'].astype(np.float64) if 'split_lo2' in z.files else None,
                split_hi2=z['split_hi2'].astype(np.float64) if 'split_hi2' in z.files else None,
                cfm_sliprates=[str(v) for v in z['cfm_sliprates']] if 'cfm_sliprates' in z.files else None,
                slip_rate_factor=float(z['slip_rate_factor']) if 'slip_rate_factor' in z.files else None,
                slip_sd_multiplier=float(z['slip_sd_multiplier']) if 'slip_sd_multiplier' in z.files else None,
                template_scale=z['template_scale'].astype(np.float64) if 'template_scale' in z.files else None,
                cfm_template_rho=float(z['cfm_template_rho']) if 'cfm_template_rho' in z.files else None,
                cfm_rate_links=bool(z['cfm_rate_links']) if 'cfm_rate_links' in z.files else False,
                sections_by_fault=bool(z['sections_by_fault']) if 'sections_by_fault' in z.files else False,
                slip_along=str(z['slip_along']) if 'slip_along' in z.files else 'uniform',
                moment_constant=float(z['moment_constant']) if 'moment_constant' in z.files else MOMENT_C_NZSHM22,
                csep_region=bool(z['csep_region']) if 'csep_region' in z.files else False,   # CSEP_REGION (2026-11-26)
                trace_jump_max=(float(z['trace_jump_max']) if 'trace_jump_max' in z.files and np.isfinite(float(z['trace_jump_max']))
                                else None),                     # TRACE_JUMP_MAX (2026-11-26): km, or None (no limit)
                turn_max=(float(z['turn_max']) if 'turn_max' in z.files and np.isfinite(float(z['turn_max']))
                          else None),                           # TURN_MAX (2026-11-30): degrees, or None (no limit)
                junction_alpha=float(z['junction_alpha']) if 'junction_alpha' in z.files else None,   # JUNCTION_CUTS (2026-11-26):
                junction_base=int(z['junction_base']) if 'junction_base' in z.files else None,        # alpha, the original count
                mmin=float(z['mmin']) if 'mmin' in z.files else 6.8,     # MMIN (2026-11-26): the smallest magnitude kept
                bins_lowest=float(z['bins_lowest']) if 'bins_lowest' in z.files else None,   # the lowest bin left (its lower edge)
                mfd_gr=str(z['mfd_gr']) if 'mfd_gr' in z.files else None,
                mfd_pdf_th=z['mfd_pdf_th'].astype(np.float64) if 'mfd_pdf_th' in z.files else None,
                mfd_pdf_best=z['mfd_pdf_best'].astype(np.float64) if 'mfd_pdf_best' in z.files else None,
                mfd_pdf_q84=z['mfd_pdf_q84'].astype(np.float64) if 'mfd_pdf_q84' in z.files else None,
                mfd_gr_bgrid=z['mfd_gr_bgrid'].astype(np.float64) if 'mfd_gr_bgrid' in z.files else None,
                mfd_gr_shape=z['mfd_gr_shape'].astype(np.float64) if 'mfd_gr_shape' in z.files else None,
                mfd_in_rel=z['mfd_in_rel'].astype(np.float64) if 'mfd_in_rel' in z.files else None,
                mfd_in_R=z['mfd_in_R'].astype(np.float64) if 'mfd_in_R' in z.files else None,
                mfd_fixed_x=z['mfd_fixed_x'].astype(np.float64) if 'mfd_fixed_x' in z.files else None,   # MFD_MONOTONIC (2026-11-30):
                mfd_fixed=z['mfd_fixed'].astype(np.float64) if 'mfd_fixed' in z.files else None,          # the off-fault and
                mfd_fixed_n5=float(z['mfd_fixed_n5']) if 'mfd_fixed_n5' in z.files else None,            # sub-seismogenic MFD
                mfd_fixed_b=float(z['mfd_fixed_b']) if 'mfd_fixed_b' in z.files else None,               # per 0.1 bin
                path=os.path.abspath(path),                     # where it was read from (its _removed.npz beside it)
                **{k_: (z[k_] if k_ == 'slip_pdf_names' else z[k_].astype(np.int32 if k_ == 'slip_pdf_key' else np.int64 if k_ == 'slip_pdf_off' else np.float64))
                   if k_ in z.files else None
                   for k_ in ('slip_pdf_key', 'slip_pdf_mode', 'slip_pdf_slo', 'slip_pdf_shi', 'slip_pdf_names', 'slip_pdf_y0',
                              'slip_pdf_h', 'slip_pdf_off', 'slip_pdf_g', 'slip_pdf_gp', 'slip_pdf_E', 'slip_pdf_V', 'slip_pdf_f')})


def removed_path(problem_path):
    """The cleaned problem's side file of the ruptures cleaning removed (cru_clean.npz -> cru_clean_removed.npz)."""
    return os.path.splitext(problem_path)[0] + '_removed.npz'


def removed_columns(A, G, keep_rows, keep_cols, cols):
    """Columns cols that cleaning removed, on the rows it kept (2026-11-30, the user's request: the fit figures'
    references, such as NZSHM22's solution, predicted from the ruptures the rupture filters (TURN_MAX, TRACE_JUMP_MAX)
    removed as well as those this run keeps; not from those cleaning removes in any case, below the minimum magnitudes or
    outside the CSEP region, as in every run's figures before). A is the matrix
    cleaning was given (preliminaries.clean) and G the cleaned problem as saved: each kept row of G is that row of A, on
    the kept columns, times one factor (row_scale and every other per-row weighting), found here as the ratio of their
    entries and checked to be one number per row. Returns (G_out: the kept rows x the removed columns, CSR, with each
    row's factor; out_cols: cols, sorted, in the inputs' numbering). Raises ValueError if the kept columns do not
    have G's pattern or a row's ratio varies (a transformation that is not one factor per row)."""
    A = sp.csr_matrix(A)
    keep_rows, keep_cols = np.asarray(keep_rows, np.int64), np.asarray(keep_cols, np.int64)
    Ar = A[keep_rows].tocsc()
    Ak = sp.csr_matrix(Ar[:, keep_cols])
    Gc = sp.csr_matrix(G, copy=True)
    for M_ in (Ak, Gc):
        M_.eliminate_zeros()
        M_.sort_indices()
    if Ak.shape != Gc.shape or not (np.array_equal(Ak.indptr, Gc.indptr) and np.array_equal(Ak.indices, Gc.indices)):
        raise ValueError("the kept rows and columns of the inputs do not have the cleaned problem's entries")
    nr = len(keep_rows)
    cnt = np.diff(Gc.indptr)
    if (cnt == 0).any():
        raise ValueError(f'{int((cnt == 0).sum())} kept rows have no entries')
    ratio = Gc.data / Ak.data
    s_ = ratio[Gc.indptr[:-1]]
    dev = np.abs(ratio / np.repeat(s_, cnt) - 1.0)
    if dev.size and dev.max() > 1e-6:
        r_ = int(np.repeat(np.arange(nr), cnt)[np.argmax(dev)])
        raise ValueError(f"row {r_} (original row {keep_rows[r_]}) is not the inputs' row times one factor "
                         f'(ratios differ by up to {dev.max():.2g})')
    out_cols = np.unique(np.asarray(cols, np.int64))
    if np.isin(out_cols, keep_cols).any():
        raise ValueError('some of the columns asked for are kept')
    G_out = sp.csr_matrix(sp.diags(s_) @ sp.csr_matrix(Ar[:, out_cols]))
    G_out.eliminate_zeros()
    return G_out, out_cols


def save_removed(path, G_out, out_cols):
    """Write removed_columns' (G_out, out_cols) to path (removed_path of the cleaned problem)."""
    G_out = sp.csr_matrix(G_out)
    np.savez(path, data=G_out.data, indices=G_out.indices, indptr=G_out.indptr, shape=np.array(G_out.shape),
             out_cols=np.asarray(out_cols, np.int64))


def load_removed(P):
    """(G_out, out_cols) from the cleaned problem P's _removed.npz (removed_columns), or None if it has none."""
    if '_removed' in P:                               # read once per problem (two references share it)
        return P['_removed']
    f = removed_path(P['path']) if P.get('path') else None
    if not f or not os.path.exists(f):
        return None
    z = np.load(f)
    G_out = sp.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
    if G_out.shape[0] != P['G'].shape[0]:
        raise SystemExit(f'{f}: {G_out.shape[0]} rows; the cleaned problem has {P["G"].shape[0]} (from another cleaning?)')
    P['_removed'] = (G_out, np.asarray(z['out_cols'], np.int64))
    return P['_removed']


def hermite_eval(tab, t, e):
    """The tabulated misfits (slip_pdf_tables' or slip_sum_pdf's tables) at residuals e: table t[i] at e[i], the cubic Hermite
    interpolant of its values F and slopes D on its uniform grid E0 + k / IH, continued linearly beyond it (the C kernel's
    spt_f, in NumPy)."""
    t = np.asarray(t, np.int64)
    e = np.asarray(e, np.float64)
    e0, ih, off = tab['E0'][t], tab['IH'][t], tab['OFF'][t]
    n = tab['OFF'][t + 1] - off
    x = (e - e0) * ih
    k = np.clip(np.floor(x).astype(np.int64), 0, n - 2)
    s = x - k
    F0, F1, D0, D1 = tab['F'][off + k], tab['F'][off + k + 1], tab['D'][off + k], tab['D'][off + k + 1]
    h = 1.0 / ih
    s2, s3 = s * s, s * s * s
    v = (2 * s3 - 3 * s2 + 1) * F0 + (s3 - 2 * s2 + s) * h * D0 + (-2 * s3 + 3 * s2) * F1 + (s3 - s2) * h * D1
    lo, hi = x <= 0, x >= n - 1
    Fl, Dl = tab['F'][off], tab['D'][off]
    Fh, Dh = tab['F'][off + n - 1], tab['D'][off + n - 1]
    v = np.where(lo, Fl + Dl * (e - e0), v)
    return np.where(hi, Fh + Dh * (e - (e0 + (n - 1) * h)), v)


def quasiconvex_table(F, D, h, name=''):
    """A table's slopes D made safe for the sampler's floor (gibbs.py lb_floor): its cubic Hermite interpolant falling to
    its smallest value and rising after it (quasiconvex), so its largest value on any interval is at an end. On each side
    of the smallest point, a slope of the wrong sign is set to 0 and the pair on each step limited to alpha^2 + beta^2 <= 9
    (Fritsch and Carlson, 1980: the step's cubic then monotone); the values themselves must fall and then rise. Checked
    on 16 points a step. Returns D (a copy), or raises ValueError."""
    F, D = np.asarray(F, float), np.array(D, float)
    k0 = int(np.argmin(F))
    dF = np.diff(F)
    if (dF[:k0] > 0).any() or (dF[k0:] < 0).any():
        raise ValueError(f'{name}: the table does not fall and then rise (its density is not unimodal)')
    D[:k0] = np.minimum(D[:k0], 0.0)                   # falling side: slopes <= 0
    D[k0 + 1:] = np.maximum(D[k0 + 1:], 0.0)           # rising side: >= 0
    for k in list(range(k0)) + list(range(k0, len(F) - 1)):
        if k == k0 and k0 < len(F) - 1 and D[k0] < 0 < D[k0 + 1]:
            continue                                    # the step holding the minimum: checked below
        delta = dF[k] / h
        if delta == 0.0:
            D[k] = D[k + 1] = 0.0
            continue
        a_, b_ = D[k] / delta, D[k + 1] / delta
        r2 = a_ * a_ + b_ * b_
        if r2 > 9.0:
            tau = 3.0 / np.sqrt(r2)
            D[k], D[k + 1] = tau * a_ * delta, tau * b_ * delta
    s = (np.arange(16) + 0.5) / 16                      # the check: the interpolant on 16 points a step
    s2, s3 = s * s, s * s * s
    V = ((2 * s3 - 3 * s2 + 1)[None, :] * F[:-1, None] + (s3 - 2 * s2 + s)[None, :] * h * D[:-1, None]
         + (-2 * s3 + 3 * s2)[None, :] * F[1:, None] + (s3 - s2)[None, :] * h * D[1:, None])
    v = np.r_[np.c_[F[:-1], V].ravel(), F[-1]]
    j0 = int(np.argmin(v))
    tol = 1e-12 * (np.abs(v).max() + 1.0)
    if (np.diff(v[:j0 + 1]) > tol).any() or (np.diff(v[j0:]) < -tol).any():
        raise ValueError(f'{name}: the table\'s interpolant is not quasiconvex after limiting its slopes')
    return D


def slip_pdf_tables(P, L2, H2, rows=None):
    """gibbs.py --slip-misfit exact (since 2026-11-23, the user's request): each slip-rate row scored by its fault's exact
    timeframe-corrected density instead of its split normal. Row j's residual e = alpha_j (Y - c_j) (Y the slip rate as
    the row has it, c_j its split normal's mode, alpha_j = d_j / c_j: the row is linear in Y through 0), and its misfit,
    in the split misfit's units, kappa_j g(Y), g = -2 ln p - min (the fault's table from cleaning, slip_pdf_*), with
    kappa_j = L2_j alpha_j^2 s_lo_j^2 (= H2_j alpha_j^2 s_hi_j^2): exactly L2_j e^2 / H2_j e^2 were p the row's split
    normal. L2, H2: the rows' split weights as the sampler has them (DATATYPES_EQUAL's weight in them). Tables shared by
    rows with the same fault, alpha and kappa (a section's rows). rows: the rows to tabulate (default: every row with a
    density). Returns (dict(E0, IH, OFF, F, D: the tables in residual units, as hermite_eval and the kernel read them;
    t: each tabulated row's table, -1 elsewhere; rows; E, V: each table's mean and variance of its misfit under p; kappa),
    the largest relative mismatch of the two sides' kappa), or (None, 0) without densities."""
    if P.get('slip_pdf_key') is None:
        return None, 0.0
    key = np.asarray(P['slip_pdf_key'])
    d = np.asarray(P['d'], float)[:len(key)]
    rows = np.flatnonzero(key >= 0) if rows is None else np.asarray(rows)
    f = float(P['slip_pdf_f'])
    c = np.asarray(P['slip_pdf_mode'], float)[rows] * 1e3 / f          # the row's mode, mm/yr unscaled (the tables' units)
    slo = np.asarray(P['slip_pdf_slo'], float)[rows] * 1e3 / f
    shi = np.asarray(P['slip_pdf_shi'], float)[rows] * 1e3 / f
    alpha = d[rows] / c                                                 # residual per mm/yr
    kap = np.asarray(L2, float)[rows] * alpha ** 2 * slo ** 2
    kap_h = np.asarray(H2, float)[rows] * alpha ** 2 * shi ** 2
    mism = float(np.max(np.abs(kap_h / kap - 1.0))) if len(rows) else 0.0
    off_k = np.asarray(P['slip_pdf_off'], np.int64)
    y0_k, h_k = np.asarray(P['slip_pdf_y0'], float), np.asarray(P['slip_pdf_h'], float)
    g_all, gp_all = np.asarray(P['slip_pdf_g'], float), np.asarray(P['slip_pdf_gp'], float)
    ident = np.round(np.c_[key[rows], np.log(np.abs(alpha)), np.log(kap), np.log(c)] * [1, 1e9, 1e9, 1e9])
    _, first, inv = np.unique(ident, axis=0, return_index=True, return_inverse=True)
    E0, IH, OFF, F, D, E, V = [], [], [0], [], [], [], []
    for i in first:
        k = key[rows[i]]
        g, gp = g_all[off_k[k]:off_k[k + 1]], gp_all[off_k[k]:off_k[k + 1]]
        a_, kp_ = alpha[i], kap[i]
        E0.append(a_ * (y0_k[k] - c[i]))
        IH.append(1.0 / (a_ * h_k[k]))
        F.append(kp_ * g)
        D.append(quasiconvex_table(kp_ * g, kp_ * gp / a_, a_ * h_k[k], str(P['slip_pdf_names'][k])))
        OFF.append(OFF[-1] + len(g))
        E.append(kp_ * float(P['slip_pdf_E'][k]))
        V.append(kp_ ** 2 * float(P['slip_pdf_V'][k]))
    t = np.full(len(key), -1, np.int64)
    t[rows] = np.asarray(inv).ravel()
    return (dict(E0=np.array(E0), IH=np.array(IH), OFF=np.array(OFF, np.int64), F=np.concatenate(F), D=np.concatenate(D),
                 t=t, rows=rows, E=np.array(E), V=np.array(V), kappa=kap), mism)


def slip_sum_pdf_tables(P, info, rows_s, c_eff, per_sd=400):
    """gibbs.py --slip-misfit exact with --slip-sum (since 2026-11-23, the user's request): each cross-section's summed
    slip rate scored by the density of the sum of its parent faults' slip rates, the convolution of their exact densities,
    instead of a Gaussian about the summed targets. Strip k's target sum is W_k = sum_p a_kp Y_p, Y_p each parent's slip
    rate as the rows have it (mm/yr, the slip-rate factor in it; cleaning's density, slip_pdf_*), a_kp the parent's
    subsections' w_ki c_i added up (one rate per parent, the parents independent, as the Gaussian's sigma_k has them);
    the strip's row (plate_rate.slip_sum_rows, scaled by c_eff) has residual e = c_eff (S - T_k), S the model's sum and T_k
    the targets'. Its misfit, kappa_k g_k(S), g_k = -2 ln p_k - min, kappa_k = c_eff^2 sigma_k^2: exactly e^2 were the
    density the Gaussian of sd sigma_k. The density by FFT on a grid of sigma_k / per_sd (a parent narrower than 20 steps
    as a Gaussian of its own mean and variance), tabulated from its 1e-4 to its 1 - 1e-4 quantile (quasiconvex_table).
    info: slip_sum_rows' info; rows_s: each of its subsections' cleaned row; c_eff: each strip row's scale. Returns dict(E0,
    IH, OFF, F, D, E, V: per strip, as slip_pdf_tables' tables)."""
    key = np.asarray(P['slip_pdf_key'])[rows_s]
    if (key < 0).any():
        raise ValueError('a subsection of the summed slip rates has no exact density')
    f = float(P['slip_pdf_f'])
    off_k = np.asarray(P['slip_pdf_off'], np.int64)
    y0_k, h_k = np.asarray(P['slip_pdf_y0'], float), np.asarray(P['slip_pdf_h'], float)
    g_all = np.asarray(P['slip_pdf_g'], float)
    par = np.asarray(info['parent'])
    Wc = np.asarray(info['W']) * np.asarray(info['proj'])[None, :]
    npar = int(par.max()) + 1
    pkey = np.full(npar, -1)
    pkey[par] = key                                          # each parent's density (its subsections share it)
    A = np.zeros((Wc.shape[0], npar))
    np.add.at(A.T, par, Wc.T)                                # a_kp
    mom = {}                                                 # each density's mean, variance and support (scaled, mm/yr)

    def dens(k):
        g = g_all[off_k[k]:off_k[k + 1]]
        y = (y0_k[k] + h_k[k] * np.arange(len(g))) * f
        p = np.exp(-0.5 * g)
        p /= p.sum() * h_k[k] * f
        if k not in mom:
            w = p / p.sum()
            mu = float(w @ y)
            mom[k] = (mu, float(w @ (y - mu) ** 2))
        return y, p
    E0, IH, OFF, F, D, E, V = [], [], [0], [], [], [], []
    T_k, sig_k = np.asarray(info['target'], float), np.asarray(info['sigma'], float)
    for k in range(Wc.shape[0]):
        ps = np.flatnonzero(A[k] != 0.0)
        h = sig_k[k] / per_sd
        lo_s, hi_s, mu_n, var_n, wide = 0.0, 0.0, 0.0, 0.0, []
        for p_ in ps:
            y, pd = dens(pkey[p_])
            a = A[k, p_]
            w_lo, w_hi = sorted((a * y[0], a * y[-1]))
            if (w_hi - w_lo) < 20 * h:                       # narrow: a Gaussian
                mu, var = mom[pkey[p_]]
                mu_n += a * mu
                var_n += a * a * var
            else:
                wide.append((a, y, pd, w_lo, w_hi))
                lo_s += w_lo
                hi_s += w_hi
        pad = 12.0 * np.sqrt(var_n) + 4 * h
        n = int(np.ceil((hi_s - lo_s + 2 * pad) / h)) + 2
        nf = 1 << int(np.ceil(np.log2(2 * n)))
        om = 2 * np.pi * np.fft.rfftfreq(nf, d=h)
        Phi = np.exp(-0.5 * var_n * om ** 2).astype(complex)  # the narrow parents (their means in start)
        for a, y, pd, w_lo, w_hi in wide:                    # each wide parent's density of a Y, from w_lo, on the grid
            wg = w_lo + h * np.arange(int(np.ceil((w_hi - w_lo) / h)) + 1)
            q = np.interp(wg / a, y, pd, left=0.0, right=0.0) / abs(a)
            q /= q.sum()
            Phi *= np.fft.rfft(q, nf)
        pk = np.fft.irfft(Phi, nf)                           # the sum's density, mass per step: the wide parents' from
        if var_n > 0:                                        # lo_s; the Gaussians centred at 0, so wrapped below it:
            m_ = int(round(pad / h))                         # rolled up by pad
            pk, s0 = np.roll(pk, m_)[:n], lo_s + mu_n - m_ * h
        else:
            pk, s0 = pk[:n], lo_s
        pk = np.maximum(pk, 0.0)
        s_grid = s0 + h * np.arange(n)
        pk /= pk.sum() * h
        cdf = np.cumsum(pk) * h
        i0, i1 = int(np.searchsorted(cdf, 1e-4)), int(np.searchsorted(cdf, 1.0 - 1e-4))
        i0, i1 = max(i0, 1), min(i1, n - 2)
        sel = slice(i0, i1 + 1)
        with np.errstate(divide='ignore'):
            g = -2.0 * np.log(pk)
        gp = np.gradient(g, h)
        gs, gps = g[sel], gp[sel]
        gmin = float(gs.min())
        gs = gs - gmin
        ce, kap = float(c_eff[k]), float((c_eff[k] * sig_k[k]) ** 2)
        Fk = kap * gs
        Dk = quasiconvex_table(Fk, kap * gps / ce, ce * h, f'cross-section {k}')
        E0.append(ce * (s_grid[i0] - T_k[k]))
        IH.append(1.0 / (ce * h))
        F.append(Fk)
        D.append(Dk)
        OFF.append(OFF[-1] + len(Fk))
        pos = pk > 1e-300 * pk.max()                         # the moments over the whole grid, not the table's range
        Ff = kap * (-2.0 * np.log(pk[pos]) - gmin)
        w = pk[pos] / pk[pos].sum()
        E.append(float(w @ Ff))
        V.append(float(w @ (Ff - E[-1]) ** 2))
    return dict(E0=np.array(E0), IH=np.array(IH), OFF=np.array(OFF, np.int64), F=np.concatenate(F), D=np.concatenate(D),
                E=np.array(E), V=np.array(V))


def slip_pdf_quantiles(P, rows, ps):
    """--slip-misfit exact: each slip-rate row's exact corrected density's quantiles ps, in mm/yr with the slip-rate
    factor in them (the fault's table from cleaning, slip_pdf_*, which spans its 1e-4 to 1 - 1e-4 quantiles); an array
    len(ps) x len(rows), NaN for a row without a density."""
    out = np.full((len(ps), len(rows)), np.nan)
    if P.get('slip_pdf_key') is None:
        return out
    key = np.asarray(P['slip_pdf_key'])[np.asarray(rows)]
    off, y0, h, g = np.asarray(P['slip_pdf_off'], np.int64), P['slip_pdf_y0'], P['slip_pdf_h'], P['slip_pdf_g']
    f = float(P['slip_pdf_f'])
    for k in np.unique(key[key >= 0]):
        gk = np.asarray(g[off[k]:off[k + 1]], float)
        y = y0[k] + h[k] * np.arange(len(gk))
        pd_ = np.exp(-0.5 * gk)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pd_[1:] + pd_[:-1]) * h[k])])
        cdf = 1e-4 + (1 - 2e-4) * cdf / cdf[-1]
        out[:, key == k] = (np.interp(ps, cdf, y) * f)[:, None]
    return out


def slip_pdf_modes(P, rows):
    """--slip-misfit exact: each slip-rate row's exact corrected density's mode, in mm/yr with the slip-rate factor in it
    (the smallest -2 ln p on its table's grid); NaN for a row without a density."""
    out = np.full(len(rows), np.nan)
    if P.get('slip_pdf_key') is None:
        return out
    key = np.asarray(P['slip_pdf_key'])[np.asarray(rows)]
    off, y0, h, g = np.asarray(P['slip_pdf_off'], np.int64), P['slip_pdf_y0'], P['slip_pdf_h'], P['slip_pdf_g']
    f = float(P['slip_pdf_f'])
    for k in np.unique(key[key >= 0]):
        out[key == k] = (y0[k] + h[k] * np.argmin(np.asarray(g[off[k]:off[k + 1]], float))) * f
    return out


def split_terms(P, rows, res, tabs=None):
    """Each residual's term in the misfit (on chi2's scale times sigma^2): the split normal's weight x res^2
    (split_weights), or, with tabs (slip_pdf_tables' tables, --slip-misfit exact), the row's tabulated exact misfit. rows:
    row indices; res: residuals of those rows, any leading shape."""
    out = split_weights(P, rows, res) * res * res
    if tabs is None:
        return out
    rows = np.asarray(rows)
    tt = tabs['t'][rows] if rows.max(initial=-1) < len(tabs['t']) else np.where(rows < len(tabs['t']),
                                                                                 tabs['t'][np.minimum(rows, len(tabs['t']) - 1)], -1)
    on = tt >= 0
    if not on.any():
        return out
    res_b = np.broadcast_to(res, np.broadcast_shapes(np.shape(res), rows.shape))
    v = hermite_eval(tabs, np.broadcast_to(np.where(on, tt, 0), res_b.shape), res_b)
    return np.where(np.broadcast_to(on, res_b.shape), v, out)


def split_weights(P, rows, res):
    """--cfm-sliprates: each residual's weight in the misfit, (sigma_ref / sigma_lo)^2 below its row's target and
    (sigma_ref / sigma_hi)^2 above (1 on rows without a split normal, and on problems cleaned without it). res: residuals
    (prediction - target) of rows `rows`, any leading shape."""
    if P.get('split_lo2') is None:
        return np.ones_like(res, dtype=np.float64)
    return np.where(res < 0, P['split_lo2'][rows], P['split_hi2'][rows])


MISFIT_MODES = {'linear': ('split', 'gaussian', 'gaussian'),            # the one MISFIT (until 2026-11-09; now the three's common
                                                                        # setting) -> the slip, MFD and paleo modes
                'log10': ('log10', 'log10', 'years'),                   # (gibbs.py --slip-misfit, --mfd-misfit,
                'half': ('split+log10', 'gaussian+log10', 'gaussian+years')}   # --paleo-misfit)


def misfit_log_weight(mode):
    """A data group's misfit mode -> b, the weight of its log half: each row scored (1 - b) x its linear misfit + b x its
    log misfit. 0: linear ('split', 'gaussian'); 1/2: half and half ('split+log10', 'gaussian+log10', 'gaussian+years',
    the geometric mean of the two densities); 1: log ('log10'; the paleo curves 'years', 'log'; MFD_GR's bin curves 'pdf')."""
    if mode in (None, 'split', 'gaussian', 'exact'):      # 'exact': the slip rates' exact densities, on the split path
        return 0.0
    return 0.5 if '+' in str(mode) else 1.0


GROUP_MISFIT_MODES = {'slip': {'linear': 'split', 'log10': 'log10', 'half': 'split+log10',      # the notebook's MISFIT_SLIP,
                               'exact': 'exact'},
                      'mfd': {'linear': 'gaussian', 'log10': 'log10', 'half': 'gaussian+log10'},   # MISFIT_MFD, MISFIT_PALEO ->
                      'paleo': {'rate': 'gaussian', 'years': 'years', 'half': 'gaussian+years'}}  # each group's mode (gibbs.py)


CFM_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'NZ_CFM_v1_0.csv')
FIGURE_AXES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def frozen_axes(P, spec='auto', out=None, name=None):
    """Fixed axes for the fit figures (2026-12-02, the user's request: the deck's H1/H2 axes as the go-tos): every figure a
    script then saves whose file name a frozen-axes file lists gets that file's limits, scales, ticks and colour limits on
    its panels (in order; sizes and positions are the script's own, so the settings table keeps its room). spec 'auto':
    data/figure_axes_*.json whose problem (rows, ruptures kept, rupture set size) matches P's; 'none': off; or a file.
    out, name: the script's --out and its default file name, so that a figure saved under another name (and the figures
    named after it, e.g. fig_slip_sections_ruptures_1.png) is matched by the default one's name.
    Returns the file used, or None. A figure whose panel count differs is left as drawn."""
    import glob
    import json
    if spec in (None, 'none'):
        return None
    sig = dict(rows=int(P['G'].shape[0]), ruptures=int(P['G'].shape[1]), raw_ruptures=int(P['raw_shape'][1]) if P.get('raw_shape') is not None else None)
    files = sorted(glob.glob(os.path.join(FIGURE_AXES_DIR, 'figure_axes_*.json'))) if spec == 'auto' else [spec]
    use = None
    for f_ in files:
        J = json.load(open(f_))
        if spec != 'auto' or J.get('problem') == sig:
            use = (f_, J)
            break
    if use is None:
        return None
    from matplotlib.figure import Figure
    if getattr(Figure.savefig, '_frozen', False):
        Figure.savefig = Figure.savefig._orig
    orig = Figure.savefig
    figs = use[1]['figures']

    def savefig(self, fname, *a, **k):
        n = os.path.basename(str(fname))
        if out and name:
            s0, s1 = os.path.splitext(os.path.basename(str(out)))[0], os.path.splitext(name)[0]
            if n.startswith(s0):
                n = s1 + n[len(s0):]
        r = figs.get(n)
        if r is not None and len(r['axes']) == len(self.axes):
            for ax, s in zip(self.axes, r['axes']):
                ax.set_xscale(s['xs'])
                ax.set_yscale(s['ys'])
                if s['xtl'] and any(s['xtl']):
                    ax.set_xticks(s['xt'], labels=s['xtl'])
                if s['ytl'] and any(s['ytl']):
                    ax.set_yticks(s['yt'], labels=s['ytl'])
                ax.set_xlim(*s['xl'])
                ax.set_ylim(*s['yl'])
                ms = [m for m in list(ax.collections) + list(ax.images) if hasattr(m, 'get_clim') and m.get_array() is not None]
                for m, cl in zip(ms, s['cl']):
                    m.set_clim(*cl)
        elif r is not None:
            print(f'frozen axes ({os.path.basename(use[0])}): {os.path.basename(str(fname))} has {len(self.axes)} panels, '
                  f'the file {len(r["axes"])}: drawn with its own axes')
        return orig(self, fname, *a, **k)
    savefig._frozen, savefig._orig = True, orig
    Figure.savefig = savefig
    print(f'frozen axes: {os.path.basename(use[0])} (the figures it lists drawn on its axes)')
    return use[0]
# the NZ Community Fault Model v1.0 as CSV (Name, SR_pref, SR_min, SR_max, ...; the user's conversion of NZ_CFM_v1_0.xlsx),
# kept in the repository since 2026-11-09 in place of the notebook's CFM_FILE: preliminaries.py --cfm-sliprates, timeframe_sliprates.py


def misfit_settings(cfg):
    """A run's misfit setting per data group, {'slip': ..., 'mfd': ..., 'paleo': ...}: 'linear', 'log10' or 'half' for the
    slip rates and the MFD bins, 'rate', 'years' or 'half' for the paleo rows (the notebook's MISFIT_SLIP, MISFIT_MFD,
    MISFIT_PALEO since 2026-11-09; one MISFIT for all three before): from its configuration's misfit_slip/... keys, or else
    from each group's recorded mode (its log weight b 0, 1/2 or 1); None for a group the configuration records neither for."""
    out = {}
    for g in ('slip', 'mfd', 'paleo'):
        v = cfg.get('misfit_' + g)
        if v is None and (cfg.get(g + '_misfit') is not None or cfg.get('misfit') in MISFIT_MODES):
            mode = cfg.get(g + '_misfit') or ('split' if g == 'slip' else 'gaussian')
            v = 'exact' if mode == 'exact' else {0.0: 'rate' if g == 'paleo' else 'linear', 0.5: 'half',
                                                 1.0: 'years' if g == 'paleo' else 'log10'}[misfit_log_weight(mode)]
        out[g] = v
    return out


def slip_log_sds(P, rows):
    """--slip-misfit split+log10 or log10: each slip-rate row's log10 sds below and above its target, from the row's own
    effective sd, as the MFD bins' (log_sds): s = log10(1 + sigma_eff / target), sigma_eff the split normal's sd on that
    side over the row's template weight t (--cfm-template-rho, --cfm-rate-links: sd / t, as the linear misfit has it), so
    the linear and log misfits share one sd; sigma_eff here is the whole propagated sd (the CFM's ranges, the multiplier,
    the slip-rate factor, the rounding, the correlations' weights). The section's k copies are not an uncertainty: each
    row's log misfit counts 1/k, as its linear one does. Returns (s_lo, s_hi, 1/k, t, s1_lo, s1_hi): s1 the sds at t = 1,
    for the fit check."""
    rows = np.asarray(rows)
    rs = np.asarray(P['row_scale'], float)[rows]
    t = np.asarray(P['template_scale'], float)[rows] if P.get('template_scale') is not None else np.ones(len(rows))
    L2 = np.asarray(P['split_lo2'], float)[rows] if P.get('split_lo2') is not None else np.ones(len(rows))
    H2 = np.asarray(P['split_hi2'], float)[rows] if P.get('split_hi2') is not None else np.ones(len(rows))
    D1 = np.asarray(P['d'], float)[rows] / (rs * float(P['sigma']))   # target / sigma_ref, each row's own
    lo1, hi1 = 1.0 / (D1 * np.sqrt(L2)), 1.0 / (D1 * np.sqrt(H2))     # sd / target, below and above
    return (np.log10(1.0 + lo1 / t), np.log10(1.0 + hi1 / t), (rs / t) ** 2, t, np.log10(1.0 + lo1), np.log10(1.0 + hi1))


def log_sds(P, rows, kind='slip'):
    """Each row's log10 sds below and above its target and its weights, as slip_log_sds returns them: 'slip', the slip-rate
    rows' (slip_log_sds); 'mfd', the MFD bins', s = log10(1 + sigma_j / R_j) on both sides (a bin's row is R_j / sigma_j,
    sigma_j its effective sd, MFD_UNCERTAINTY's included), each bin one measurement."""
    if kind == 'slip':
        return slip_log_sds(P, rows)
    rows = np.asarray(rows)
    s = np.log10(1.0 + float(P['sigma']) / np.asarray(P['d'], float)[rows])
    one = np.ones(len(rows))
    return s, s, one, one, s, s


def geo_rows(P, rows, y, b=0.5, kind='slip'):
    """A slip-rate or MFD row group's misfit, on chi2's scale, for each row (any leading shape of y, the rows' predictions
    as the problem gives them): (1 - b) x the linear misfit (with the split normal's weight on each side, where there is
    one) + b x the log10 Gaussian's, (1/k) (log10(y / d) / s)^2, s the row's log10 sd on the prediction's side (log_sds: its
    effective sd's, so both share one sd). b = 1/2: the geometric mean of the two densities; each section one measurement."""
    lin, lg = geo_parts(P, rows, y, kind)
    return (1.0 - b) * lin + b * lg


def geo_parts(P, rows, y, kind='slip'):
    """A slip-rate or MFD row group's two misfits, each on chi2's scale and unweighted, for each row: the linear misfit
    (the split normal's weight on each side, where there is one) and the log10 Gaussian's, (1/k) (log10(y / d) / s)^2
    (inf where y <= 0). geo_rows weighs them (1 - b) and b."""
    d = np.asarray(P['d'], float)[rows]
    r = np.asarray(y, float) - d
    lin = split_weights(P, rows, r) * r * r / float(P['sigma']) ** 2
    s_lo, s_hi, wk = log_sds(P, rows, kind)[:3]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = np.log10(np.maximum(np.asarray(y, float), 0.0) / d)
        lg = wk * (u / np.where(u < 0, s_lo, s_hi)) ** 2
    return lin, lg


def misfit_parts(lin, lg, b):
    """A row group's misfit split for the fit figures: lin and lg, each row's linear and log misfits (unweighted, on
    chi2's scale; lg inf where a prediction is 0), and b, the log part's weight (misfit_log_weight). Returns a dict: lin
    and log, their sums (log None if lg is None); total, the misfit as fitted, (1 - b) lin + b log (a part with weight 0 left out, so that an
    infinite log part does not reach a linear fit); b; nzero, the rows whose log misfit is infinite (predicted at 0); and
    log_rest, the log misfit over the other rows."""
    lin = np.asarray(lin, float)
    if lg is None:                                       # no log misfit to compare with (the paleo rows without their curves)
        return dict(lin=float(lin.sum()), log=None, total=float(lin.sum()), b=0.0, nzero=0, log_rest=None)
    lg = np.asarray(lg, float)
    fin = np.isfinite(lg)
    L, G = float(lin.sum()), float(lg.sum()) if fin.all() else np.inf
    total = (1.0 - b) * L if b < 1 else 0.0
    if b > 0:
        total += b * G
    return dict(lin=L, log=G, total=total, b=float(b), nzero=int((~fin).sum()), log_rest=float(lg[fin].sum()))


def misfit_text(mp, log_name='log10', fig=False):
    """misfit_parts' dict as one phrase: the misfit as fitted (in MISFIT's terms), then the linear and the log misfit each
    as if it were the whole misfit (unweighted), e.g. 'chi2 as fitted 2726.5 (half linear, half log10); linear alone 62.0,
    log10 alone 5391.1'. fig: the figures' form (χ², no decimals over 100). log_name: the log misfit's name ('years' for
    the paleo rows' curves)."""
    num = (lambda v: 'inf' if not np.isfinite(v) else f'{v:.0f}' if abs(v) >= 100 else f'{v:.1f}') if fig else \
          (lambda v: 'inf' if not np.isfinite(v) else f'{v:.1f}')
    chi = 'χ²' if fig else 'chi2'
    if mp['log'] is None:
        return f'{chi} {num(mp["total"])} (linear)'
    lg = num(mp['log'])
    if mp['nzero']:
        lg += (f' ({mp["nzero"]} row{"s" if mp["nzero"] > 1 else ""} predicted at 0; {num(mp["log_rest"])} over the rest)')
    b = mp['b']
    how = ('linear' if b <= 0 else log_name if b >= 1 else
           (f'½ linear, ½ {log_name}' if fig else f'half linear, half {log_name}') if b == 0.5 else
           f'{1 - b:g} linear, {b:g} {log_name}')
    return f'{chi} as fitted {num(mp["total"])} ({how}); linear alone {num(mp["lin"])}, {log_name} alone {lg}'


def slip_geo_rows(P, rows, y, b=0.5):
    """geo_rows for the slip-rate rows."""
    return geo_rows(P, rows, y, b, 'slip')


def geo_moments(P, rows, b=0.5, kind='slip', n=4001):
    """A slip-rate or MFD row group's share of the fit check: for each section (each bin), the mean and variance of its
    misfit, m = (1 - b) t^2 w (x - D)^2 + b (log10(x / D) / s)^2 (x and D the prediction and target in units of sigma_ref,
    w the split normal's weight on x's side, s the log10 sd there, t the template weight), with x drawn from the section's
    own curve at t = 1: the geometric mean, with weights 1 - b and b, of its linear density in x and its log10 density in
    log10 x, p(log10 x) ~ exp(-m1 / 2) x^(1 - b) (m1 at t = 1; b = 0 or 1: the Gaussian's own, a share of t^2 or 1 and a
    variance of 2 t^4 or 2, as cleaning counts them). Returns (sum of means, sum of variances, number of sections, sum of
    t^2, sum of t^4)."""
    rows = np.asarray(rows)
    sec = np.asarray(P['section'])[rows] if kind == 'slip' else np.full(len(rows), -1)
    rs = np.asarray(P['row_scale'], float)[rows] if kind == 'slip' else np.ones(len(rows))
    d = np.asarray(P['d'], float)[rows]
    s_lo, s_hi, _, tsc, s1_lo, s1_hi = log_sds(P, rows, kind)
    L2 = np.asarray(P['split_lo2'], float)[rows] if kind == 'slip' and P.get('split_lo2') is not None else np.ones(len(rows))
    H2 = np.asarray(P['split_hi2'], float)[rows] if kind == 'slip' and P.get('split_hi2') is not None else np.ones(len(rows))
    key = np.where(sec >= 0, sec, -1 - np.arange(len(rows)))       # a row outside any section is its own
    _, first = np.unique(key, return_index=True)
    E = V = t2 = t4 = 0.0
    for i in first:
        D, t = d[i] / (rs[i] * float(P['sigma'])), tsc[i]
        um = min(4.0, 12.0 * max(s1_lo[i], s1_hi[i]))              # log10(x / D), to 12 of the wider side's sds
        u = np.linspace(-um, um, n)
        x = D * 10.0 ** u
        e = x - D
        lo = e < 0
        q = np.where(lo, L2[i], H2[i]) * e * e
        m1 = (1.0 - b) * q + b * (u / np.where(lo, s1_lo[i], s1_hi[i])) ** 2
        m = (1.0 - b) * t * t * q + b * (u / np.where(lo, s_lo[i], s_hi[i])) ** 2
        w = np.exp(-0.5 * (m1 - m1.min()) + (1.0 - b) * np.log(x / D))   # on a grid in u = log10 x
        w /= w.sum()
        Em = float(w @ m)
        E += Em
        V += float(w @ (m - Em) ** 2)
        t2 += t * t
        t4 += t ** 4
    return E, V, len(first), t2, t4


def slip_geo_moments(P, rows, b=0.5, n=4001):
    """geo_moments for the slip-rate rows."""
    return geo_moments(P, rows, b, 'slip', n)


def slip_sections(G, d, rows, keep_rows=None, spec='auto', rtol=1e-9, parents=None):
    """Group the slip-rate rows `rows` (cleaned indices, in order) into fault sections, each one measurement.

    'auto': consecutive rows belong to one section when they are copies of one slip rate: identical targets, and
            identical coefficients for every rupture both rows contain (the same uncertainty, with the same slip on both
            subsections). A row unlike its neighbours is a section of its own (k = 1), so slip rates that vary from
            subsection to subsection (a geodetic model, say) are left as they are. With parents (each row's parent fault,
            aligned with rows), a section never spans two parent faults: sqrt(k) counts the copies of one fault's slip
            rate on its own subsections, and a rate passed from one fault to another is the CFM's correlation's business
            (preliminaries.py --cfm-template-rho, --cfm-rate-links).
    'none': the same detection, for reporting only; every row stays its own measurement (the inputs as given).
    a path: a file of 'original_row section' lines (whitespace or comma separated; '#' starts a comment), one for every
            slip-rate row, e.g. from the rupture set's subsection-to-section mapping.
    Returns (section index of each row, number of rows k in its section, notes): with 'auto' or a file, the caller
    divides each row by sqrt(k), so that each section's measurement counts once."""
    Gr = sp.csr_matrix(G)
    rows = np.asarray(rows)
    orig = np.asarray(keep_rows)[rows] if keep_rows is not None else rows
    notes = []
    if spec in ('auto', 'none'):
        sec = np.zeros(len(rows), np.int64)
        unverified = 0
        for t in range(1, len(rows)):
            a, b = rows[t - 1], rows[t]
            same = abs(d[a] - d[b]) <= rtol * max(abs(d[a]), abs(d[b]), 1e-300)
            if same and parents is not None and parents[t - 1] != parents[t]:
                same = False                               # copies, but on two parent faults
            if same:
                ia, va = Gr.indices[Gr.indptr[a]:Gr.indptr[a + 1]], Gr.data[Gr.indptr[a]:Gr.indptr[a + 1]]
                ib, vb = Gr.indices[Gr.indptr[b]:Gr.indptr[b + 1]], Gr.data[Gr.indptr[b]:Gr.indptr[b + 1]]
                _, xa, xb = np.intersect1d(ia, ib, assume_unique=True, return_indices=True)
                if len(xa) == 0:
                    same, unverified = False, unverified + 1
                else:
                    same = bool(np.all(np.abs(va[xa] - vb[xb]) <= rtol * np.maximum(np.abs(va[xa]), np.abs(vb[xb]))))
            sec[t] = sec[t - 1] + (0 if same else 1)
        if unverified:
            notes.append(f'{unverified} pairs of neighbouring rows with identical targets share no rupture, so they could not be '
                         'confirmed as copies and count separately')
    else:
        lab = {}
        for ln, line in enumerate(open(spec), 1):
            line = line.split('#')[0].replace(',', ' ').split()
            if not line:
                continue
            if len(line) < 2:
                raise ValueError(f'{spec}, line {ln}: expected "original_row section"')
            try:
                r = int(line[0])
            except ValueError:
                if not lab:
                    continue                               # a header line
                raise ValueError(f'{spec}, line {ln}: {line[0]!r} is not a row number')
            lab[r] = line[1]
        missing = [int(o) for o in orig if int(o) not in lab]
        extra = sorted(set(lab) - set(int(o) for o in orig))
        if missing:
            raise ValueError(f'{spec} gives no section for {len(missing)} slip-rate rows, e.g. original rows {missing[:5]}')
        if extra:
            raise ValueError(f'{spec} lists {len(extra)} rows that are not slip-rate rows, e.g. original rows {extra[:5]}')
        first = {}                                         # sections numbered in order of their first row
        sec = np.array([first.setdefault(lab[int(o)], len(first)) for o in orig], np.int64)
        mixed = [s for s in np.unique(sec) if np.ptp(d[rows[sec == s]]) > rtol * np.abs(d[rows[sec == s]]).max()]
        if mixed:
            notes.append(f'{len(mixed)} sections in {spec} hold rows with different targets; they still count as one '
                         'measurement each, as the file says')
    k = np.bincount(sec)[sec]
    return sec, k, notes


def chi2_expectation(k, w, n_other, const=0.0):
    """Mean and sd of the chi-squared of a model that matches the truth, if the uncertainties are right: per section, its
    k rows share one measurement error and each carries weight w (rows divided by 1/w), so the section contributes
    k w^2 eps^2 (eps ~ N(0, 1)); every other row carrying data contributes eps^2; all-zero rows kept add a constant.
    Assumes each section's slip rate is uniform along it. k and w are per section."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    m = k * w ** 2
    return float(m.sum() + n_other + const), float(np.sqrt(2 * np.sum(m ** 2) + 2 * n_other))


# --------------------------------------------------------------------------- row blocks: measurements
def block_measurements(P):
    """Each row block's share of the fit check: per block that holds data (all-zero rows left out), its rows and the
    mean and sd of the chi-squared a model matching the truth would have there if the uncertainties are right. A
    slip-rate section's k rows share one error: divided by sqrt(k) they count as one measurement in all, and with
    slip_sections 'none' each row counts once (their shared error widens the spread). The means add up to the fit
    check, chi2_expect, less any constant from all-zero rows kept; in the default they count independent measurements.
    Each magnitude bin counts once, whatever its uncertainty (MFD_UNCERTAINTY changes how much the bins weigh, not
    how many residuals they have)."""
    Gr = sp.csr_matrix(P['G'])
    nonempty = np.diff(Gr.indptr) > 0
    sec, weigh = np.asarray(P['section']), P['slip_sections'] != 'none'
    out = []
    for b, name in enumerate(P['block_names']):
        rows = np.flatnonzero((np.asarray(P['block']) == b) & nonempty)
        if not len(rows):
            continue
        s = sec[rows]
        k = np.bincount(s[s >= 0]) if (s >= 0).any() else np.zeros(0, int)
        k = k[k > 0].astype(float)
        kw2 = np.ones(len(k)) if weigh else k               # k w^2 per section: 1 when its rows are divided by sqrt(k)
        if P.get('template_scale') is not None and (s >= 0).any():   # --cfm-template-rho: each section's template weight^2
            ts = np.asarray(P['template_scale'])[rows]
            tw = np.bincount(s[s >= 0], weights=ts[s >= 0]) / np.maximum(np.bincount(s[s >= 0]), 1)
            kw2 = kw2 * (tw[np.bincount(s[s >= 0]) > 0]) ** 2
        n1 = int(np.sum(s < 0))                             # rows outside sections: one measurement each
        out.append(dict(name=name, index=b, rows=rows, expect=float(kw2.sum() + n1),
                        sd=float(np.sqrt(2 * np.sum(kw2 ** 2) + 2 * n1))))
    return out


def block_labels(names, slip_block='S', bins_block='MFD'):
    """Readable names for the row blocks: the slip-rate rows, the magnitude bins, and, when exactly one other block
    holds data (the NZSHM22 inputs' paleoseismic rows), 'paleo'; any further blocks keep their names."""
    rest = [n for n in names if n not in (slip_block, bins_block, 'empty')]
    lab = {slip_block: 'slip rates', bins_block: 'MFD bins'}
    if len(rest) == 1:
        lab[rest[0]] = 'paleo'
    return {n: lab.get(n, n) for n in names}


# --------------------------------------------------------------------------- magnitude bins and their uncertainty
MFD_UNCERTAINTY_OPTIONS = ('as-given', 'two-measurements')


def magnitude_bins(P, block='MFD', lowest=6.8, width=0.1):
    """The magnitude-bin rows (indices into the cleaned problem's rows) in original order, their targets R_j, their
    original row numbers and the lower magnitude edge of each bin. A rupture's magnitude is known only to its bin: the
    bin rows are taken as consecutive bins of `width` in their original row order, the lowest one left after cleaning
    being `lowest` (6.80-6.90 for the NZSHM22 inputs, whose lower bins hold only the penalised ruptures); a bin that
    cleaning removed leaves a gap."""
    R, rows = bin_targets(P, block)                  # raises unless the rows are plain sums over a partition of ruptures
    if P.get('bins_lowest') is not None:             # the lowest bin left after cleaning, as cleaning recorded it (since
        lowest = float(P['bins_lowest'])             # 2026-11-26, MMIN: above 6.8 the lower bins drop out), not `lowest`
    orig = np.asarray(P['keep_rows'])[rows]
    o = np.argsort(orig, kind='stable')
    rows, R, orig = rows[o], R[o], orig[o]
    return rows, R, orig, lowest + width * (orig - orig[0])


def check_bin_magnitudes(P, rupture_dir, block='MFD', lowest=6.8, width=0.1, tol=1e-6):
    """Every rupture of each magnitude-bin row against that bin's edges (magnitude_bins: lowest, width), from the rupture
    set's properties.csv (rupture_magnitudes): a check that --lowest-bin and --bin-width describe this rupture set's bins
    (added 2026-11-16; 211k and 630k: every rupture inside). Raises ValueError naming the first bin with ruptures outside
    its edges (beyond tol); returns a one-line description otherwise."""
    import scipy.sparse as sp_
    rows, R, orig, lo = magnitude_bins(P, block, lowest, width)
    mag_all = rupture_magnitudes(rupture_dir)
    cols = np.asarray(P['keep_cols'])
    if cols.max() >= len(mag_all):
        raise ValueError(f'{rupture_dir}: properties.csv has {len(mag_all)} ruptures, fewer than the problem\'s columns '
                         f'({cols.max() + 1})')
    mag = mag_all[cols]
    Gb = sp_.csr_matrix(P['G'])[rows]
    for k in range(len(rows)):
        m = mag[Gb.indices[Gb.indptr[k]:Gb.indptr[k + 1]]]
        if np.isnan(m).any():
            raise ValueError(f'{rupture_dir}: properties.csv gives no magnitude for some ruptures of the bin '
                             f'{lo[k]:.2f}-{lo[k] + width:.2f}')
        out = (m < lo[k] - tol) | (m > lo[k] + width + tol)
        if out.any():
            raise ValueError(f'the bin row taken as {lo[k]:.2f}-{lo[k] + width:.2f} (original row {orig[k]}) holds {int(out.sum())} '
                             f'of its {len(m)} ruptures outside it (M{m.min():.3f}-{m.max():.3f} in the rupture set\'s '
                             'properties.csv): --lowest-bin or --bin-width does not describe these bins')
    return (f'every rupture of the {len(rows)} bins ({lo[0]:.2f}-{lo[-1] + width:.2f}) inside its bin\'s edges by the '
            f'rupture set\'s magnitudes (M{mag.min():.3f}-{mag.max():.3f})')


def gr_curves(P, rows, b, level):
    """MFD_GR_TAU: each draw's G-R curve over the bins, in rate per year: R_j exp(L + shape_j(b)), R_j each bin's target
    (bin_targets), shape_j the bin's G-R shape over b (mfd_gr_shape, saved by cleaning) and L = level - ln m_mid (level
    = ln(s m), as gibbs.py records it; m_mid RECONSIDER_MAGUNCERT's middle value, 1 without). rows: the bin rows in
    magnitude order; b, level: arrays of draws. Returns (draws, bins)."""
    import mfd_gr as mg
    kn = mg.parse_knobs(P['mfd_gr'])
    m_c = 1.0 if kn.get('m') is None else float(kn['m'][1])
    G = P['G'].tocsr()
    R = np.array([P['d'][j] / G.data[G.indptr[j]] for j in rows])
    bg, sh = np.asarray(P['mfd_gr_bgrid'], float), np.asarray(P['mfd_gr_shape'], float)[rows]
    b, level = np.atleast_1d(np.asarray(b, float)), np.atleast_1d(np.asarray(level, float))
    shb = np.array([np.interp(b, bg, r_) for r_ in sh]).T if len(bg) > 1 else np.tile(sh[:, 0], (len(b), 1))
    return R[None, :] * np.exp((level - np.log(m_c))[:, None] + shb)


def mfd_summary(P, block='MFD', lowest=6.8, width=0.1, n_l=4001):
    """MFD_GR (since 2026-11-27, the user's choice; "reading 2"): the MFD scored by the model's own b and N5, not bin by
    bin. For a G-R family the maximum-likelihood b and level depend on the bins' rates y_j only through two sums (Aki's
    estimator: the count and the mean magnitude), so the model's MFD is summarized by T0 = sum_j y_j (the rate of M >= the
    lowest bin) and T1 = sum_j (M_j - Mbar) y_j (M_j the bin centres, Mbar the targets' mean magnitude), and scored against
    the distribution of (T0, T1) that the catalogue's (b, N5, N scaling) uncertainty gives through NZSHM22's partitioning:
    each draw's bins R_j exp(L + shape_j(b)) (gr_curves: b under its split normal, the level L = ln(s m / m_mid) under
    mfd_gr.level_logpdf), the two sums' mean mu and covariance S computed exactly (they factor: e^L times b's part), and
    the misfit the Gaussian (T - mu)' S^-1 (T - mu), 2 on average if the model's MFD is a catalogue draw. The bins' shape
    is otherwise free. rows: the bin rows in magnitude order. Returns dict(rows, M, R, Mbar, C (2 x bins: T = C y), mu,
    cov, W (W cov W' = I), B = W C and d = W mu (the two Gaussian rows over the bins' rates), and what bn() needs)."""
    import mfd_gr as mg
    rows, R, orig, lo = magnitude_bins(P, block, lowest, width)
    if P.get('mfd_gr') is None or P.get('mfd_gr_shape') is None:
        raise ValueError('the MFD summary needs a problem cleaned with MFD_GR (preliminaries.py --mfd-gr)')
    M = np.asarray(lo, float) + width / 2
    R = np.asarray(R, float)
    Mbar = float((R * M).sum() / R.sum())
    C = np.vstack([np.ones(len(R)), M - Mbar])
    kn = mg.parse_knobs(P['mfd_gr'])
    bg = np.asarray(P['mfd_gr_bgrid'], float)
    sh = np.nan_to_num(np.asarray(P['mfd_gr_shape'], float)[rows], nan=-np.inf)   # bins x b grid
    curve = R[:, None] * np.exp(sh)                      # each bin's rate at each b, at the level of the targets (L = 0)
    tau = C @ curve                                      # T at L = 0, for each b: 2 x grid
    if len(bg) > 1:
        wb = np.exp(mg.b_logpdf(kn, bg) - mg.b_logpdf(kn, bg).max()) * np.gradient(bg)
        wb /= wb.sum()
    else:
        wb = np.ones(1)
    lpv, v_lo, v_hi, m_c = mg.level_logpdf(kn)
    v = np.linspace(v_lo, v_hi, n_l)
    pv = np.exp(lpv(v) - np.max(lpv(v))) * np.gradient(v)
    pv /= pv.sum()
    L = v - np.log(m_c)
    e1, e2 = float(pv @ np.exp(L)), float(pv @ np.exp(2 * L))
    mu = e1 * (tau @ wb)
    cov = e2 * ((tau * wb) @ tau.T) - np.outer(mu, mu)
    W = np.linalg.inv(np.linalg.cholesky(cov))
    n5 = mg.n_of_b(kn, bg)
    return dict(rows=rows, M=M, R=R, Mbar=Mbar, C=C, mu=mu, cov=cov, W=W, B=W @ C, d=W @ mu, bgrid=bg, tau=tau, n5=n5,
                m_c=m_c, knobs=kn)


def mfd_summary_bn(S, T):
    """The b and N(M>=5) a G-R MFD through NZSHM22's partitioning would need to give the sums T (..., 2) of mfd_summary:
    b from T1 / T0 (on b's grid, where the ratio is monotonic), then the level from T0; N5 = s m N(b) = m_mid e^L N(b).
    NaN outside the grid's range. Returns (b, n5), each T's leading shape."""
    T = np.asarray(T, float)
    r = S['tau'][1] / S['tau'][0]
    o = np.argsort(r)
    rr = T[..., 1] / T[..., 0]
    b = np.interp(rr, r[o], S['bgrid'][o], left=np.nan, right=np.nan)
    t0 = np.interp(b, S['bgrid'], S['tau'][0])
    n5 = S['m_c'] * (T[..., 0] / t0) * np.interp(b, S['bgrid'], S['n5'])
    return b, n5


def gr_tau(z):
    """MFD_GR_TAU as a run recorded it (an npz, or a dict): dict(tau, step, mean, per), the tolerance as given, per step
    and for the mean level, in decades, and its units ('unit': per sqrt(unit M), since 2026-11-26; 'step': before, when
    step = mean = tau). None without it."""
    if 'mfd_gr_tau' not in getattr(z, 'files', z):
        return None
    t = float(z['mfd_gr_tau'])
    if 'mfd_gr_tau_step' in getattr(z, 'files', z):
        return dict(tau=t, step=float(z['mfd_gr_tau_step']), mean=float(z['mfd_gr_tau_mean']), per=str(z['mfd_gr_tau_per']))
    return dict(tau=t, step=t, mean=t, per='step')


def gr_tau_label(td):
    """MFD_GR_TAU's value with its units, for figures and reports."""
    return f"{td['tau']:g} decades per sqrt(unit M)" if td['per'] == 'unit' else f"{td['tau']:g} decades a step"


def gr_joint_misfit(P, rows, y, b, level, tau_dec, tau_mean=None):
    """MFD_GR_TAU: S, the bins' misfit about each draw's G-R curve as gibbs.py scores it (mjoint_value, without
    DATATYPES_EQUAL's weight): rho = ln y_j - ln curve_j(b, level) (y each bin row's prediction in its row's units, as the
    problem gives them), S = sum_p (rho_a+1 - rho_a)^2 / tau_s^2 + (mean rho)^2 / tau_m^2, tau_s = tau_dec ln 10 (the
    tolerance a step), tau_m = tau_mean ln 10 (the mean level's; tau_dec if None). tau_dec may be gr_tau's dict. y:
    (..., bins); b, level: broadcast against y's leading shape. Contiguous bins assumed, as gibbs.py requires."""
    if isinstance(tau_dec, dict):
        tau_dec, tau_mean = tau_dec['step'], tau_dec['mean']
    G = P['G'].tocsr()
    coef = np.array([G.data[G.indptr[j]] for j in rows])
    y = np.asarray(y, float)
    lead = y.shape[:-1]
    cur = gr_curves(P, rows, np.broadcast_to(b, lead).ravel(), np.broadcast_to(level, lead).ravel()).reshape(lead + (len(rows),))
    with np.errstate(divide='ignore', invalid='ignore'):
        rho = np.log(y / coef) - np.log(cur)            # a bin row's prediction over its coefficient: the bin's total rate
    tau = float(tau_dec) * np.log(10.0)
    tau_m = float(tau_dec if tau_mean is None else tau_mean) * np.log(10.0)
    return np.sum(np.diff(rho, axis=-1) ** 2, axis=-1) / tau ** 2 + rho.mean(-1) ** 2 / tau_m ** 2


def gr_run_draws(folder):
    """MFD_GR_TAU: the post-burn draws of the G-R curve's b and level (ln(s m)) over a result set's runs (the *_rep*.npz
    beside the rate vectors that recorded them), as flat arrays, and the run's tau (gr_tau's dict); (None, None, None)
    without."""
    import glob as _glob
    bs, ls, tau = [], [], None
    for f in sorted(_glob.glob(os.path.join(folder, '*_rep*.npz'))):
        if f.endswith('_stream.npz'):
            continue
        with np.load(f) as z:
            if 'mfd_gr_b' not in z.files:
                continue
            nb = int(z['burn']) // int(z['thin'])
            bs.append(z['mfd_gr_b'][:, nb:].ravel())
            ls.append(z['mfd_gr_level'][:, nb:].ravel())
            tau = gr_tau(z) or tau
    return (np.concatenate(bs), np.concatenate(ls), tau) if bs else (None, None, None)


def mfd_monotonic(P, block='MFD', lowest=6.8, width=0.1, mode='overall', rise_sd=1.0):
    """--mfd-monotonic's constraints (gibbs.py, best_fit_as_fitted.py, dispersed_starts.py: all the same ones), in one of
    two forms or both (2026-12-01, the user's MFD_MONO_OVERALL and MFD_MONO_RUPTURES):
      'overall' (MFD_MONO_OVERALL; MFD_MONOTONIC from 2026-11-30): the whole MFD each model implies is kept
          non-increasing, a bin's whole rate being the model's total in it plus the MFD's fixed parts there, the off-fault
          and sub-seismogenic rates of NZSHM22's partition at the bins' central N5 and b (cleaning's mfd_fixed, per 0.1
          bin). For every pair of neighbouring 0.1 bins from the one below the lowest model bin up to the highest,
          total_j + f_j >= total_{j+1} + f_{j+1}, i.e. total_j - total_{j+1} + (f_j - f_{j+1}) >= 0, a bin with no model
          rate (below the lowest, or emptied by cleaning) counting 0. So a model bin may exceed its lower neighbour by the
          drop in the fixed parts between them, and the lowest bin is capped by the fixed parts' drop from the bin below it
          (the user's choice). Constraints with no model bin, or only a lower one and a drop of 0 or more, always hold and
          are left out.
      'ruptures' (MFD_MONO_RUPTURES; MFD_MONOTONIC before 2026-11-30): the model's own bins (the rupture MFD) kept
          non-increasing, the fixed parts left out: wherever a bin's target is not above its lower neighbour's, the upper
          bin's total at most the lower's (rho = 1); where the target rises, at most rho times it, rho the ratio at the
          lower bin's target of the target difference plus rise_sd sd of it (1 sd since 2026-12-01, the user's choice, for
          defensibility; 0.89 before; from the two bins' uncertainties; rise_sd < 0: such pairs left free); a bin cleaning
          removed breaks the pair.
      'both': the two sets together.
    Returns dict(rows, R, orig, lo (as magnitude_bins), members (each bin's ruptures), sig (each bin's uncertainty), mode,
    cons: [(k, k1, allow, m_lo, m_hi, rho)] with k, k1 the lower and upper bins' positions in rows (-1: none), so that
    rho total_k - total_k1 + allow >= 0 (total_-1 = 0; allow per year, 0 for 'ruptures'; rho 1 for 'overall'), or None
    for 'overall' or 'both' without the fixed parts (a problem cleaned before 2026-11-30); n_overall: how many of cons, at
    the start, are the whole MFD's; fixed_n5, fixed_b)."""
    import scipy.sparse as sp_
    mode = {True: 'overall', 'whole': 'overall'}.get(mode, mode)
    if mode not in ('overall', 'ruptures', 'both'):
        raise ValueError(f'MFD_MONOTONIC mode {mode!r}: use overall, ruptures or both')
    mrows, Rm, origm, mlo = magnitude_bins(P, block, lowest, width)
    Gb = sp_.csr_matrix(P['G'])[mrows]
    members = [Gb.indices[Gb.indptr[k]:Gb.indptr[k + 1]] for k in range(len(mrows))]
    sig_b = Rm / (P['d'][mrows] / P['row_scale'][mrows])    # each bin's uncertainty, as cleaning left it
    out = dict(rows=mrows, R=Rm, orig=origm, lo=mlo, members=members, sig=sig_b, mode=mode, cons=[],
               fixed_n5=P.get('mfd_fixed_n5'), fixed_b=P.get('mfd_fixed_b'))
    if mode in ('overall', 'both'):
        if P.get('mfd_fixed') is None:                   # no fixed parts saved (a problem cleaned before 2026-11-30, or not
            out['cons'] = None                           # from a rupture set): callers needing the constraints refuse
            return out
        xf, ff = np.asarray(P['mfd_fixed_x'], float), np.asarray(P['mfd_fixed'], float)
        gi = lambda m_: int(np.argmin(np.abs(xf - m_)))
        pos = {gi(l_ + width / 2): k for k, l_ in enumerate(mlo)}   # grid bin -> position in rows
        if any(abs(xf[g_] - (mlo[k] + width / 2)) > 1e-6 for g_, k in pos.items()):
            raise ValueError('MFD_MONOTONIC: the bins are not the fixed parts\' 0.1 bins')
        for g_ in range(min(pos) - 1, max(pos)):
            k, k1 = pos.get(g_, -1), pos.get(g_ + 1, -1)
            allow = float(ff[g_] - ff[g_ + 1])
            if k1 < 0 and (k < 0 or allow >= 0):
                continue                                   # holds whatever the rates
            out['cons'].append((k, k1, allow, float(xf[g_]), float(xf[g_ + 1]), 1.0))
    out['n_overall'] = len(out['cons'])                  # the whole MFD's constraints come first
    if mode in ('ruptures', 'both'):
        for k in range(len(mrows) - 1):
            k1 = k + 1
            if origm[k1] != origm[k] + 1:
                continue                                   # a bin cleaning removed breaks the pair
            if Rm[k1] <= Rm[k]:
                rho = 1.0
            elif rise_sd >= 0:
                rho = float((Rm[k] + (Rm[k1] - Rm[k]) + rise_sd * np.hypot(sig_b[k], sig_b[k1])) / Rm[k])
            else:
                continue
            out['cons'].append((k, k1, 0.0, float(mlo[k] + width / 2), float(mlo[k1] + width / 2), rho))
    return out


def mfd_monotonic_ok(MM, x, rtol=1e-9):
    """Whether rates x keep every --mfd-monotonic constraint (mfd_monotonic), and the bin totals."""
    tot = np.array([x[m].sum() for m in MM['members']])
    t_ = lambda k: tot[k] if k >= 0 else 0.0
    return all(r_ * t_(k) - t_(k1) + a >= -rtol * max(t_(k), t_(k1), abs(a), 1e-300) for k, k1, a, _, _, r_ in MM['cons']), tot


def mfd_monotonic_repair(MM, x, shrink=1e-9):
    """Rates x scaled, bin by bin, until they keep every --mfd-monotonic constraint: each offending upper bin scaled down
    to the most its lower neighbour (and, for the whole MFD, the fixed parts) allow (a start's repair). Returns the
    number of scalings."""
    n_fix = 0
    for _ in range(8 * len(MM['cons']) + 4):
        tot = np.array([x[m].sum() for m in MM['members']])
        t_ = lambda k: tot[k] if k >= 0 else 0.0
        bad = [(k, k1, a, r_) for k, k1, a, _, _, r_ in MM['cons'] if k1 >= 0 and r_ * t_(k) - t_(k1) + a < 0]
        if not bad:
            break
        k, k1, a, r_ = bad[0]
        cap = max(r_ * t_(k) + a, 0.0)
        x[MM['members'][k1]] *= (cap / tot[k1]) * (1 - shrink) if tot[k1] > 0 else 0.0
        n_fix += 1
    return n_fix


def mfd_implied(R, rel, lo, width):
    """What the bin rows alone say about the MFD as a whole, if each bin's total is a measurement with relative
    uncertainty rel (independent): the relative sd of the bins' total rate, and the sd of their slope in log10 rate
    per unit magnitude (a b-value; weighted least squares on the bin centres; None for fewer than 3 bins)."""
    R, rel, lo = (np.asarray(v, float) for v in (R, rel, lo))
    total = float(np.sqrt(np.sum((rel * R) ** 2)) / R.sum())
    if len(R) < 3:
        return total, None
    w = (np.log(10.0) / rel) ** 2                    # weights of log10 R_j
    x = lo + width / 2
    xb = np.sum(w * x) / w.sum()
    return total, float(1.0 / np.sqrt(np.sum(w * (x - xb) ** 2)))


def mfd_uncertainty(P, spec='as-given', block='MFD', lowest=6.8, width=0.1, reference=7.0):
    """The magnitude-bin rows' uncertainties, recomputed (preliminaries.py --mfd-uncertainty; MFD_UNCERTAINTY in the
    notebook). Each bin row is its constraint divided by the bin's uncertainty sigma_j (coefficient 1/sigma_j for each
    of its ruptures, target R_j/sigma_j), so d_j is one over the bin's relative uncertainty, and multiplying the bin's
    uncertainty by c divides its row by c, leaving R_j unchanged. Every bin gets the same c, so the bin-to-bin shape
    the inputs give (set where they are built: in the NZSHM22 inputs, relative uncertainties growing as R_j^-0.25) is
    kept, and only the overall level changes:
      'as-given' (the default): the inputs' uncertainties, each bin counted as its own measurement (c = 1);
      'two-measurements': the bins are a projection of two measurements, the rate of M>=5 earthquakes and the b-value,
          so together they should carry the information of two measurements, not one per bin: c = sqrt(B / 2) for B
          bins (3 for 18), as a slip-rate section's k copies are divided by sqrt(k) to count once (with the inputs'
          uncertainties as each bin's own, the bins' total information then matches two measurements');
      a number u: the relative uncertainty (one sd) of the bin from `reference` (M7.0-7.1, where the NZSHM22 inputs
          put their design value, 0.1), the other bins keeping the inputs' shape: c = u / that bin's in the inputs.
    Magnitudes as magnitude_bins gives them. P must hold the bin rows as the inputs give them. Returns a dict: c
    (scale), the bin rows in magnitude order (rows, orig, lo, R), relative uncertainties before and after (rel_in,
    rel_out), the reference bin's position (ref; None if the bins have none), the power p of the inputs' shape,
    rel_in ~ R^-p, with the sd of that fit's residuals (None for fewer than 3 bins), and what the bin rows alone say
    about the MFD as a whole before and after (mfd_implied: total_in/out, slope_in/out)."""
    rows, R, orig, lo = magnitude_bins(P, block, lowest, width)
    dj = np.asarray(P['d'], float)[rows]
    if not np.all(dj > 0):
        raise ValueError(f'{int(np.sum(dj <= 0))} magnitude bins have a target that is not positive; their relative '
                         'uncertainty is undefined')
    rel_in = 1.0 / dj
    B = len(rows)
    hit = np.flatnonzero(np.abs(lo - reference) <= 1e-6 * max(width, 1e-12))
    ref = int(hit[0]) if hit.size else None
    s = str(spec).strip().lower()
    if s == 'two-measurements':
        c = float(np.sqrt(max(B, 2) / 2.0))
    elif s == 'as-given':
        c = 1.0
    else:
        try:
            u = float(s)
        except ValueError:
            raise ValueError(f"{spec!r}: use 'two-measurements', 'as-given' or a number, the relative uncertainty (one "
                             f'sd) of the M{reference:.2f}-{reference + width:.2f} bin') from None
        if not (np.isfinite(u) and 0 < u <= 2):
            raise ValueError(f'{spec!r}: a relative uncertainty must be above 0 and at most 2 (a fraction: 0.3 for 30%)')
        if ref is None:
            raise ValueError(f'{spec!r} sets the M{reference:.2f}-{reference + width:.2f} bin\'s uncertainty, but the bins '
                             f'run from {lo[0]:.2f} to {lo[-1] + width:.2f} in steps of {width:g} with no bin there (check '
                             '--lowest-bin and --bin-width)')
        c = float(u / rel_in[ref])
    if B >= 3 and np.ptp(np.log(R)) > 0:
        f = np.polyfit(np.log(R), np.log(rel_in), 1)
        power, resid = float(-f[0]), float(np.std(np.log(rel_in) - np.polyval(f, np.log(R))))
    else:
        power, resid = None, None
    t_in, b_in = mfd_implied(R, rel_in, lo, width)
    return dict(scale=c, rows=rows, orig=orig, lo=lo, R=R, rel_in=rel_in, rel_out=c * rel_in, ref=ref, power=power,
                power_resid=resid, total_in=t_in, total_out=c * t_in, slope_in=b_in,
                slope_out=None if b_in is None else c * b_in, bins=B)


def scale_rows(G, d, row_scale, rows, factor):
    """Multiply the rows `rows` of G and d, and their row_scale, by `factor` (dividing a row by c multiplies its
    uncertainty by c). Returns new G (CSC), d and row_scale; the other rows are unchanged."""
    f = np.ones(G.shape[0])
    f[np.asarray(rows)] = factor
    return sp.csc_matrix(sp.diags(f) @ G), np.asarray(d, float) * f, np.asarray(row_scale, float) * f


def to_original(vec, P, fill=0.0):
    """Place a vector over the cleaned problem's ruptures at their original column positions (the columns of the raw
    matrix); ruptures removed by cleaning (the penalised ones) get `fill`."""
    if P.get('raw_shape') is not None:
        n_raw = P['raw_shape'][1]
    else:
        n_raw = int(np.max(P['keep_cols'])) + 1
        print('note: this cleaned problem does not record the raw matrix shape; re-run preliminaries.py to be sure '
              'trailing penalised ruptures are included')
    out = np.full(n_raw, fill, dtype=np.float64)
    out[P['keep_cols']] = vec
    return out


def column_norms(G):
    G = sp.csc_matrix(G)
    return np.sqrt(np.asarray(G.multiply(G).sum(0)).ravel())


def prior_rates(spec, n, path=None):
    """Exponential-prior rates beta (per unit m).  spec: 'flat' -> 0, a number tau -> 1/tau, or a .npy of tau_i."""
    if spec in (None, 'flat', '0'):
        return np.zeros(n)
    try:
        tau = float(spec)
        return np.full(n, 1.0 / tau)
    except ValueError:
        tau = np.load(spec).astype(np.float64)
        return 1.0 / tau


# --------------------------------------------------------------------------- diagnostics
def split_rhat(x):
    """Classic split R-hat.  x: (chains, draws, ...) -> (...).  NaN where a quantity is constant."""
    x = np.asarray(x, dtype=np.float64)
    S = x.shape[1]
    h = S // 2
    xs = np.concatenate([x[:, :h], x[:, S - h:]], axis=0)
    W = xs.var(1, ddof=1).mean(0)
    B = h * xs.mean(1).var(0, ddof=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.sqrt(((h - 1) / h * W + B / h) / W)


def ess(x):
    """Multi-chain effective sample size (Stan's estimator with Geyer's initial monotone sequence).  x: (chains, draws)."""
    x = np.asarray(x, dtype=np.float64)
    K, S = x.shape
    if S < 4:
        return np.nan
    xc = x - x.mean(1, keepdims=True)
    nfft = 1 << (2 * S - 1).bit_length()
    f = np.fft.rfft(xc, nfft, axis=1)
    acov = np.fft.irfft(f * np.conj(f), nfft, axis=1)[:, :S] / S
    W = (acov[:, 0] * S / (S - 1)).mean()
    var_plus = W * (S - 1) / S + (x.mean(1).var(ddof=1) if K > 1 else 0.0)
    if not var_plus > 0:
        return np.nan
    rho = 1.0 - (W - acov.mean(0)) / var_plus
    rho[0] = 1.0
    tau, P_prev, t = -1.0, np.inf, 0
    while 2 * t + 1 < S:
        P = rho[2 * t] + rho[2 * t + 1]
        if P <= 0:
            break
        P = min(P, P_prev)
        tau += 2 * P
        P_prev = P
        t += 1
    return K * S / max(tau, 1e-12)


def summarize_samples(samples, qs=(0.05, 0.5, 0.95), chunk=2048):
    """Per-parameter mean, sd, quantiles and split R-hat from samples of shape (chains, draws, p) (memmap OK)."""
    K, S, p = samples.shape
    out = {k: np.empty(p) for k in ['mean', 'sd', 'rhat'] + [f'q{int(100 * q):02d}' for q in qs]}
    for j0 in range(0, p, chunk):
        blk = np.asarray(samples[:, :, j0:j0 + chunk], dtype=np.float64)
        flat = blk.reshape(K * S, -1)
        out['mean'][j0:j0 + chunk] = flat.mean(0)
        out['sd'][j0:j0 + chunk] = flat.std(0, ddof=1)
        for q in qs:
            out[f'q{int(100 * q):02d}'][j0:j0 + chunk] = np.quantile(flat, q, axis=0)
        out['rhat'][j0:j0 + chunk] = split_rhat(blk)
    return out


def describe(x, name, fmt='%.3g'):
    q = np.percentile(x, [0, 5, 50, 95, 100])
    return f'{name}: min {fmt % q[0]}, 5% {fmt % q[1]}, median {fmt % q[2]}, 95% {fmt % q[3]}, max {fmt % q[4]}'


def ess_many(samples, chunk=1024):
    """Per-parameter multi-chain ESS (same estimator as ess(), vectorised).  samples: (chains, draws, p), memmap OK."""
    K, S, p = samples.shape
    out = np.empty(p)
    nfft = 1 << (2 * S - 1).bit_length()
    npairs = S // 2
    for j0 in range(0, p, chunk):
        x = np.asarray(samples[:, :, j0:j0 + chunk], dtype=np.float64)
        c = x.shape[2]
        xc = x - x.mean(1, keepdims=True)
        f = np.fft.rfft(xc, nfft, axis=1)
        acov = np.fft.irfft(f * np.conj(f), nfft, axis=1)[:, :S] / S
        W = (acov[:, 0] * S / (S - 1)).mean(0)
        var_plus = W * (S - 1) / S + (x.mean(1).var(0, ddof=1) if K > 1 else 0.0)
        with np.errstate(invalid='ignore', divide='ignore'):
            rho = 1.0 - (W[None] - acov.mean(0)) / var_plus[None]
        rho[0] = 1.0
        P = rho[0:2 * npairs:2] + rho[1:2 * npairs:2]
        pos = np.cumprod(P > 0, axis=0).astype(bool)
        P = np.minimum.accumulate(np.where(pos, P, np.inf), axis=0)
        tau = -1.0 + 2.0 * np.where(pos, P, 0.0).sum(0)
        out[j0:j0 + c] = K * S / np.maximum(tau, 1e-12)
    return out


# --------------------------------------------------------------------------- log-uniform prior placement
def check_bin_rows(P, block='MFD', rtol=1e-6):
    """Check that the magnitude-bin rows are plain sums over a partition of the ruptures: within each row every nonzero
    coefficient is the same (the row is the bin's sum divided by its uncertainty), every rupture appears in exactly one
    bin row, and every right-hand side is positive. Only then is d_j divided by the row's coefficient the bin's target
    rate. Returns a one-line summary; raises ValueError naming the offending (original) rows otherwise."""
    if block not in P['block_names']:
        raise ValueError(f'no row block named {block!r}; the blocks are {list(P["block_names"])}')
    G = sp.csr_matrix(P['G'])
    rows = np.flatnonzero(P['block'] == P['block_names'].index(block))
    orig = P['keep_rows'] if 'keep_rows' in P else np.arange(G.shape[0])
    problems = []
    for j in rows:
        v = G.data[G.indptr[j]:G.indptr[j + 1]]
        if v.size == 0:
            problems.append(f'row {int(orig[j])} is empty')
        elif np.ptp(v) > rtol * np.abs(v).max():
            problems.append(f'row {int(orig[j])} has varying coefficients ({v.min():.6g} to {v.max():.6g})')
        if P['d'][j] <= 0:
            problems.append(f'row {int(orig[j])} has a non-positive right-hand side ({P["d"][j]:.4g})')
    count = np.asarray((G[rows] != 0).sum(0)).ravel()
    if (count == 0).any():
        problems.append(f'{int((count == 0).sum())} ruptures are in no bin row')
    if (count > 1).any():
        problems.append(f'{int((count > 1).sum())} ruptures are in more than one bin row')
    if problems:
        raise ValueError(f'the {block!r} rows are not plain sums over a partition of the ruptures: ' + '; '.join(problems[:6])
                         + (f'; and {len(problems) - 6} more' if len(problems) > 6 else ''))
    R = np.array([P['d'][j] / G.data[G.indptr[j]] for j in rows])
    return (f'{len(rows)} bin rows, each a plain sum over its ruptures; every rupture in exactly one bin; '
            f'targets R_j from {R.min():.3g} to {R.max():.3g}/yr, total {R.sum():.4g}/yr')


def bin_targets(P, block='MFD'):
    """Target total rate of each magnitude bin: the row's d divided by its (constant) coefficient. Checks the bin-row
    structure first (check_bin_rows), since the targets are meaningless otherwise."""
    check_bin_rows(P, block)
    G = sp.csr_matrix(P['G'])
    rows = np.flatnonzero(P['block'] == P['block_names'].index(block))
    return np.array([P['d'][j] / G.data[G.indptr[j]] for j in rows]), rows


def rupture_magnitudes(rupture_dir):
    """Each rupture's magnitude, from the OpenSHA rupture set's properties.csv, by rupture index."""
    f = os.path.join(rupture_dir, 'properties.csv')
    with open(f) as fh:
        head = fh.readline().strip().split(',')
    if 'Magnitude' not in head:
        raise ValueError(f'{f}: no Magnitude column')
    idx, mag = np.loadtxt(f, delimiter=',', skiprows=1, usecols=(0, head.index('Magnitude')), unpack=True, ndmin=2)
    out = np.full(int(idx.max()) + 1, np.nan)
    out[idx.astype(np.int64)] = mag
    return out


def prelim_path(problem):
    """The diagnostics file preliminaries.py writes next to a cleaned problem: prelim_results.npz beside cru_clean.npz,
    or <stem>_prelim_results.npz beside <stem>.npz for any other name."""
    stem = os.path.splitext(os.path.abspath(problem))[0]
    base = os.path.basename(stem)
    return os.path.join(os.path.dirname(stem), 'prelim_results.npz' if base == 'cru_clean' else base + '_prelim_results.npz')


def balance_rows(P, slip_block='S', bins_block='MFD', weights='equal'):
    """The 'down the middle' balance term (the notebook's DOWN_THE_MIDDLE; gibbs.py --down-the-middle): for each data
    type (the slip-rate sections, the magnitude bins, the paleo rows: every other non-empty row whose target is
    positive), its relative shortfall s = (sum of predictions - sum of targets) / sum of targets, both in units of each
    measurement's uncertainty as the likelihood weighs it (a slip-rate section as the mean of its subsections), costs
    A_t s^2, so the zero model (s = -1) and predictions summing to twice the targets (s = +1) cost A_t.
    weights='equal' (the default): one A for every type, min over types of (sum of targets)^2 / N: the largest common
    weight that keeps every type's term at or below one extra measurement ((sum of residuals)^2 / N, the size of its
    chance imbalance), so A is at most each type's zero-model misfit. weights='zero-model': each type's own A_t, its
    zero-model misfit (the sum of its squared targets in units of uncertainty), so s = -1 or +1 costs a type what the
    zero model costs it in chi2 (REPORT.md, "Balance between over- and underprediction").
    As rows of G and d, row t is sqrt(A_t) / T_t times the type's sum of rows, target sqrt(A_t) (T_t: the type's sum of
    targets), so its residual is sqrt(A_t) s_t. Returns (B, b, A, info): B sparse (types x ruptures), b the targets,
    A the weights (one per type), and per type a dict of its name, measurements, sum of targets, zero-model misfit, A and
    weight (A_t / T_t^2, on the squared sum of its residuals)."""
    G = sp.csr_matrix(P['G'])
    d, blk, names = np.asarray(P['d'], np.float64), np.asarray(P['block']), list(P['block_names'])
    N = G.shape[0]
    found = []
    if slip_block in names:
        S = np.flatnonzero(blk == names.index(slip_block))
        sec = np.asarray(P['section'])[S]
        if (sec < 0).any():                              # no sections recorded: each row its own measurement
            sec = np.arange(len(S))
        sec = np.unique(sec, return_inverse=True)[1]
        ks = np.bincount(sec)
        c = np.zeros(N)
        c[S] = 1.0 / (ks[sec] * np.asarray(P['row_scale'], np.float64)[S])   # section means, sqrt(k) undone
        found.append(('slip-rate sections', c, len(ks), S))
    if bins_block in names:
        M = np.flatnonzero(blk == names.index(bins_block))
        c = np.zeros(N)
        c[M] = 1.0
        found.append(('magnitude bins', c, len(M), M))
    other = np.flatnonzero(~np.isin(blk, [names.index(b_) for b_ in (slip_block, bins_block) if b_ in names]))
    pal = other[(np.diff(G.indptr)[other] > 0) & (d[other] > 0)]
    if len(pal):
        c = np.zeros(N)
        c[pal] = 1.0
        found.append(('paleo rows', c, len(pal), pal))
    found = [(nm, c, n_, rr, float(c @ d)) for nm, c, n_, rr in found if float(c @ d) > 0]
    if not found:
        raise ValueError('no data type with a positive sum of targets: nothing to balance')
    if weights == 'equal':
        A = np.full(len(found), min(T ** 2 / n_ for _, _, n_, _, T in found))
    elif weights == 'zero-model':
        A = np.array([float(np.sum(d[rr] ** 2)) for _, _, _, rr, _ in found])
    else:
        raise ValueError(f"weights = {weights!r}: use 'equal' or 'zero-model'")
    B = sp.vstack([sp.csr_matrix(np.sqrt(a) / T * c) @ G for a, (_, c, _, _, T) in zip(A, found)]).tocsr()
    info = [dict(name=nm, n=n_, sum_targets=T, zero_misfit=float(np.sum(d[rr] ** 2)), A=float(a), weight=a / T ** 2)
            for a, (nm, c, n_, rr, T) in zip(A, found)]
    return B, np.sqrt(A), A, info


def find_rupture_set(folder, search=True):
    """The OpenSHA rupture set (a folder holding indices.csv, properties.csv, ...) at folder: the folder itself, its
    ruptures/ if it is an OpenSHA rupture-set or solution folder, or, with search, the ruptures/ of the one such folder
    inside it (NZSHM22_InversionSolution-211k/ or NZSHM22_RuptureSet-.../ in a data folder, say: no inversion solution is
    needed). None if there is none; an error if there are several, which have to be told apart by name."""
    folder = os.path.abspath(os.path.expanduser(str(folder)))
    for cand in (folder, os.path.join(folder, 'ruptures')):
        if os.path.isfile(os.path.join(cand, 'indices.csv')):
            return cand
    if not search or not os.path.isdir(folder):
        return None
    found = sorted(os.path.join(folder, d, 'ruptures') for d in os.listdir(folder)
                   if os.path.isfile(os.path.join(folder, d, 'ruptures', 'indices.csv')))
    if len(found) > 1:
        raise ValueError(f'{len(found)} OpenSHA rupture-set or solution folders in {folder} '
                         f'({", ".join(os.path.basename(os.path.dirname(f)) for f in found)}): name the one to use')
    return found[0] if found else None


def load_rates(path):
    """A rate vector over the original ruptures (the raw matrix's columns): an OpenSHA solution's rates ('Rupture
    Index,Annual Rate': its rates.csv, the solution/ folder holding it, or the solution folder above that), or rate
    vectors (.npz: their 'mean' column, as the notebook and preliminaries.py write them)."""
    path = os.path.abspath(os.path.expanduser(str(path)))
    if os.path.isdir(path):
        found = [c for c in (os.path.join(path, 'rates.csv'), os.path.join(path, 'solution', 'rates.csv')) if os.path.isfile(c)]
        if not found:
            raise FileNotFoundError(f'no rates.csv in {path} or in its solution/ folder')
        path = found[0]
    if path.endswith('.csv'):
        idx, rate = np.loadtxt(path, delimiter=',', skiprows=1, unpack=True, ndmin=2)
        out = np.zeros(int(idx.max()) + 1)
        out[idx.astype(np.int64)] = rate
        return out
    with np.load(path) as z:
        return np.asarray(z['mean'], np.float64)


def short_name(name, width=40):
    """A name for a figure's legend: as it is up to width characters, otherwise its start up to the first '-' and its
    last four characters (NZSHM22_InversionSolution-QXV0b21hdGlvblRhc2s6MTAyNDc5ZEF0ZnQ= -> NZSHM22_InversionSolution-...ZnQ=)."""
    if len(name) <= width:
        return name
    cut = name.find('-') + 1
    return (name[:cut] if 0 < cut <= width - 7 else name[:width - 7]) + '...' + name[-4:]


def reference_rates(spec, P):
    """The fit figures' --reference RATES[:LABEL]: another model's rates, marked on every panel, such as the model's own
    OpenSHA solution (its solution/rates.csv; see load_rates). LABEL defaults to the solution folder's name, shortened
    when long (short_name; the tables keep the full path). Returns
    dict(m: its rates on the cleaned problem's ruptures, label, path, total: its total rate, removed and n_removed: its
    rate on the ruptures cleaning removed, and how many of them it puts rate on, note: a sentence on them, or '';
    and, from the cleaned problem's _removed.npz (removed_columns; since 2026-11-30), the rows of the ruptures the rupture
    filters removed (TURN_MAX, TRACE_JUMP_MAX; not those below the minimum magnitudes or outside the CSEP region): y_out,
    their predictions on every cleaned row (add it to G @ m), G_out, out_cols and m_out (its rates on them), included True.
    Without one (problems cleaned before), y_out is 0 and the note says those ruptures are left out)."""
    path, label = spec, None
    if ':' in spec:
        head, tail = spec.rsplit(':', 1)
        if tail and '/' not in tail and os.sep not in tail:
            path, label = head, tail
    full = os.path.abspath(os.path.expanduser(path))
    m_all = load_rates(full)
    n_raw = P['raw_shape'][1] if P.get('raw_shape') is not None else int(np.max(P['keep_cols'])) + 1
    if P.get('junction_base') is not None and len(m_all) == int(P['junction_base']) < n_raw:   # JUNCTION_CUTS: a solution on
        m_all = np.concatenate([m_all, np.zeros(n_raw - len(m_all))])   # the original ruptures, none on the added pieces
    if len(m_all) != n_raw:
        raise SystemExit(f'--reference {path}: {len(m_all)} ruptures; the cleaned problem has {n_raw} (another rupture set?)')
    if label is None:
        label = short_name(os.path.basename(os.path.dirname(os.path.dirname(full)))
                           if full.endswith(os.path.join('solution', 'rates.csv')) else os.path.basename(full))
    gone = np.ones(n_raw, bool)
    gone[P['keep_cols']] = False
    removed, n_removed = float(m_all[gone].sum()), int(np.count_nonzero(m_all[gone]))
    rm_ = load_removed(P)                               # the removed ruptures' rows, kept by cleaning (since 2026-11-30)
    if rm_ is not None and not gone[rm_[1]].all():
        raise SystemExit(f"{removed_path(P['path'])}: its ruptures are not among those the cleaned problem removed")
    if rm_ is not None:                                 # their predictions, in the cleaned rows' units: G @ m + y_out
        G_out, out_cols = rm_
        m_out = m_all[out_cols]
        y_out = np.asarray(G_out @ m_out, np.float64)
        f_in, n_in = float(m_out.sum()), int(np.count_nonzero(m_out))
        rest, n_rest = removed - f_in, n_removed - n_in
        note = ((f'its rates on the {n_in:,} ruptures the rupture filters removed ({f_in:.3g} per year, '
                 f'{100 * f_in / m_all.sum():.2g}% of its total) are included in these predictions (their rows from '
                 f'{os.path.basename(removed_path(P["path"]))})' if f_in > 0 else '')
                + ('; ' if f_in > 0 and rest > 0 else '')
                + (f'its rates on the {n_rest:,} other ruptures cleaning removed (below the minimum magnitudes, outside the '
                   f'CSEP region; {rest:.3g} per year, {100 * rest / m_all.sum():.2g}%) are not' if rest > 0 else ''))
    else:
        G_out, out_cols, m_out, y_out = None, np.zeros(0, np.int64), np.zeros(0), np.zeros(P['G'].shape[0])
        note = (f'its rates on the {n_removed:,} ruptures cleaning removed ({removed:.3g} per year, '
                f'{100 * removed / m_all.sum():.2g}% of its total) are not in these predictions' if removed > 0 else '')
    return dict(m=m_all[P['keep_cols']], label=label, path=path, total=float(m_all.sum()), removed=removed,
                n_removed=n_removed, note=note, y_out=y_out, G_out=G_out, out_cols=out_cols, m_out=m_out,
                included=rm_ is not None)


REF_MARKERS = ('s', 'D')                                 # the fit figures' references: the first a square, the second a
REF_INKS = ('#0b0b0b', '#b2182b')                        # diamond in red (ColorBrewer RdBu's; 2026-11-23: two NZSHM22 solutions at once)
REF_OFFSETS = (0.78, 0.22)                              # where in a bin (fraction of its width) plot_rate_magnitude puts each


def reference_list(specs, P):
    """The fit figures' --reference, given up to twice: reference_rates for each, with its marker, ink and index (k)."""
    specs = [s for s in (specs or []) if s]
    if len(specs) > len(REF_MARKERS):
        raise SystemExit(f'--reference: at most {len(REF_MARKERS)} (given {len(specs)})')
    out = []
    for k, s in enumerate(specs):
        r = reference_rates(s, P)
        r.update(k=k, marker=REF_MARKERS[k], ink=REF_INKS[k])
        out.append(r)
    return out


FIGURE_SETTINGS = (('MISFIT_SLIP', 'misfit_slip'), ('MISFIT_MFD', 'misfit_mfd'),
                   ('MISFIT_PALEO', 'misfit_paleo'), ('MFD_MONOTONIC', 'mfd_monotonic'), ('MFD_GR', 'mfd_gr'), ('REWEIGHT', 'reweight'), ('NEUTRAL_PRIOR', 'neutral_prior'), ('SLIP_ALONG_RUPTURE', 'slip_along'),
                   ('CFM_TIMEFRAME', 'cfm_timeframe'),
                   ('CFM_TEMPLATE_RHO', 'cfm_template_rho'),
                   ('SLIP_RATE_FACTOR', 'slip_rate_factor'),
                   ('SLIP_SUM', 'slip_sum'), ('SLIP_SUM_L0', 'slip_sum_l0'), ('CROSS_SECTIONS', 'cross_sections'), ('PLATE_RATE', 'plate_rate'),
                   ('RUN_MINUTES', 'run_minutes'), ('FLOOR', 'floor'))   # the notebook's settings from MISFIT_SLIP to FLOOR, every
                                                                # one in every figure's table, whatever its value
SETTINGS_PER_LINE = 6                                          # the table's columns per line: 'model' and these 17 in 3 lines


def run_config(config, problem):
    """A run's workflow_config.json, as a dict: config (default: the one next to problem, as the notebook writes it;
    'none': none), or None if there is none."""
    if config == 'none':
        return None
    path = config or os.path.join(os.path.dirname(os.path.abspath(problem)), 'workflow_config.json')
    if not os.path.exists(path):
        if config:
            raise SystemExit(f'--config {config}: no such file')
        return None
    with open(path) as f:
        return json.load(f)


def run_settings(config, problem):
    """The settings that tell runs apart (the notebook's, MISFIT_SLIP to FLOOR; SLIP_SECTIONS and CROSS_SECTIONS, fixed since
    2026-11-09, beside RUN_MINUTES when not 'auto' and 'all'; RUN_MINUTES with the plan's chains and sweeps, or for a run
    before it (2026-11-17) its preset), as (name, value) pairs for the fit
    figures' settings table: every one of FIGURE_SETTINGS, whatever its value, so that every figure's table has the same
    size ('—' for one the configuration does not record; MISFIT_SLIP, _MFD, _PALEO, for a run before them, from its groups'
    modes, misfit_settings): from
    config, a workflow_config.json (default: the one next to problem, as the notebook writes it; 'none': no table), or
    None if there is none."""
    cfg = run_config(config, problem)
    if cfg is None:
        return None
    cfg = dict(cfg)
    for g_, v_ in misfit_settings(cfg).items():          # before MISFIT_SLIP, ...: from the groups' recorded modes
        if v_ is not None:
            cfg['misfit_' + g_] = v_
    if cfg.get('cfm_sliprates') is False:                # CFM_SLIPRATES (not a setting since 2026-11-09) off: a sensitivity
        for k_ in ('cfm_timeframe', 'cfm_template_rho'):     # test with the inputs' slip rates
            cfg[k_] = 'no CFM'
    fixed_ = [f'{n_} {cfg[k_]}' for n_, k_, v_ in (('SLIP_SECTIONS', 'slip_sections', 'auto'), ('CROSS_SECTIONS', 'cross_sections', 'all'),
                                                   ('DOWN_THE_MIDDLE', 'down_the_middle', False),   # (a fixed setting since 2026-11-17)
                                                   ('MFD_UNCERTAINTY', 'mfd_uncertainty', 'as-given'))   # (since 2026-11-18)
              if k_ in cfg and cfg[k_] != v_]          # the fixed settings (since 2026-11-09) at another value: beside the preset
    if 'run_minutes' in cfg:                             # RUN_MINUTES (2026-11-17): with the plan's chains x sweeps
        st_ = cfg.get('settings') or {}
        cfg['run_minutes'] = (f"{cfg['run_minutes']:g}" + (f" ({st_['chains']}\u00d7{st_['sweeps']:,})" if st_.get('sweeps') else ''))
    elif 'preset' in cfg:                                # before it: the preset
        cfg['run_minutes'] = f"preset {cfg['preset']}"
    if fixed_ and 'run_minutes' in cfg:
        cfg['run_minutes'] = f"{cfg['run_minutes']} ({', '.join(fixed_)})"
    if 'mfd_gr' in cfg:                                  # MFD_GR (2026-11-17): the bins' PDFs from (b, N) pairs and the N
        if cfg['mfd_gr']:                                # scaling (8 values), or, earlier that day, N5 and b triples (6)
            v_ = str(cfg['mfd_gr']).split(',')
            cfg['mfd_gr'] = (f'b {"/".join(v_[0:3])} N {"/".join(v_[3:6])} s {"-".join(v_[6:8])}'
                             + (f' m {"/".join(v_[8:11])}' if len(v_) == 11 else '') if len(v_) in (8, 11) else
                             f'N5 {"/".join(v_[0:3])} b {"/".join(v_[3:6])}')   # m: RECONSIDER_MAGUNCERT (11 values)
            cfg['misfit_mfd'] = 'pdf'                    # the bins scored by their PDFs, whatever MISFIT_MFD says
        else:
            cfg['mfd_gr'] = 'False'
    if 'datatypes_equal' not in cfg and ('preset' in cfg or 'run_minutes' in cfg):   # DATATYPES_EQUAL (2026-11-18): before it, off
        cfg['datatypes_equal'] = False
    if 'reweight' not in cfg and 'datatypes_equal' in cfg:   # REWEIGHT's names (2026-11-30) for a run from before them
        v_ = cfg['datatypes_equal']
        cfg['reweight'] = ({False: None, None: None, True: 'equal-count', 'fixed': 'equal-count', 'even': 'even-RMS',
                            'even-mad': 'even-MAD', 'equal-weight': 'equal-weight'}.get(v_, v_) if v_ is None or isinstance(v_, (bool, str)) else v_)
    if 'neutral_prior' not in cfg and ('preset' in cfg or 'run_minutes' in cfg):   # NEUTRAL_PRIOR (2026-11-27): before it, off
        cfg['neutral_prior'] = False
    if 'mfd_gr_tau' not in cfg and ('preset' in cfg or 'run_minutes' in cfg):      # MFD_GR_TAU (2026-11-18, in place of MFD_STEP_SD):
        cfg['mfd_gr_tau'] = None                                                     # a run from before it scored the bins one by one
    if 'slip_along' not in cfg and ('preset' in cfg or 'run_minutes' in cfg):      # SLIP_ALONG_RUPTURE (2026-11-17): before it, always the inputs' uniform
        cfg['slip_along'] = 'uniform'
    if 'slip_sum_weights' not in cfg and ('preset' in cfg or 'run_minutes' in cfg):   # SLIP_SUM_WEIGHTS (2026-11-26): before it,
        cfg['slip_sum_weights'] = 'extent'                                             # each subsection by its own extent
    if cfg.get('rupture_set') not in (None, 'auto'):     # a folder: its name, shortened
        name = os.path.basename(str(cfg['rupture_set']).rstrip('/'))
        cfg['rupture_set'] = name if len(name) <= 20 else name[:19] + '…'
    return [(name, str(cfg[key]) if key in cfg else '—') for name, key in FIGURE_SETTINGS]


def figure_settings(config, problem, model):
    """The fit figures' settings table: the model shown ('posterior mean', or a single model's name; several joined by
    ' / ') and run_settings, as settings_lines' rows of SETTINGS_PER_LINE columns; None without a configuration."""
    pairs = run_settings(config, problem)
    if pairs is None:
        return None
    return [('model', model)] + pairs


LEGEND_ROW = 8.5 * 1.5                               # points per legend row: the figures' 8.5-point text and half a line


def legend_height(n_items, ncol):
    """Points a legend of n_items entries in ncol columns takes up (rows of LEGEND_ROW)."""
    return LEGEND_ROW * -(-n_items // ncol)


def figure_legend(fig, items, ncol, loc, anchor, transform=None, **kw):
    """A legend in the figures' style, its (handle, label) items in ncol columns read row by row, its loc corner at anchor
    (in transform's coordinates; the figure's by default), with no border or padding around it."""
    from matplotlib.legend_handler import HandlerTuple
    order = [it for c in range(ncol) for it in items[c::ncol]]   # legend columns filled so it reads row by row
    opts = dict(fontsize=8.5, handletextpad=0.5, columnspacing=1.6, handlelength=2.6,
                handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)})
    opts.update(kw)
    return fig.legend(handles=[h for h, _ in order], labels=[l for _, l in order], loc=loc, ncol=ncol, frameon=False,
                      bbox_to_anchor=anchor, bbox_transform=transform or fig.transFigure, borderaxespad=0.0,
                      borderpad=0.0, **opts)


def legend_above(fig, ax, items, ncol, y, x=0.0, **kw):
    """figure_legend above a panel, between the run's settings and the panel's subtitle: its lower left corner y points
    above the panel's top left corner (and x points to its right: negative, to its left, for a legend wider than the
    panel)."""
    from matplotlib.transforms import offset_copy
    return figure_legend(fig, items, ncol, 'lower left', (0.0, 1.0),
                         offset_copy(ax.transAxes, fig=fig, x=x, y=y, units='points'), **kw)


def settings_lines(pairs, width=None, per_line=SETTINGS_PER_LINE):
    """Settings as a small table in monospace text: a line of names over a line of values, column by column, per_line
    columns to a pair of lines (so that every figure's table has as many lines; or, with per_line None, continued on
    further pairs of lines when wider than width characters). Returns [(names, values), ...]."""
    cols = [(n, v, max(len(n), len(v))) for n, v in pairs]
    if per_line:
        groups = [cols[k:k + per_line] for k in range(0, len(cols), per_line)]
    else:
        groups, cur, used = [], [], 0
        for c in cols:
            if cur and used + c[2] > width:
                groups.append(cur)
                cur, used = [], 0
            cur.append(c)
            used += c[2] + 3
        groups.append(cur)
    return [('   '.join(n.ljust(w) for n, _, w in g).rstrip(), '   '.join(v.ljust(w) for _, v, w in g).rstrip()) for g in groups]


def best_fit_rates(problem):
    """The best fit's rates (preliminaries.py's NNLS) over the cleaned problem's ruptures, from prelim_results.npz next
    to it, or None if cleaning skipped it. The fit figures take their fixed axes from its predictions (axis_span)."""
    fp = prelim_path(problem)
    if not os.path.exists(fp):
        return None
    with np.load(fp) as pr:
        return np.asarray(pr['m_nnls'], np.float64) if 'm_nnls' in pr.files else None


def axis_span(targets, best, log, q=(2.0, 98.0)):
    """The range a fit figure's axis covers, the same for every model fitted to one problem: all of the targets and the
    central 96% of the best fit's predictions (on a log axis, its positive ones), so that a few extreme best-fit values
    do not stretch it. Returns (lo, hi), before padding; values beyond sit on the figure's edges."""
    t, b = np.asarray(targets, np.float64), np.asarray(best, np.float64)
    if log:
        t, b = t[t > 0], b[b > 0]
    lo, hi = float(t.min()), float(t.max())
    if b.size:
        lo, hi = min(lo, float(np.percentile(b, q[0]))), max(hi, float(np.percentile(b, q[1])))
    return lo, hi


def run_predictions(folder, rows, n_rows, scale, combine=None):
    """The predictions recorded for every draw by the runs next to the rate vectors (main_rep<k>.npz), for the given
    rows, pooled over runs and chains, each row's divided by scale (in units of its uncertainty, say); with combine, a
    (rows x m) matrix, their combinations instead (section means, say), taken one chain at a time so that the rows'
    draws are never all held at once. Returns (draws, the runs used), or (None, []) if there are none. The fit figures
    draw their posterior 16-84% bars from them."""
    Y, used = [], []
    for f in sorted(glob.glob(os.path.join(folder, 'main_rep*.npz'))):
        if not re.fullmatch(r'main_rep\d+\.npz', os.path.basename(f)):
            continue                                     # running summaries and the like
        with np.load(f) as z:
            if 'y' not in z.files:
                continue
            y = z['y']
        if y.ndim != 3 or y.shape[2] != n_rows:
            continue                                     # another problem's run
        for c in range(y.shape[0]):
            yc = np.asarray(y[c][:, rows], np.float64) / scale
            Y.append(yc if combine is None else yc @ combine)
        used.append(os.path.basename(f)[:-4])
    return (np.concatenate(Y), used) if Y else (None, [])


MOMENT_C_NZSHM22 = 9.05      # NZSHM22's constant in M0 = 10^(1.5 Mw + c) N m, with which its rupture sets' average
SHEAR_MODULUS = 3.0e10       # slips were made (D = M0 / (mu A), mu in Pa); 9.1 is the more usual constant now


def rupture_slips(rdir, moment_c=None):
    """Each rupture's average slip (m), as the rupture set's average_slips.csv gives it, or (moment_c, the constant c in
    M0 = 10^(1.5 Mw + c) N m; MOMENT_CONSTANT, the user's knob since 2026-11-25) as the rupture set's scaling makes it
    with that constant: D = 10^(1.5 M + c) / (mu A), M and A each rupture's magnitude and area (properties.csv; NZSHM22
    made M = log10(A / km^2) + 4.2 from the area, the sum of its subsections' trace length x down-dip width, and its
    slips with c = 9.05 and mu = 3e10 Pa). With another constant the formula is first checked to give the file's slips
    at 9.05 (to 1e-9; exactly so at 19k and 630k), so a rupture set made otherwise is refused, not misread. None or 9.05:
    the file itself. Every slip in the workflow scales by 10^(c - 9.05) (9.1: 1.122)."""
    D = np.loadtxt(os.path.join(rdir, 'average_slips.csv'), delimiter=',', skiprows=1)
    if not np.array_equal(D[:, 0], np.arange(len(D))):
        raise ValueError(f'{rdir}/average_slips.csv: rupture indices are not 0, 1, 2, ... in order')
    D = D[:, 1]
    if moment_c is None or float(moment_c) == MOMENT_C_NZSHM22:
        return D
    head = open(os.path.join(rdir, 'properties.csv')).readline().strip().split(',')
    Pp = np.loadtxt(os.path.join(rdir, 'properties.csv'), delimiter=',', skiprows=1,
                    usecols=(head.index('Magnitude'), head.index('Area (m^2)')))
    M, A = Pp[:, 0], Pp[:, 1]
    if len(M) != len(D):
        raise ValueError(f'{rdir}: properties.csv and average_slips.csv disagree on the number of ruptures')
    d0 = 10.0 ** (1.5 * M + MOMENT_C_NZSHM22) / (SHEAR_MODULUS * A)
    err = float(np.max(np.abs(d0 / D - 1.0)))
    if err > 1e-9:
        raise ValueError(f'{rdir}: average_slips.csv is not 10^(1.5 M + {MOMENT_C_NZSHM22}) / ({SHEAR_MODULUS:g} A) '
                         f'(largest relative difference {err:.1e}): another scaling; MOMENT_CONSTANT cannot be applied')
    return 10.0 ** (1.5 * M + float(moment_c)) / (SHEAR_MODULUS * A)


def fmt_rate(v):
    """A rate as the rate tables write it (rate_vectors.csv, nnls_vectors.csv): '0' for an exact zero (since 2026-11-25,
    the user's request: most entries are zeros, '0.000000e+00' before), otherwise six significant digits."""
    return '0' if v == 0 else f'{v:.6e}'


def dense_to_csr(D, block=256):
    """A dense draws x ruptures array (a memory map, say) as a CSR matrix of its nonzero rates (float32), in blocks."""
    import scipy.sparse as sp
    parts = [sp.csr_matrix(np.asarray(D[a_:a_ + block], np.float32)) for a_ in range(0, D.shape[0], block)]
    return sp.vstack(parts, format='csr') if parts else sp.csr_matrix(tuple(D.shape), dtype=np.float32)


def as_dense(M):
    """A sparse matrix's or an array's values as a dense array."""
    return M.toarray() if hasattr(M, 'toarray') else np.asarray(M)


def load_kept(stem):
    """A run's kept draws (gibbs.py --keep-draws): (X, index), X one row per draw over the cleaned problem's ruptures, a
    CSR matrix (float32), index each draw's chain and record. From <stem>_kept.npz, sparse (since 2026-11-25: at 630,000
    ruptures a draw has about 1,500 rates on, 0.24%, so 5,120 draws take about 60 MB rather than 12.6 GB), or, for older
    runs, <stem>_kept.npy, dense, read in blocks (tools/sparsify_kept.py converts them). (None, None) without them."""
    import scipy.sparse as sp
    if not os.path.exists(stem + '_kept_index.npy'):
        return None, None
    idx = np.load(stem + '_kept_index.npy')
    if os.path.exists(stem + '_kept.npz'):
        X = sp.load_npz(stem + '_kept.npz').tocsr()
    elif os.path.exists(stem + '_kept.npy'):
        X = dense_to_csr(np.load(stem + '_kept.npy', mmap_mode='r'))
    else:
        return None, None
    if X.shape[0] != len(idx):
        raise ValueError(f'{stem}: {X.shape[0]} kept draws but {len(idx)} in its index')
    return X, idx


def kept_arrays(K, index):
    """The kept draws (K, a CSR matrix over the original ruptures) and their index as select_draws.py stores them in the
    rate vectors' .npz (sparse since 2026-11-25; a dense `kept` before)."""
    K = K.tocsr()
    return dict(kept_data=K.data.astype(np.float32), kept_indices=K.indices.astype(np.int32),
                kept_indptr=K.indptr.astype(np.int64), kept_shape=np.array(K.shape, np.int64), kept_index=np.asarray(index))


FIG_MAX_DRAWS = 5120          # the fit figures draw at most this many kept draws, evenly spaced (2026-11-25: every
                              # recorded draw may be kept now; the x's opacity was tuned with up to 5,120)


def kept_draws(z, max_draws=None):
    """The kept draws that select_draws.py adds to the rate vectors (z, the loaded .npz): one row per draw over the
    original ruptures, a CSR matrix (float32; stored sparse as kept_data / kept_indices / kept_indptr / kept_shape since
    2026-11-25, a dense `kept` before), and `kept_index`, each one's run (its position among the runs select_draws.py was
    given), chain and record. max_draws: at most this many, evenly spaced (the figures pass FIG_MAX_DRAWS). (None, None)
    without them: REPRESENTATIVES = 0, or a single model's rate vectors. The figures draw them one by one, as x's
    (draw_xs)."""
    import scipy.sparse as sp
    if 'kept_index' not in z.files:
        return None, None
    idx = np.asarray(z['kept_index'])
    if 'kept_data' in z.files:
        K = sp.csr_matrix((z['kept_data'], z['kept_indices'], z['kept_indptr']), shape=tuple(int(v) for v in z['kept_shape']))
    elif 'kept' in z.files:
        K = dense_to_csr(z['kept'])
    else:
        return None, None
    if max_draws and len(idx) > max_draws:
        sel = np.unique(np.linspace(0, len(idx) - 1, max_draws).round().astype(int))
        K, idx = K[sel], idx[sel]
    _X_KEPT[0] = len(idx)                                # draw_xs fades each x by 1 / this many (X_REF_DRAWS: as set)
    return K, idx


def kept_predictions(folder, index, rows, n_rows, scale, combine=None, check=None):
    """The kept draws' predictions for the given rows, each divided by scale (with combine, a rows x m matrix, their
    combinations), read from the predictions their runs recorded (main_rep<k>.npz next to the rate vectors for run k,
    the notebook's order): a kept draw is the recorded draw at its chain and record (record - burn // thin in the run's
    predictions), so nothing is recomputed. check = (G_rows, kept, keep_cols): the first kept draw of each run is
    recomputed from its rates and must agree, or the runs are not the ones the draws came from. None if a run is
    missing or disagrees; the figures then draw the posterior ranges instead."""
    out = None
    for r in np.unique(index[:, 0]):
        f = os.path.join(folder, f'main_rep{r}.npz')
        if not os.path.exists(f):
            return None
        with np.load(f) as z:
            if 'y' not in z.files:
                return None
            y, off = z['y'], int(z['burn']) // int(z['thin'])
        sel = np.flatnonzero(index[:, 0] == r)
        rec = index[sel, 2] - off
        if y.ndim != 3 or y.shape[2] != n_rows or rec.min() < 0 or rec.max() >= y.shape[1]:
            return None
        yk = np.asarray(y[index[sel, 1], rec][:, rows], np.float64)
        del y
        if check is not None:                            # the first of the run's kept draws, recomputed
            Gr, K, kc = check
            yc = Gr @ as_dense(K[sel[0]]).astype(np.float64).ravel()[kc]
            if not np.allclose(yc, yk[0], rtol=2e-3, atol=1e-5 * max(1.0, float(np.abs(yc).max()))):
                return None
        yk /= scale
        if combine is not None:
            yk = yk @ combine
        if out is None:
            out = np.empty((len(index),) + yk.shape[1:])
        out[sel] = yk
    return out


# Each kept draw as an x, in its mark's colour darkened a little (the palest blues are light), faint, so that
# where the draws gather shows as the densest part; rasterized, since there are thousands per mark.
X_MARK = dict(marker='x', ls='none', ms=2.6, mew=0.4, alpha=0.15, rasterized=True)
# Each x's opacity goes as 1 / the number of kept draws (2026-11-25, the user's request: 5,120 draws drew far denser than
# 1,000), so that a mark's cloud has the same overall weight whatever KEPT_DRAWS is: the alphas given (X_MARK's and the
# figures' own) are for X_REF_DRAWS draws, scaled by X_REF_DRAWS / N (N from kept_draws), at least X_MIN_ALPHA (rounding
# to 8-bit colour loses fainter ones).
X_REF_DRAWS, X_MIN_ALPHA = 1000, 0.004                # 1,000: the first scaling's again
                                                      # (2026-11-25, the user's requests: 1,500, 1,250 and 1,100 briefly)
_X_KEPT = [None]


def darker(c, f=0.75):
    """A colour darkened to a fraction f of its RGB values."""
    from matplotlib.colors import to_rgb
    return tuple(f * v for v in to_rgb(c))


def draw_xs(ax, x, y, colours, zorder=2.2, **kw):
    """Kept draws as x's (X_MARK, overridden by kw) at (x, y), flat arrays of equal length, each in colours (one colour
    for all, or one per point), darkened; one call per colour."""
    x, y = np.ravel(x), np.ravel(y)
    style = {**X_MARK, **kw}
    if _X_KEPT[0]:                                       # faded as 1 / the number of kept draws (X_REF_DRAWS)
        style['alpha'] = min(1.0, max(X_MIN_ALPHA, style['alpha'] * X_REF_DRAWS / _X_KEPT[0]))   # at most 1 (a short test's few draws)
    if isinstance(colours, str) or np.ndim(colours) == 1 and len(colours) in (3, 4) and not isinstance(colours[0], str):
        ax.plot(x, y, color=darker(colours), zorder=zorder, **style)
        return
    colours = np.ravel(np.asarray(colours, dtype=object))
    for c in dict.fromkeys(colours):
        s = colours == c
        ax.plot(x[s], y[s], color=darker(c), zorder=zorder, **style)




# The colours that tell neighbouring marks apart, in every figure (2026-11-25, the user's choice): ColorBrewer's Blues and
# GnBu (9 classes each) averaged class by class in RGB, the darkest 5 of the 9 (light to dark). Before: Blues' darkest 6
# (2026-11-23), RdYlBu's 6 classes in the slip-rate, paleo and target figures and Tableau's Color Blind 10 in the
# slip-sections figure
MARK_BLUES = ('#73bdcd', '#48a2cc', '#267eba', '#085ca4', '#083876')
# ... in an order alternating light and dark, so that neighbours along the targets differ by at least two shades
MARK_BLUES_CYCLE = tuple(MARK_BLUES[i] for i in (0, 3, 1, 4, 2))
# all 9 averaged classes, light to dark: the continuous scale of the along-strike heat maps (mark_blues_cmap)
MARK_BLUES_9 = ('#f7fcf8', '#dfefe9', '#c9e3da', '#a3d3cb', '#73bdcd', '#48a2cc', '#267eba', '#085ca4', '#083876')


def mark_blues_cmap():
    """The averaged Blues and GnBu as a continuous colormap (light to dark)."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('blues_gnbu', MARK_BLUES_9)


def neighbour_colours(x, palette=None):
    """One colour per mark, cycling through a palette (MARK_BLUES_CYCLE by default) along x (equal x
    in their given order), so that marks next to each other never share a colour. The colours only tell neighbours
    apart; they follow the inputs (x), so a mark keeps its colour in every model's figure."""
    pal = MARK_BLUES_CYCLE if palette is None else palette
    rank = np.empty(len(x), int)
    rank[np.argsort(np.asarray(x, np.float64), kind='stable')] = np.arange(len(x))
    return np.array(pal)[rank % len(pal)]


# --------------------------------------------------------------------------- row groups: magnitude bins and slip rates
def detect_bin_rows(G, d, rtol=1e-6):
    """Find the magnitude-bin rows without being told: rows whose nonzero coefficients are all equal and whose
    right-hand sides are positive, and whose supports split the ruptures into disjoint groups covering every one.
    Candidates are grouped into runs of consecutive rows, and a run qualifies if it partitions the ruptures; if no
    single run does, all candidates together are tried. Returns the row indices, or None if nothing qualifies or the
    answer is ambiguous (then the rows must be named)."""
    Gr = sp.csr_matrix(G)
    cand = [j for j in range(Gr.shape[0])
            if Gr.indptr[j + 1] > Gr.indptr[j] and d[j] > 0
            and np.ptp(Gr.data[Gr.indptr[j]:Gr.indptr[j + 1]]) <= rtol * np.abs(Gr.data[Gr.indptr[j]:Gr.indptr[j + 1]]).max()]
    if len(cand) < 2:
        return None
    runs, cur = [], [cand[0]]
    for j in cand[1:]:
        if j == cur[-1] + 1:
            cur.append(j)
        else:
            runs.append(cur)
            cur = [j]
    runs.append(cur)
    partitions = lambda rows: bool(np.all(np.asarray((Gr[rows] != 0).sum(0)).ravel() == 1))

    def best_window(r):
        """The run itself if it partitions, else its longest stretch of consecutive rows that does (2026-11-30: with
        TURN_MAX's final rules the last slip-rate rows at 927k hold one rupture each, so their coefficients are trivially
        equal, and once the penalty row between them goes they run straight into the bins)."""
        if partitions(r):
            return r
        if len(r) > 200:
            return None
        for w in range(len(r) - 1, 1, -1):
            for i in range(len(r) - w + 1):
                if partitions(r[i:i + w]):
                    return r[i:i + w]
        return None

    good = [w for w in (best_window(r) for r in runs if len(r) >= 2) if w is not None]
    if len(good) == 1:
        return np.array(good[0])
    if not good and len(runs) > 1 and partitions(cand):
        return np.array(cand)
    return None


def check_slip_rows(P, block='S', rtol=1e-6):
    """Plausibility check for the slip-rate rows, which define subsections for the summaries and the transfer moves.
    Raises ValueError for clear failures: no such block, negative coefficients or right-hand sides, or rows that look
    like the magnitude-bin rows (constant coefficients partitioning the ruptures). Returns a profile to eyeball, with
    warnings for rows whose coefficients are all equal (slip-rate rows normally vary from rupture to rupture) and for
    ruptures that appear in no slip-rate row."""
    if block not in P['block_names']:
        raise ValueError(f'no row block named {block!r}; the blocks are {list(P["block_names"])}')
    G = sp.csr_matrix(P['G'])
    d = P['d']
    rows = np.flatnonzero(P['block'] == P['block_names'].index(block))
    orig = P['keep_rows'] if 'keep_rows' in P else np.arange(G.shape[0])
    if rows.size == 0:
        raise ValueError(f'row block {block!r} is empty')
    sub = G[rows]
    problems, warnings = [], []
    if (d[rows] < 0).any():
        problems.append(f'{int((d[rows] < 0).sum())} rows have negative right-hand sides')
    if (sub.data < 0).any():
        problems.append('some coefficients are negative')
    look = detect_bin_rows(sub, d[rows], rtol)
    if look is not None:
        problems.append(f'original rows {int(orig[rows[look].min()])}-{int(orig[rows[look].max()])} look like magnitude-bin rows '
                        '(constant coefficients that partition the ruptures)')
    if problems:
        raise ValueError(f'row block {block!r} does not look like slip-rate rows: ' + '; '.join(problems))
    nnz = np.diff(sub.indptr)
    const = [int(orig[rows[k]]) for k in range(len(rows)) if nnz[k] >= 2
             and np.ptp(sub.data[sub.indptr[k]:sub.indptr[k + 1]]) <= rtol * np.abs(sub.data[sub.indptr[k]:sub.indptr[k + 1]]).max()]
    if const:
        warnings.append(f'{len(const)} rows have equal coefficients for all their ruptures (slip-rate rows normally vary '
                        f'from rupture to rupture), e.g. original rows {const[:5]}')
    cover = np.asarray((sub != 0).sum(0)).ravel()
    if (cover == 0).any():
        warnings.append(f'{int((cover == 0).sum())} of {len(cover)} ruptures appear in no slip-rate row')
    dr = d[rows]
    sections = 1 + int(np.sum(np.abs(np.diff(dr)) > 1e-12 * np.abs(dr).max()))
    span = cover[cover > 0]
    out = (f'{len(rows)} rows (original {int(orig[rows].min())}-{int(orig[rows].max())}) in {sections} runs of identical values; '
           f'each row involves a median of {np.median(nnz):.0f} ruptures; each rupture appears in a median of '
           f'{np.median(span):.0f} rows (range {span.min()}-{span.max()})' if span.size else f'{len(rows)} rows')
    return out + ''.join(f'; WARNING: {w}' for w in warnings)


def relabel_rows(block, names, ranges, rows, name, keep_r):
    """Give `rows` their own block called `name`, dropping any block left without rows."""
    block = np.asarray(block).copy()
    names, ranges = list(names) + [name], list(ranges) + [f'{int(keep_r[rows].min())}-{int(keep_r[rows].max())}']
    block[rows] = len(names) - 1
    used = [b for b in range(len(names)) if (block == b).any()]
    lut = np.full(len(names), -1, dtype=block.dtype)
    lut[used] = np.arange(len(used))
    return lut[block], [names[b] for b in used], [ranges[b] for b in used]


# ---- log of everything the notebook prints ----------------------------------------------------------------------
_LOG = dict(file=None, out=None, err=None, hooks=[], t0=None)


class _Tee:
    """A text stream that writes to the stream it wraps (the screen) and to the log file."""

    def __init__(self, stream, log):
        self._stream, self._log = stream, log

    def write(self, s):
        n = self._stream.write(s)
        if not self._log.closed:
            self._log.write(s)
        return n

    def flush(self):
        self._stream.flush()
        if not self._log.closed:
            self._log.flush()

    def __getattr__(self, name):                 # everything else (isatty, fileno, encoding, Jupyter's routing) as before
        return getattr(self._stream, name)


def _ipython():
    try:
        from IPython import get_ipython
        return get_ipython()
    except ImportError:
        return None


def stop_log():
    """Stop copying output to the log: restore the screen streams, remove the cell hooks, close the file."""
    if _LOG['file'] is None:
        return
    sys.stdout, sys.stderr = _LOG['out'], _LOG['err']
    ip = _ipython()
    for event, fn in _LOG['hooks']:
        try:
            ip.events.unregister(event, fn)
        except Exception:
            pass
    _LOG['file'].close()
    _LOG.update(file=None, out=None, err=None, hooks=[], t0=None)


def start_log(path, header=''):
    """From now on, copy everything printed (stdout and stderr: messages, the scripts' output relayed by the notebook,
    warnings) to the text file at path as well as to the screen. Under IPython/Jupyter, also write when each cell
    starts (with its first line), how long it took, and any error with its traceback, which Jupyter shows by another
    route. Starting a new log ends the previous one. A header, if given, opens the file. Returns path."""
    stop_log()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    f = open(path, 'a', encoding='utf-8', buffering=1)          # line-buffered: the file is current during long runs
    f.write(header if not header or header.endswith('\n') else header + '\n')
    _LOG.update(file=f, out=sys.stdout, err=sys.stderr, t0=time.time())
    sys.stdout, sys.stderr = _Tee(sys.stdout, f), _Tee(sys.stderr, f)
    ip = _ipython()
    if ip is not None:
        def pre(info=None):
            try:
                _LOG['t0'] = time.time()
                first = next((l.strip() for l in str(getattr(info, 'raw_cell', '') or '').splitlines() if l.strip()), '')
                f.write(f"\n----- {time.strftime('%Y-%m-%d %H:%M:%S')}  cell: {first[:100]}\n")
            except Exception:
                pass

        def post(result=None):
            try:
                err = getattr(result, 'error_before_exec', None) or getattr(result, 'error_in_exec', None)
                if err is not None:
                    f.write(''.join(traceback.format_exception(type(err), err, err.__traceback__)))
                if _LOG['t0'] is not None:
                    f.write(f"----- cell {'stopped by an error' if err is not None else 'done'} after "
                            f"{time.time() - _LOG['t0']:.0f} s\n")
            except Exception:
                pass

        for event, fn in (('pre_run_cell', pre), ('post_run_cell', post)):
            ip.events.register(event, fn)
            _LOG['hooks'].append((event, fn))
    return path


def report_to(path):
    """For a script: from now on, copy everything it prints to the text file at path as well (overwritten each run),
    its report next to its outputs. Returns path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sys.stdout = _Tee(sys.stdout, open(path, 'w', encoding='utf-8', buffering=1))
    return path


def log_only(text):
    """Write a line of text to the log only (e.g. which figure was shown), if a log is open."""
    if _LOG['file'] is not None and not _LOG['file'].closed:
        _LOG['file'].write(text if text.endswith('\n') else text + '\n')


# ---- the running summaries gibbs.py writes (<run>_stream.npz) ------------------------------------------------------
def load_stream(name, keys=None):
    """A run's running summaries (<name>_stream.npz): every array, or those named in `keys` that the file has (each
    array is decompressed when read, and at 2e5 ruptures the per-draw totals and the histogram run to gigabytes)."""
    with np.load(name + '_stream.npz') as z:
        return {k: z[k] for k in z.files if keys is None or k in keys}


def stream_rhat(z):
    """Split R-hat of the clipped log rates, from the running per-chain, per-half sums."""
    cnt = z['cnt'][None, :, None]
    m = z['s1'] / cnt
    v = (z['s2'] - cnt * m ** 2) / (cnt - 1)
    n = m.shape[2]
    m, v, ns = m.reshape(-1, n), v.reshape(-1, n), z['cnt'].mean()
    W = v.mean(0)
    B = ns * m.var(0, ddof=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.sqrt(((ns - 1) / ns * W + B / ns) / W)


def stream_ess(z):
    """Effective draws from per-chain batch means, pooled over chains."""
    used = z['bcnt'] > 0
    K, tot = z['s1'].shape[0], z['cnt'].sum()
    if used.sum() < 2:
        return np.full(z['s1'].shape[2], float(K * tot))
    bm = z['bsum'][:, used] / z['bcnt'][used][None, :, None]
    cm = z['s1'].sum(1) / tot
    cv = (z['s2'].sum(1) - tot * cm ** 2) / (tot - 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        e = K * tot * cv.mean(0) / (z['bcnt'][used].mean() * bm.var(1, ddof=1).mean(0))
    return np.clip(np.where(np.isfinite(e), e, K * tot), 1.0, K * tot)


def stream_quantiles(z, qs, chunk=20000):
    """Quantiles of each rate from the running log-rate histogram (bin 0 holds rates below 1e-16, reported as 0); in
    blocks of `chunk` rates, so the float copies stay small whatever the number of ruptures."""
    n = z['hist'].shape[1]
    out = [np.empty(n) for _ in qs]
    for c0 in range(0, n, chunk):
        h = z['hist'][:, c0:c0 + chunk].astype(np.float64)
        tot = h.sum(0)
        c = np.cumsum(h, 0) / tot
        cols = np.arange(h.shape[1])
        for o, q in zip(out, qs):
            k = np.argmax(c >= q, axis=0)
            prev = np.where(k > 0, c[np.maximum(k - 1, 0), cols], 0.0)
            frac = np.clip((q - prev) / np.maximum(h[k, cols] / tot, 1e-300), 0, 1)
            lo = float(z['hist_lo']) + (k - 1) * float(z['hist_w'])
            o[c0:c0 + chunk] = np.where(k == 0, 0.0, 10.0 ** (lo + frac * float(z['hist_w'])))
    return out


# ---- transfer-move directions (used by gibbs.py --transfers and its self-test) ------------------------------------
def make_dirs(G, dirs):
    """dirs: list of (indices, values).  Returns the arrays gibbs.py needs, including u = G v for each direction."""
    G = sp.csc_matrix(G)
    d_ptr = np.zeros(len(dirs) + 1, np.int64)
    d_ptr[1:] = np.cumsum([len(i) for i, _ in dirs])
    d_idx = np.concatenate([np.asarray(i, np.int64) for i, _ in dirs]) if dirs else np.zeros(0, np.int64)
    d_val = np.concatenate([np.asarray(v, np.float64) for _, v in dirs]) if dirs else np.zeros(0)
    V = sp.csc_matrix((d_val, d_idx, d_ptr), shape=(G.shape[1], len(dirs)))
    U = sp.csc_matrix(G @ V)
    U.sort_indices()
    uu = np.asarray(U.multiply(U).sum(0)).ravel()
    return dict(d_ptr=d_ptr, d_idx=d_idx, d_val=d_val, u_ptr=U.indptr.astype(np.int64),
                u_row=U.indices.astype(np.int32), u_val=U.data.astype(np.float64), uu=uu)
