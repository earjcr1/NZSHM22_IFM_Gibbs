#!/usr/bin/env python3
"""Rates by magnitude: log10 of each rupture's posterior mean rate against its magnitude bin.

    python plot_rate_magnitude.py VECTORS[:LABEL] [VECTORS[:LABEL] ...] [--problem cru_clean.npz] [--out FIGURE]
                                  [--lowest-bin 6.8] [--bin-width 0.1] [--diag-floor -10] [--y-bottom -12]
                                  [--bins-block MFD] [--slip-block S] [--reference RATES[:LABEL]]

VECTORS is a result set's rate vectors as the notebook writes them (<prior folder>/rate_vectors, with or without
.npz); their `mean` column is each rupture's posterior mean rate, pooled over the replicates. VECTORS may also be a
single model's, such as the best fit that preliminaries.py writes (nnls_vectors.npz); when every result set is one,
the labels speak of rates rather than posterior means. Several result sets
give panels side by side on one rate axis (to compare priors, say), each rupture at the same magnitude in every
panel. LABEL names a panel; by default it is the rate vectors' folder (the prior).

Magnitudes: a rupture's magnitude is known only to its bin, the magnitude-bin row it appears in. The bin rows are
taken as consecutive bins of --bin-width (0.1) in their original row order, the lowest one left after cleaning being
--lowest-bin (6.80-6.90 for the NZSHM22 inputs, whose lower bins hold only the penalised ruptures). A bin that
cleaning removed (no ruptures left) leaves a gap. Within its bin each rupture is drawn at a random magnitude, only to
spread the points. A check prints how the median number of subsections per rupture changes from bin to bin; it should
rise with magnitude if the bins are in order.

Axes: the magnitude axis follows the bins; the rate axis is fixed for the problem by its targets and its best fit (from
--y-bottom, 1e-12 by default, up to the largest of the bin targets, the best fit's rates and its bin totals; the best fit
from prelim_results.npz next to --problem), so that every model's figure for one problem has the same axes; without a
best fit, the rate axis follows what is plotted. Rates above the axis sit on its top edge. The bottom panel's axis, each
bin's total over its target, is fixed the same way, by three of the largest bin uncertainty either side of 1 and the best
fit's ratios; ratios beyond it sit on its edges as triangles.

Marks: a dot per rupture at log10 of its mean rate, those below the axis (including exactly 0) on its bottom edge; a dashed line at the slab floor, 10^--diag-floor (1e-10, the notebook's FLOOR; a mean below it is a
rupture switched on in only some draws); a line across each bin at its target total rate R_j (with the
notebook's soft top, also every rupture's soft upper limit); and a dot for the bin's total
of the means, which is the posterior mean of the bin's total. Penalised ruptures (rate 0 by construction) are left
out. Below, a shorter panel shows each bin's total over its target, with the target at 1 and the band within one
uncertainty of it (at the level the likelihood gives the bins, MFD_UNCERTAINTY), where a bin total's posterior spread is
visible: when the runs that made the rate vectors sit next to them (<prior folder>/main_rep0.npz, main_rep1.npz, ...,
as the notebook writes them), the predictions they recorded for every draw give each bin total's posterior 16-84%
range, drawn as a bar in both panels (in the upper one, at the inputs' uncertainty level, mostly hidden by the dot; a
bar that reaches an axis continues beyond it). A single model's rate vectors (a best fit) have no spread.

Each panel's subtitle gives the model's chi-squared over the magnitude-bin rows, as the likelihood weights them.

Writes FIGURE (default: fig_rate_magnitude.png next to the first rate vectors) and, as its table view, the same name
with .txt: the chi-squared, then per bin, the number of ruptures, the target, the total of the means and their ratio,
the bin total's posterior 16%, 50% and 84% points (for all bins, the total rate's), the 10%, 50% and 90%
points and the largest of log10 of the mean rates, and how many lie below the floor; then, per bin, how many ruptures
have a mean rate below the floor (including 0), in each decade from the floor up to 1e-2, and at 1e-2 or above, so
that every rupture is counted once. Means in the lowest decades come from ruptures switched on in few draws, so their
counts depend on run length.

Kept draws: when the rate vectors hold the kept draws that select_draws.py adds (REPRESENTATIVES above 0, the
notebook's default; about 3,000), each one's bin totals are drawn as x's spread across their bins in both panels, in
place of the 16-84% bars, faint, so that where the draws gather shows darkest (cru_common.draw_xs; on the upper
panel's axis mostly behind the dot, those beyond the lower panel's axis on its edges). Their predictions are read from
those the runs recorded (cru_common.kept_predictions; one draw per run is recomputed from its rates as a check), and
without kept draws, or if the runs do not match them, the bars are drawn instead; the tables keep the 16%, 50% and 84%
points over every recorded draw.

Reference: --reference RATES[:LABEL] marks another model's bin totals on every panel as black squares, beside each bin's
own total, such as the model's own OpenSHA solution, its solution/rates.csv (the notebook passes it when DATA_DIR holds
the solution folder); LABEL defaults to the solution folder's name (shortened when long). The table view adds its bin totals and their ratios
to the targets. Its rates on ruptures that cleaning removed are left out of its totals, and the table says how much.
"""
import argparse
import os
import textwrap

import numpy as np
from scipy.stats import spearmanr

from cru_common import frozen_axes
from cru_common import (best_fit_rates, darker, draw_xs, FIG_MAX_DRAWS, kept_draws, kept_predictions, legend_above, legend_height,
                        load_problem, magnitude_bins, reference_list, REF_OFFSETS, run_predictions, run_config, figure_settings, settings_lines,
                        gr_curves, gr_joint_misfit, gr_run_draws, gr_tau_label)

SURFACE, INK, INK2, MUTED, GRID, AXIS, BAND = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#ebeae5'
BLUE, ORANGE = '#0060c0', '#0060c0'          # the ruptures and the bin totals, one blue, rgb(0, 96, 192) (the user's choice,
                                             # 2026-11-25, after rgb(0, 128, 223) briefly; before: '#2a78d6' and the bin totals '#08519c', ColorBrewer Blues'
                                             # second darkest, from 2026-11-23; '#eb6834', orange, before that)
REF = INK                                    # the reference model's marks: black, apart from every series colour
CURVE = '#2f9e78'                            # MFD_GR_TAU: the drawn G-R curves (median line, 16-84% band)
MINUS = '−'


def parse_set(s):
    """VECTORS[:LABEL] -> (path of the .npz, label)."""
    path, label = s, None
    if ':' in s:
        head, tail = s.rsplit(':', 1)
        if tail and '/' not in tail and os.sep not in tail:
            path, label = head, tail
    base = path[:-4] if path.endswith(('.npz', '.csv')) else path
    return base + '.npz', label or os.path.basename(os.path.dirname(os.path.abspath(base))) or base


def draw_settings(ax, tab, y, size=7.5):
    """The run's settings above a panel, in place of its label: names (muted) over values, the last line y points above."""
    rows = [r for pair in tab for r in pair]
    for k, text in enumerate(rows):
        ax.annotate(text, (0, 1), xycoords='axes fraction', xytext=(0, y + (len(rows) - 1 - k) * size * 1.4),
                    textcoords='offset points', va='bottom', fontsize=size, family='monospace',
                    color=MUTED if k % 2 == 0 else INK)


def log_label(v):
    return f'{v:g}'.replace('-', MINUS)


def scatter_edges(ax, x, v, lo, hi, kw, kw_edge):
    """Points within lo-hi at their values; those beyond, on the axis's edge as triangles (down below, up above)."""
    low, high = v < lo, v > hi
    mid = ~(low | high)
    ax.scatter(x[mid], v[mid], **kw)
    for sel, at, mk in ((low, lo, 'v'), (high, hi, '^')):
        if sel.any():
            ax.scatter(x[sel], np.full(int(sel.sum()), at), marker=mk, clip_on=False, linewidths=0, **kw_edge)


def main():
    ap = argparse.ArgumentParser(description='Rates by magnitude (see the module docstring).')
    ap.add_argument('sets', nargs='+', metavar='VECTORS[:LABEL]', help='rate vectors (<prior folder>/rate_vectors)')
    ap.add_argument('--problem', default='cru_clean.npz', help='the cleaned problem (default cru_clean.npz)')
    ap.add_argument('--axes', default='auto', help="frozen axes: 'auto' (data/figure_axes_*.json for this problem, if one matches), 'none', or a file")
    ap.add_argument('--out', default=None, help='figure (default: fig_rate_magnitude.png next to the first rate vectors)')
    ap.add_argument('--lowest-bin', type=float, default=6.8, help='lower magnitude edge of the lowest bin row left after '
                    'cleaning (default 6.8)')
    ap.add_argument('--bin-width', type=float, default=0.1, help='magnitude width of every bin (default 0.1)')
    ap.add_argument('--diag-floor', type=float, default=-10.0, help='log10 of the slab floor, drawn as a dashed line, and '
                    'the cutoff the tables count means below (default -10; the notebook passes FLOOR)')
    ap.add_argument('--y-bottom', type=float, default=-12.0, help='log10 of the rate axis\'s bottom (default -12; at least '
                    'half a decade below --diag-floor); means below it, 0 included, sit on its bottom edge')
    ap.add_argument('--bins-block', default='MFD')
    ap.add_argument('--nzshm-bins', default=None, metavar='PROBLEM',
                    help='MFD_GR runs cleaned before November 19th, 2026: a cleaned problem of the same inputs without MFD_GR, '
                         'whose bin rows give the NZSHM22 bins\' uncertainties for the comparison line (later problems carry '
                         'them, mfd_in_rel)')
    ap.add_argument('--slip-block', default='S')
    ap.add_argument('--reference', action='append', default=None, metavar='RATES[:LABEL]', help="another model's rates, "
                    "whose bin totals to mark on every panel, such as the model's OpenSHA solution (its solution/rates.csv), "
                    "or rate vectors; up to two (give it twice: the second a red diamond)")
    ap.add_argument('--config', default=None, help="the run's workflow_config.json, whose settings (SLIP_SECTIONS to "
                    "FLOOR) replace the label of a single result set (default: the one next to --problem, if any; "
                    "'none': the label)")
    a = ap.parse_args()
    sets = [parse_set(s) for s in a.sets]
    out = a.out or os.path.join(os.path.dirname(sets[0][0]) or '.', 'fig_rate_magnitude.png')
    floor, w = float(a.diag_floor), float(a.bin_width)

    P = load_problem(a.problem)
    frozen_axes(P, a.axes, a.out, 'fig_rate_magnitude.png')
    Gr = P['G'].tocsr()
    n = Gr.shape[1]
    keep_c = np.asarray(P['keep_cols'])
    rows, R, orig, lo = magnitude_bins(P, a.bins_block, a.lowest_bin, w)
    B = len(rows)
    bin_of = np.asarray((Gr[rows] != 0).astype(np.int8).argmax(0)).ravel()      # each rupture is in exactly one bin
    coef = np.array([Gr.data[Gr.indptr[r]] for r in rows])   # each bin row: 1 / its uncertainty, for every rupture in it
    rel = 1.0 / P['d'][rows]                         # each bin's relative uncertainty, as the likelihood weighs it
    rng_name = lambda k: f'{lo[k]:.2f}-{lo[k] + w:.2f}'
    gaps = int(orig[-1] - orig[0] + 1 - B)
    head = [f'magnitude bins: {B} bin rows (original rows {orig[0]}-{orig[-1]}'
            + (f', {gaps} missing' if gaps else '') + f'), counted up from {rng_name(0)} in steps of {w:g}; '
            f'{n:,} ruptures, each drawn at a random magnitude within its bin']
    if a.slip_block in P['block_names']:
        srows = np.flatnonzero(P['block'] == P['block_names'].index(a.slip_block))
        nsub = np.asarray((Gr[srows] != 0).sum(0)).ravel()
        med = np.array([np.median(nsub[bin_of == k]) for k in range(B)])
        rho = spearmanr(np.arange(B), med)[0] if B > 2 and np.ptp(med) > 0 else np.nan
        head.append(f'order check: the median number of subsections per rupture goes from {med[0]:.0f} ({rng_name(0)}) to '
                    f'{med[-1]:.0f} ({rng_name(B - 1)}), rank correlation with magnitude {rho:+.2f}')
        if not rho > 0.5:
            head.append('WARNING: rupture sizes do not rise with the bins\' original order; check the bin order, '
                        '--lowest-bin and --bin-width before reading magnitudes off this figure')
    else:
        head.append(f'order check skipped: no row block named {a.slip_block!r}')

    cfg_ = run_config(a.config, a.problem) or {}
    from cru_common import misfit_log_weight, misfit_parts, misfit_text as misfit_text_
    misfit_text = lambda c_, *a_, **k_: c_ if isinstance(c_, str) else misfit_text_(c_, *a_, **k_)   # MFD_GR: text as it is
    mmode = cfg_.get('mfd_misfit') or 'gaussian'
    mlog = mmode != 'gaussian'                         # the bins scored in log10 (gibbs.py --mfd-misfit log10, gaussian+log10)
    b_m = misfit_log_weight(mmode)
    s_log = np.log10(1.0 + 1.0 / P['d'][rows])         # s_j = log10(1 + sigma_j / R_j), as gibbs.py has it

    mpdf = mmode == 'pdf' and P.get('mfd_pdf_th') is not None   # MFD_GR: each bin scored by its own PDF in log rate
    if mpdf:
        from paleo_misfit import site_misfit
        sd_pdf = R / P['d'][rows]                      # each bin row's sigma (R_j / d_j): rate = y sigma_j
        nz_rel = nz_R = None                           # the NZSHM22 bins' sigma / target and targets, to compare with the runs
        if P.get('mfd_in_rel') is not None and P.get('mfd_in_R') is not None:   # scored without MFD_GR (MISFIT_MFD 'half')
            nz_rel, nz_R = np.asarray(P['mfd_in_rel'], float)[rows], np.asarray(P['mfd_in_R'], float)[rows]
        elif a.nzshm_bins:
            P0 = load_problem(a.nzshm_bins)
            r0, R0, o0, _ = magnitude_bins(P0, a.bins_block, a.lowest_bin, w)
            if not np.array_equal(np.asarray(o0), np.asarray(orig)):
                raise SystemExit(f'--nzshm-bins {a.nzshm_bins}: its bins are not this problem\'s (other inputs?)')
            if P0.get('mfd_pdf_th') is not None:
                raise SystemExit(f'--nzshm-bins {a.nzshm_bins}: a problem cleaned with MFD_GR; give one without it')
            nz_rel, nz_R = 1.0 / np.asarray(P0['d'], float)[r0], np.asarray(R0, float)
        if nz_rel is not None and not np.all(np.isfinite(nz_rel) & (nz_rel > 0) & np.isfinite(nz_R) & (nz_R > 0)):
            nz_rel = None

    def bins_fit(m_, y_extra=None):
        """The misfit over the bin rows as the likelihood scores them, (1 - b) x the Gaussian + b x
        (log10(total / R_j) / s_j)^2, and its two parts (cru_common.misfit_parts); with MFD_GR's PDFs, -2 ln of each bin's
        density in log rate, from its minimum (as text)."""
        y_ = Gr[rows] @ m_ + (0.0 if y_extra is None else y_extra)   # y_extra: a reference's removed ruptures
        if mpdf:
            with np.errstate(divide='ignore'):
                mis_ = sum(float(site_misfit(P['mfd_pdf_th'][r_], P['mfd_pdf_best'][r_], np.log(max(y_[k] * sd_pdf[k], 1e-300)), 'log'))
                           for k, r_ in enumerate(rows))
            if nz_rel is None:
                return f'its misfit by the bins\' own PDFs (MFD_GR) {mis_:.1f}'
            tp_ = y_ * sd_pdf                         # the bin totals, per year
            with np.errstate(divide='ignore'):
                mp_ = misfit_parts(((tp_ - nz_R) / (nz_rel * nz_R)) ** 2,
                                   (np.log10(np.maximum(tp_, 0.0) / nz_R) / np.log10(1.0 + nz_rel)) ** 2, 0.5)
            nm_ = lambda v: 'inf' if not np.isfinite(v) else f'{v:.0f}' if abs(v) >= 100 else f'{v:.1f}'
            return (f'MFD_GR PDFs {mis_:.1f}; NZSHM22 bins ½/½ χ² {nm_(mp_["total"])} (linear {nm_(mp_["lin"])}, '
                    f'log10 {nm_(mp_["log"])})')
        with np.errstate(divide='ignore'):
            lg_ = (np.log10(np.maximum(y_, 0.0) / P['d'][rows]) / s_log) ** 2
        return misfit_parts((y_ - P['d'][rows]) ** 2, lg_, b_m)

    data = []
    for path, label in sets:
        z = np.load(path)
        m_all = np.asarray(z['mean'], np.float64)
        n_raw = P['raw_shape'][1] if P.get('raw_shape') else len(m_all)
        if len(m_all) != n_raw or keep_c.max() >= len(m_all):
            raise SystemExit(f'{path} has {len(m_all)} ruptures; the problem {a.problem} has {n_raw} (another problem?)')
        pen = int(np.sum(z['penalised'])) if 'penalised' in z.files else n_raw - n
        m = m_all[keep_c]
        tot = np.bincount(bin_of, weights=m, minlength=B)
        model = str(z['model']) if 'model' in z.files else ''          # a single model (a best fit): no spread
        T, used = (None, []) if model else run_predictions(os.path.dirname(path) or '.', rows, Gr.shape[0], coef)
        q = np.percentile(np.c_[T, T.sum(1)], [16, 50, 84], axis=0) if T is not None else None   # bin totals, then all
        K, kidx = (None, None) if model else kept_draws(z, FIG_MAX_DRAWS)
        Xk = None if K is None else kept_predictions(os.path.dirname(path) or '.', kidx, rows, Gr.shape[0], coef,
                                                      check=(Gr[rows], K, keep_c))   # the kept draws' bin totals
        del K
        grq = None                                   # MFD_GR_TAU: the drawn G-R curves' 16/50/84% per bin, and their b and s m
        if not model and P.get('mfd_gr_shape') is not None:
            b_d, l_d, tau_d = gr_run_draws(os.path.dirname(path) or '.')
            if b_d is not None:
                grq = dict(q=np.percentile(gr_curves(P, rows, b_d, l_d), [16, 50, 84], axis=0), tau=tau_d,
                           b_med=float(np.median(b_d)), l_med=float(np.median(l_d)),
                           b=np.percentile(b_d, [5, 50, 95]), sm=np.percentile(np.exp(l_d), [5, 50, 95]))
                head.append(f'{label or path}: the drawn G-R curves (MFD_GR_TAU {gr_tau_label(tau_d)}): b {grq["b"][1]:.3f} '
                            f'(5-95% {grq["b"][0]:.3f}-{grq["b"][2]:.3f}), s m {grq["sm"][1]:.3f} ({grq["sm"][0]:.3f}-'
                            f'{grq["sm"][2]:.3f}); per bin, the curve\'s median over its target: '
                            + ' '.join(f'{v:.2f}' for v in grq['q'][1] / R))
        data.append(dict(path=path, label=label, m=m, tot=tot, below=m < 10.0 ** floor, pen=pen, q=q, used=used, gr=grq,
                         ndraws=0 if T is None else len(T), xs=Xk,
                         chi2=bins_fit(m),                # over the bin rows, as the likelihood scores them
                         model=model))
    single = all(D['model'] for D in data)           # single models (a best fit): rates, not posterior means
    mean_ = '' if single else 'mean '
    refs = reference_list(a.reference, P)            # other models' bin totals, marked on every panel (up to two)
    for ref in refs:
        y_rm = ref['y_out'][rows]                    # its rates on the ruptures cleaning removed, in the bin rows
        ref['tot'] = np.bincount(bin_of, weights=ref['m'], minlength=B) + y_rm / coef
        ref['chi2'] = bins_fit(ref['m'], y_rm)
    for D in data:                                   # MFD_GR_TAU: the bins' misfit as the run scored them, about the curve
        if D.get('gr') is not None:                  # of the draws' median b and level (the reference's about the same)
            gq_ = D['gr']
            sj = lambda m_, y_x=0.0: float(gr_joint_misfit(P, rows, Gr[rows] @ m_ + y_x, gq_['b_med'], gq_['l_med'], gq_['tau']))
            D['chi2'] = f'its misfit about the drawn G-R curves\' median (MFD_GR_TAU {gr_tau_label(gq_["tau"])}) {sj(D["m"]):.1f}'
            for ref in refs:
                ref['chi2'] = f'its misfit about the same curve {sj(ref["m"], ref["y_out"][rows]):.1f}'
    settings = figure_settings(a.config, a.problem, ' / '.join(D['model'] or 'posterior mean' for D in data))   # every
    # setting, whatever its value, so that every figure's table, and so its panels, have the same size
    if settings:
        head.append('settings: ' + ', '.join(f'{n} {v}' for n, v in settings))

    # table view
    clip = lambda v: f'<{floor:g}' if v <= floor else f'{v:.2f}'
    dec = [floor] + [float(e) for e in range(int(np.floor(floor)) + 1, -1)]      # decade edges: the floor, ..., 1e-2
    dlab = [f'<1e{floor:g}'] + [f'1e{e:g}' for e in dec[:-1]] + [f'>=1e{dec[-1]:g}']
    dw = max(6, max(len(s) for s in dlab)) + 1
    lines = list(head)
    for ref in refs:
        lines += ['', f'reference: {ref["label"]} ({ref["path"]}): its misfit over the {B} magnitude-bin rows ({mmode}), '
                  f'{misfit_text(ref["chi2"])}; bin totals; total rate {ref["tot"].sum():.4g} '
                  f'against targets totalling {R.sum():.4g}' + (f'; {ref["note"]}' if ref['note'] else ''),
                  f'{"bin":<11s} {"target R_j":>11s} {"total":>11s} {"ratio":>6s}']
        for k in range(B):
            lines.append(f'{rng_name(k):<11s} {R[k]:11.3e} {ref["tot"][k]:11.3e} {ref["tot"][k] / R[k]:6.3f}')
    for D in data:
        Lm = np.log10(np.maximum(D['m'], 10.0 ** floor))
        spread = (f'posterior spread of each bin total from the {D["ndraws"]} draws recorded by {", ".join(D["used"])}'
                  if D['q'] is not None else f'{D["model"]}: a single model, so no posterior spread' if D['model']
                  else 'no runs found next to the rate vectors, so no posterior spread')
        if D['xs'] is not None:
            spread += f'; the x\'s: the {len(D["xs"])} kept draws\' bin totals (select_draws.py)'
        lines += ['', f'{D["label"]} ({D["path"]}): the {"model" if single else "mean model"}\'s misfit over the {B} '
                  f'magnitude-bin rows, as the likelihood weights them ({mmode}), {misfit_text(D["chi2"])}; {D["pen"]:,} ruptures removed in cleaning '
                  f'(penalised, or left out by a filter: rate 0 here) not shown; {spread}',
                  f'{"bin":<11s} {"ruptures":>8s} {"target R_j":>11s} {"total" if single else "total of means":>14s} {"ratio":>6s} '
                  f'{"total: 16%":>11s} {"50%":>10s} {"84%":>10s} '
                  f'{"log10 rate: 10%" if single else "log10 mean: 10%":>16s} {"50%":>7s} {"90%":>7s} {"max":>7s} '
                  f'{"below " + f"1e{floor:g}":>12s}']
        for k in list(range(B)) + [None]:
            sel = bin_of == k if k is not None else np.ones(n, bool)
            tgt = R[k] if k is not None else R.sum()
            tt = D['tot'][k] if k is not None else D['tot'].sum()
            q = np.percentile(Lm[sel], [10, 50, 90])
            qt = (f'{D["q"][0, B if k is None else k]:11.3e} {D["q"][1, B if k is None else k]:10.3e} '
                  f'{D["q"][2, B if k is None else k]:10.3e}' if D['q'] is not None else f'{"-":>11s} {"-":>10s} {"-":>10s}')
            lines.append(f'{(rng_name(k) if k is not None else "all"):<11s} {int(sel.sum()):8d} {tgt:11.3e} {tt:14.3e} '
                         f'{tt / tgt:6.3f} {qt} {clip(q[0]):>16s} {clip(q[1]):>7s} {clip(q[2]):>7s} {clip(Lm[sel].max()):>7s} '
                         f'{int(D["below"][sel].sum()):12d}')
        with np.errstate(divide='ignore'):                # a mean of 0 is below the floor
            idx = np.where(D['below'], 0, np.maximum(np.digitize(np.log10(D['m']), dec), 1))
        cnt = np.bincount(bin_of * len(dlab) + idx, minlength=B * len(dlab)).reshape(B, len(dlab))
        what = 'rates' if single else 'means'
        lines += ['', f"ruptures by decade of {mean_}rate (each column counts the {what} from its value up to the next one's; "
                      f"<1e{floor:g} includes {what} of exactly 0):",
                  f'{"bin":<11s}' + ''.join(f'{s:>{dw}s}' for s in dlab)]
        for k in list(range(B)) + [None]:
            c = cnt[k] if k is not None else cnt.sum(0)
            lines.append(f'{(rng_name(k) if k is not None else "all"):<11s}' + ''.join(f'{int(v):{dw}d}' for v in c))
    text = '\n'.join(lines)
    print(text)

    # figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    g = np.random.default_rng(0)                      # the same spread for every panel, and on every run
    x = lo[bin_of] + w * g.uniform(0.08, 0.92, n)
    jy = g.uniform(-0.28, 0.28, n)
    nn = best_fit_rates(a.problem)                   # the best fit fixes the axes, the same for every model
    fixed = nn is not None and len(nn) == n
    if fixed:
        nn_tot = np.bincount(bin_of, weights=nn, minlength=B)
        top = np.log10(max(R.max(), nn.max(), nn_tot.max()))
        r_lo, r_hi = min(1 - 3 * rel.max(), (nn_tot / R).min()), max(1 + 3 * rel.max(), (nn_tot / R).max())
    else:                                            # cleaned without the best fit: the axes follow what is plotted
        top = max(np.log10(max(D['m'].max(), D['tot'].max(), R.max())) for D in data)
        for ref in refs:
            if ref['tot'].max() > 0:
                top = max(top, np.log10(ref['tot'].max()))
        shown = np.concatenate([D['tot'] / R for D in data] + [D['q'][k, :B] / R for D in data if D['q'] is not None
                                                               for k in (0, 2)] + [ref['tot'] / R for ref in refs])
        r_lo, r_hi = min(1 - 3 * rel.max(), shown.min()), max(1 + 3 * rel.max(), shown.max())
    top = np.ceil(2.0 * (top + 0.25)) / 2.0
    bottom = min(float(a.y_bottom), floor - 0.5)     # the rate axis from 1e-12, the slab floor drawn across it
    any_low = any((D['m'] < 10.0 ** bottom).any() for D in data)   # means below the axis (0 included): on its edge
    cap = top - 0.06                                 # rates above the axis sit on its top edge
    lg = lambda v: np.minimum(np.log10(v), cap)
    pad = 0.05 * (r_hi - r_lo)                       # the lower panel: each bin's total over its target
    r_lo, r_hi = max(0.0, r_lo - pad), r_hi + pad
    r_edge, r_top = r_lo + 0.4 * pad, r_hi - 0.4 * pad   # where ratios beyond its axis sit
    kx = any(D['xs'] is not None for D in data)          # the kept draws' bin totals, as x's
    bars = any(D['q'] is not None and D['xs'] is None for D in data)
    k_panels = len(data)
    fig_w = 8.6 if k_panels == 1 else 0.6 + 6.3 * k_panels
    tab = settings_lines(settings) if settings else None
    title_pt = 18.0 if tab and k_panels > 1 else 0.0     # several panels: the settings once, above each panel's title
    more_top = (max(0.0, 2 * len(tab) * 10.5 - 10.0) + title_pt) / 72 if tab else 0.0   # room for the settings table
    pens = sorted({D['pen'] for D in data})
    foot = textwrap.fill('Bins counted up in the bin rows original order. Lower panel: each bin\'s total over its target, '
                         'with the band within one uncertainty of it, at the level the likelihood gives the bins'
                         + ('; bars: the posterior 16–84% of each bin total (one that reaches an axis continues beyond it)'
                            if bars else '')
                         + ('; x\'s: each kept draw\'s bin totals, faint, so that where the draws gather shows darkest '
                            '(on the upper panel\'s axis mostly behind the dot; those beyond the lower one\'s sit on its '
                            'edges)' if kx else '') + '. '
                         + ('Axes fixed by the targets and the best fit, the same for every model of these inputs.'
                            if fixed else ''), int(15.5 * fig_w), break_on_hyphens=False)   # (2026-12-02, the user's
    # request: the ruptures removed in cleaning no longer named here; the table view keeps the count)
    n_h = 5 + int(bars) + int(kx) + 2 * len(refs) + int(any_low) + int(any(D.get('gr') is not None for D in data))
    lc = n_h if n_h <= 4 else 2 if k_panels == 1 else 3          # columns: two under a single panel
    more = 0.168 * max(1, foot.count('\n'))           # room for the footnote, two lines at least, in inches
    leg_pt = legend_height(9, 2 if k_panels == 1 else 3) + 6   # room for the fullest legend (9 with MFD_GR_TAU's curves), whichever entries this
                                                         # one has, so that the panels keep their size
    sub_pt = 24.0 + 12.0 * max(0, len(refs) - 1)         # the subtitle's extra lines: each model's misfit on a line of its own (room for one reference's, with or without it; a line more for a second)
    titled = k_panels > 1 or bool(tab)                   # a panel title (each panel's label) only with several panels
    # (2026-12-02, the user's request: a single panel's label repeated the figure's own; with the settings table there is
    # none either way); the room it and the footnote's last sentence took goes to the rate axes, the figure the same size
    more_old = 0.168 * max(1, foot.count('\n') + 1)
    top_in, ratio_in, gap_in, main_in, bot_in = (0.9 - (0 if titled else 0.28)) + more_top + (leg_pt + sub_pt) / 72, 1.3, 0.22, 3.9, 0.78 + more   # in inches
    main_in += (0 if titled else 0.28) + (more_old - more)
    H = top_in + ratio_in + gap_in + main_in + bot_in
    fig, axs = plt.subplots(2, k_panels, figsize=(fig_w, H), sharex='col', sharey='row', squeeze=False,
                            gridspec_kw=dict(height_ratios=[main_in, ratio_in]), facecolor=SURFACE)
    edges = lo[0] + w * np.arange(int(round((lo[-1] + w - lo[0]) / w)) + 1)
    majors = [e for e in edges if abs(round(e * 10) % 2) < 1e-9 or w != 0.1]
    for ax, ar, D in zip(axs[0], axs[1], data):   # the rates above, each bin's total over its target below
        for a_ in (ar, ax):
            a_.set_facecolor(SURFACE)
            for s in ('top', 'right'):
                a_.spines[s].set_visible(False)
            for s in ('left', 'bottom'):
                a_.spines[s].set_color(AXIS)
                a_.spines[s].set_linewidth(0.5)
            a_.grid(True, which='both', axis='x', color=GRID, lw=0.5, zorder=0)
            a_.grid(True, which='major', axis='y', color=GRID, lw=0.5, zorder=0)
            a_.tick_params(colors=AXIS, labelcolor=INK2, labelsize=8.5, which='both', length=3, width=0.5)
        ax.set_xticks(edges, minor=True)
        ax.set_xticks(majors)
        ax.set_xticklabels([f'{e:.1f}' for e in majors])
        ax.tick_params(labelbottom=False)
        ax.set_xlim(lo[0] - 0.4 * w, lo[-1] + 1.4 * w)
        ax.set_ylim(bottom, top)
        ax.axhline(floor, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1.5)   # the slab floor
        with np.errstate(divide='ignore'):
            ym = np.where(D['m'] > 0, np.log10(np.maximum(D['m'], 1e-300)), -np.inf)
        low = ym < bottom                            # below the axis, 0 included: on its bottom edge
        ax.scatter(x[~low], np.minimum(ym[~low], cap), s=3.5, c=BLUE, alpha=0.25, linewidths=0, zorder=2)
        if low.any():
            ax.scatter(x[low], np.full(int(low.sum()), bottom), s=3.5, c=BLUE, alpha=0.25, linewidths=0, zorder=2,
                       clip_on=False)
        for ref in refs:                             # each reference's own rupture rates (2026-12-02, the user's request):
            vis = ref['m'] >= 10.0 ** bottom             # small squares at each rupture's x, those on the axis only
            ax.scatter(x[vis], np.minimum(np.log10(ref['m'][vis]), cap), s=3.6 if ref['k'] == 0 else 3.1, marker=ref['marker'],
                       c=ref['ink'], linewidths=0, alpha=0.85, zorder=2.4)
        ax.hlines(np.log10(R), lo + 0.06 * w, lo + 0.94 * w, colors=INK, lw=1.0, zorder=3)
        if D.get('gr') is not None:                  # MFD_GR_TAU: the drawn G-R curves, 16-84% and median, on both panels
            xc, gq = lo + 0.5 * w, D['gr']['q']
            ax.fill_between(xc, lg(gq[0]), lg(gq[2]), color=CURVE, alpha=0.18, lw=0, zorder=2.6)
            ax.plot(xc, lg(gq[1]), color=CURVE, lw=1.4, zorder=2.7)
            ar.fill_between(xc, np.clip(gq[0] / R, r_lo, r_hi), np.clip(gq[2] / R, r_lo, r_hi), color=CURVE, alpha=0.18,
                            lw=0, zorder=2.6)
            ar.plot(xc, np.clip(gq[1] / R, r_lo, r_hi), color=CURVE, lw=1.4, zorder=2.7)
        if D['xs'] is not None:                      # each kept draw's bin totals, spread across the bin
            jx = lo + w * np.random.default_rng(0).uniform(0.2, 0.8, D['xs'][:, :B].shape)
            draw_xs(ax, jx, lg(np.maximum(D['xs'][:, :B], 10.0 ** bottom)), ORANGE, zorder=3.5, alpha=0.1)
            draw_xs(ar, jx, np.clip(D['xs'][:, :B] / R, r_lo, r_hi), ORANGE, zorder=3.5, alpha=0.1)
        elif D['q'] is not None:                     # posterior 16-84% of each bin total; on this axis mostly behind the dot
            ax.vlines(lo + 0.5 * w, lg(np.maximum(D['q'][0, :B], 10.0 ** bottom)),
                      lg(np.maximum(D['q'][2, :B], 10.0 ** bottom)), colors=ORANGE, alpha=0.5, lw=2.2, zorder=3.5)
        ok = D['tot'] > 0
        ax.scatter(lo[ok] + 0.5 * w, lg(D['tot'][ok]), s=30, c=ORANGE, edgecolors=SURFACE, linewidths=1.0, zorder=4)
        for ref in refs:                             # each reference's bin totals, beside the bin's own and in front
            okr = ref['tot'] > 0
            ax.scatter(lo[okr] + REF_OFFSETS[ref['k']] * w, lg(ref['tot'][okr]), s=26 if ref['k'] == 0 else 24,
                       marker=ref['marker'], c=ref['ink'], edgecolors=SURFACE, linewidths=1.0, zorder=4.2)
        ar.set_ylim(r_lo, r_hi)                      # the lower panel: the same, over each bin's target
        ar.bar(lo + 0.5 * w, 2 * rel, bottom=1 - rel, width=0.88 * w, color=BAND, lw=0, zorder=0.5)
        ar.hlines(np.ones(B), lo + 0.06 * w, lo + 0.94 * w, colors=INK, lw=1.0, zorder=3)
        if D['q'] is not None and D['xs'] is None:
            ar.vlines(lo + 0.5 * w, np.clip(D['q'][0, :B] / R, r_lo, r_hi), np.clip(D['q'][2, :B] / R, r_lo, r_hi),
                      colors=ORANGE, alpha=0.5, lw=2.2, zorder=3.5)
        scatter_edges(ar, lo + 0.5 * w, D['tot'] / R, r_edge, r_top,
                      dict(s=30, c=ORANGE, edgecolors=SURFACE, linewidths=1.0, zorder=4), dict(s=30, c=ORANGE, zorder=4))
        for ref in refs:
            scatter_edges(ar, lo + REF_OFFSETS[ref['k']] * w, ref['tot'] / R, r_edge, r_top,
                          dict(s=26 if ref['k'] == 0 else 24, marker=ref['marker'], c=ref['ink'], edgecolors=SURFACE,
                               linewidths=1.0, zorder=4.2),
                          dict(s=26, c=ref['ink'], zorder=4.2))
        nb = int(D['below'].sum())
        nz = int((D['m'] == 0).sum())
        if tab and ax is axs[0][0]:                      # the settings once, above the first panel
            draw_settings(ax, tab, 20 + sub_pt + leg_pt + title_pt)
        if k_panels > 1:                                 # several panels: each one's title
            ax.set_title(D['label'], loc='left', color=INK, fontsize=11.5, fontweight='bold', pad=20 + sub_pt + leg_pt)
        ax.annotate(f'{"model" if single else "mean model"} over the {B} bins: {misfit_text(D["chi2"], fig=True)}\n'
                    + ''.join(f'{ref["label"]}: {misfit_text(ref["chi2"], fig=True)}\n' for ref in refs)
                    + f'{n:,} ruptures; ' + (f'{nb:,} with a mean below 1e{floor:g}' + (f', {nz:,} of them exactly 0' if nz else '')
                    if nb else f'every mean above 1e{floor:g}'),
                    (0, 1), xycoords='axes fraction', xytext=(0, 5), textcoords='offset points', va='bottom',
                    color=INK2, fontsize=8.5 if k_panels == 1 else 8)
        ar.set_xlabel(f'Magnitude bin (each rupture at a random magnitude within its {w:g} bin)', color=INK2, fontsize=9)
    ticks = list(range(int(np.ceil(bottom)), int(np.floor(top)) + 1))
    axs[0][0].set_yticks(ticks)
    axs[0][0].set_yticklabels([log_label(t) for t in ticks])
    axs[0][0].set_ylabel('log10 of the ' + ('' if single else 'posterior mean ') + 'rate (per year)', color=INK2, fontsize=9)
    axs[1][0].set_ylabel('bin total / target', color=INK2, fontsize=9)
    fig.align_ylabels(axs[:, 0])
    handles = [Line2D([], [], ls='none', marker='o', ms=4, mfc=BLUE, mec=BLUE, alpha=0.6, label=f'rupture: {mean_}rate'),
               Line2D([], [], color=INK, lw=1.0, label='bin target R_j (total rate)'),
               Line2D([], [], ls='none', marker='o', ms=6.5, mfc=ORANGE, mec=SURFACE, mew=1.0,
                      label='bin total' + ('' if single else ' of the means'))]
    if bars:
        handles.append(Line2D([], [], color=ORANGE, alpha=0.5, lw=2.2, label='posterior 16–84% of the bin total'))
    if kx:
        n_k = max(len(D['xs']) for D in data if D['xs'] is not None)
        handles.append(Line2D([], [], ls='none', marker='x', ms=4, mew=0.8, color=darker(ORANGE),
                              label=f'bin total of each of the {n_k:,} kept draws'))
    if any(D.get('gr') is not None for D in data):
        handles.append(Line2D([], [], color=CURVE, lw=1.4, label='drawn G-R curve: median, and 16–84% band (MFD_GR_TAU)'))
    for ref in refs:
        handles.append(Line2D([], [], ls='none', marker=ref['marker'], ms=6 if ref['k'] == 0 else 5.5, mfc=ref['ink'],
                              mec=SURFACE, mew=1.0, label=f'bin total of {ref["label"]}'))
        n_vis = int((ref['m'] >= 10.0 ** bottom).sum())
        handles.append(Line2D([], [], ls='none', marker=ref['marker'], ms=2.2, mfc=ref['ink'], mec=ref['ink'], alpha=0.85,
                              label=f'rupture: rate in {ref["label"]} ({n_vis:,} above 1e{bottom:g})'))
    handles.append(Patch(facecolor=BAND, edgecolor='none', label='lower panel: within one uncertainty of the target'))
    handles.append(Line2D([], [], color=MUTED, lw=0.9, ls=(0, (4, 3)), label=f'slab floor (1e{floor:g})'))
    if any_low:
        handles.append(Line2D([], [], ls='none', marker='o', ms=4, mfc=BLUE, mec=BLUE, alpha=0.6,
                              label=f'{mean_}rate below 1e{bottom:g}, including 0: on the bottom edge'))
    fig.suptitle(('Rate' if single else 'Posterior mean rate') + ' of each rupture, by magnitude', x=0.5 / fig_w + 0.01, ha='left',
                 color=INK, fontsize=13, fontweight='bold', y=1 - 0.15 / H)
    legend_above(fig, axs[0][0], [(h, h.get_label()) for h in handles], lc, 20 + sub_pt, labelcolor=INK2,
                 handlelength=2.0)                       # above the subtitle, below the settings
    fig.text(0.5, 0.072 / H, foot, ha='center', va='bottom', color=MUTED, fontsize=8, linespacing=1.4)
    fig.subplots_adjust(left=0.07 if k_panels > 1 else 0.75 / fig_w, right=0.985, top=1 - top_in / H, bottom=bot_in / H,
                        wspace=0.06, hspace=gap_in / ((main_in + ratio_in) / 2))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    with open(os.path.splitext(out)[0] + '.txt', 'w') as f:
        f.write(text + '\n')
    print(f'wrote {out} and {os.path.splitext(out)[0]}.txt')


if __name__ == '__main__':
    main()
