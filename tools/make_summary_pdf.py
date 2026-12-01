#!/usr/bin/env python3
"""A run's summary as a PDF: about a paragraph per step of the workflow, with the run's figures.

    python make_summary_pdf.py RUN_DIR [--prior spikeslab] [--out FILE] [--title TEXT]

RUN_DIR is a notebook run's folder (the notebook's RUN_DIR: cru_clean.npz, prelim_summary.txt and prelim.png at the
top, the best fit in nnls/, the runs, reports and figures in <prior>/). Every number in the text is read from the run's
own reports: workflow_config.json, prelim_summary.txt, each replicate's <run>_log.txt and <run>.npz,
convergence_report.txt, block_fit_report.txt, tables_report.txt, select_report.txt, solution_report.txt and the figures'
tables (fig_*.txt). A number a report does not give (an older run, or a step that was skipped) is shown as "n/a", and
the script lists those at the end; a figure that is missing is left out. Sentences that interpret a result (why chi2
sits below the fit check, whether the paleo rates are underpredicted, ...) are chosen from the numbers, not written in.

Sections: why the workflow (what NZSHM22's simulated annealing gives and does not: the range of rates the data allow,
whether its sparse solutions are warranted, and freedom from its settings; from Gerstenberger et al. 2022, 2024 and Page et al.
2014); the Gibbs sampler and why it suits the problem (exact single-rate updates, hard limits, on/off, log rate); other ways to
explore the model space (annealing, random-walk Metropolis, HMC/NUTS, the Neighbourhood Algorithm, ensemble samplers,
parallel tempering, analytic posteriors), with references; then, for the run: inputs and configuration (the settings table); cleaning and diagnostics (prelim.png); the best
fit (nnls/'s three fit figures); the model (prior, likelihood, and the constraints and soft terms the run used: the band
or positivity, the soft band, the monotonic MFD, the plate rate, the summed slip rates); sampling; convergence (per
replicate); the fit to the data (the row-block table, and the terms recorded apart from chi2: the soft band's and the
summed slip rates'); posterior tables and representative models; the posterior's fit, data type by data
type (the three fit figures); faults one by one (plot_slip_sections.py's figures, on landscape pages); the OpenSHA
output; points to keep in mind. Each figure carries a numbered caption and its file name.

Writes FILE (default: RUN_DIR/workflow_summary.pdf). Needs reportlab (pip install reportlab), which the rest of the
workflow does not, and the DejaVu Sans fonts that ship with matplotlib (for chi, sigma and the like).
"""
import argparse
import glob
import json
import math
import os
import re

import numpy as np

MISSING = []
BODY_PT, BODY_LEAD = float(os.environ.get('SUMMARY_PT', 11.0)), float(os.environ.get('SUMMARY_LEAD', 16.5))   # body text


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        MISSING.append(os.path.basename(path))
        return ''


def grab(text, pattern, what, conv=float, groups=None, flags=re.S | re.M):
    """The pattern's group 1 (or the given groups) converted, or None, noting what is missing."""
    m = re.search(pattern, text, flags)
    if not m:
        MISSING.append(what)
        return None if groups is None else [None] * len(groups)
    if groups is None:
        return conv(m.group(1).replace(',', ''))
    return [conv(m.group(g).replace(',', '')) for g in groups]


def fmt(v, spec='{:,.0f}'):
    return 'n/a' if v is None else spec.format(v).replace('-', '\u2212')    # a true minus sign


def ordn(p):
    """A percentile as an ordinal: 71 -> '71st', 84 -> '84th'."""
    k = int(round(p))
    return f'{k}' + ('th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th'))


def rng(v, spec='{:,.0f}'):
    """The range of the values v, as 'low\u2013high', or one value if both print the same."""
    if not v:
        return 'n/a'
    lo, hi = fmt(min(v), spec), fmt(max(v), spec)
    return lo if lo == hi else f'{lo}\u2013{hi}'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run_dir')
    ap.add_argument('--prior', default='spikeslab', help="the prior's folder in RUN_DIR (default spikeslab)")
    ap.add_argument('--out', default=None, help='the PDF (default RUN_DIR/workflow_summary.pdf)')
    ap.add_argument('--title', default='Posterior sampling of NZSHM22 rupture rates')
    ap.add_argument('--md', default=None, metavar='FILE',
                    help='write the summary as Markdown to FILE instead of the PDF (the same text, tables and figures; no '
                         'reportlab needed), e.g. the repository\'s README.md')
    ap.add_argument('--fig-dir', default=None, metavar='DIR',
                    help='--md: the folder the figures are linked from, as written in the links (relative to FILE\'s '
                         'folder; each figure by its file name), e.g. example/output_figs; default: their paths in the run')
    ap.add_argument('--pdf-link', default=None, metavar='PATH',
                    help='--md: the summary PDF\'s path, as linked from FILE (e.g. example/workflow_summary.pdf)')
    ap.add_argument('--no-alternatives', action='store_true',
                    help='leave out "Other ways to explore the model space" (the repository\'s README.md), and the '
                         'references only it cites')
    ap.add_argument('--no-preamble', action='store_true',
                    help='start at the overview\'s text: no line naming the run, its folder and dates, no Overview heading '
                         'and, with --md, no line on how the file was written (the repository\'s README.md)')
    ap.add_argument('--ref-name', default=None, metavar='TEXT',
                    help='the reference OpenSHA solution\'s name in the text (default: its folder\'s name)')
    ap.add_argument('--skip-figs', nargs='*', default=[], metavar='NAME',
                    help='figures (file names) to leave out, from the PDF or the Markdown; the others are numbered in order, '
                         'as the text refers to them, and the text names a left-out figure\'s file instead')
    a = ap.parse_args()
    MD = a.md is not None
    if MD:                                               # Markdown: stand-ins for the PDF's layout objects, unused
        class _Nil:
            def __init__(self, *a_, **k_):
                pass
        colors = type('colors', (), {'HexColor': staticmethod(lambda c: c)})
        A4, landscape, cm = (595.3, 841.9), (lambda s_: (s_[1], s_[0])), 28.35
        ParagraphStyle = Spacer = PageBreak = NextPageTemplate = KeepTogether = _Nil
    else:
        try:
            from PIL import Image
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4, landscape
            from reportlab.lib.styles import ParagraphStyle
            from reportlab.lib.units import cm
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
            from reportlab.platypus import (BaseDocTemplate, Frame, Image as RLImage, KeepTogether, NextPageTemplate,
                                            PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
        except ImportError as e:
            raise SystemExit(f'{e}: this script needs reportlab (pip install reportlab) and Pillow (or give --md)')
        import matplotlib

    RUN = os.path.abspath(os.path.expanduser(a.run_dir))
    PR = os.path.join(RUN, a.prior)

    def drawn_in(fig_txt, words):                        # a fit figure drawn in physical units (with the rupture set)?
        try:
            with open(os.path.join(RUN, fig_txt)) as f_:
                return words in f_.read(4000)
        except OSError:
            return False
    out = a.out or os.path.join(RUN, 'workflow_summary.pdf')
    run_name = os.path.basename(RUN.rstrip('/'))

    # ------------------------------------------------------------------ what the reports say
    cfg = {}
    for f in (os.path.join(PR, 'workflow_config.json'), os.path.join(RUN, 'workflow_config.json')):
        if os.path.exists(f):
            with open(f) as fh:
                cfg = json.load(fh)
            break
    else:
        MISSING.append('workflow_config.json')
    st = cfg.get('settings', {})
    band = cfg.get('band')
    positive = band == 'positive'                      # BAND = 'positive': every prediction above zero
    band = band if isinstance(band, (int, float)) and not isinstance(band, bool) else None   # the band's factor, or None
    mono = cfg.get('mfd_monotonic') or False           # 'overall', 'ruptures', 'both' (2026-12-01) or, before, True
    mtau = cfg.get('mfd_gr_tau')                       # MFD_GR_TAU (2026-11-18): the bins scored jointly about each draw's G-R curve
    msum = mtau == 'summary'                           # since 2026-11-27: MFD_GR's MFD scored by the model's own b and N5
    mtau = None if msum else mtau
    gwts = cfg.get('datatypes_equal') in (True, 'fixed')   # DATATYPES_EQUAL (2026-11-18) / REWEIGHT 'fixed': equal counts
    gwl = cfg.get('datatypes_equal') in ('learned', 'learned-equal', 'even', 'even-mad')   # REWEIGHT (2026-11-26/27): weights set in the run
    rwmode = cfg.get('datatypes_equal')                # REWEIGHT's mode (recorded under its old key)
    gwe = rwmode == 'equal-weight'                     # REWEIGHT 'equal-weight' (2026-12-02): equal total relative precision
    rwname = cfg.get('reweight')                       # and its name since 2026-11-30 (None for a run from before it)
    mtau_unit = cfg.get('mfd_gr_tau_per') == 'unit'    # MFD_GR_TAU per sqrt(unit M) (2026-11-26); per step before
    mtau_step = (mtau * math.sqrt(0.1) if mtau_unit else mtau) if mtau else None   # a 0.1 step's tolerance, decades
    dsr = cfg.get('slip_along') or 'uniform'          # SLIP_ALONG_RUPTURE (2026-11-17): each rupture's slip along it
    mcon = float(cfg.get('moment_constant') or 9.05)  # MOMENT_CONSTANT (2026-11-25): c in M0 = 10^(1.5 Mw + c)
    jcut = cfg.get('junction_cuts')                   # JUNCTION_CUTS (2026-11-26): ruptures cut at slip-rate mismatches added
    jmin = float(cfg.get('mmin') or 6.8)              # MMIN (2026-11-26): the smallest magnitude kept
    smrg = int(cfg.get('split_merge') or 0)          # SPLIT_MERGE (a notebook setting since 2026-11-26): split/merge moves
    eepr = bool(cfg.get('csep_region'))              # CSEP_REGION (2026-11-26): what lies entirely outside the region left out
    tjmax = cfg.get('trace_jump_max') or None        # TRACE_JUMP_MAX (2026-11-26): km trace to trace, or None (False: off)
    turnmax = cfg.get('turn_max') or None             # TURN_MAX (2026-11-30): degrees, or None
    mfdgr = cfg.get('mfd_gr') or None                  # MFD_GR (2026-11-17): each bin's target PDF from (b, N) pairs
    if mfdgr:
        _g = str(mfdgr).split(',')
        if len(_g) in (8, 11):                         # b's 10th percentile, mean and 90th; the mean N at each; the N scaling;
            mgr_txt = (f'b {_g[0]} / {_g[1]} / {_g[2]} (10th percentile, mean, 90th percentile), the mean N(M\u22655) '   # and m
                       f'conditioned on each {_g[3]} / {_g[4]} / {_g[5]} per year, N scaling {_g[6]}\u2013{_g[7]} (2\u03c3)'
                       + (f', magnitude-uncertainty factor {_g[8]} / {_g[9]} / {_g[10]} (equal weights)' if len(_g) == 11 else ''))
        else:                                          # earlier on 2026-11-17: independent N5 and b triples
            _n5d = _g[6] if len(_g) > 6 else 'gamma'
            mgr_txt = (f'N(M\u22655) {_g[0]} / {_g[1]} / {_g[2]} per year ('
                       + ('a Gamma: mode, sd half the range' if _n5d == 'gamma' else f'a split normal in {_n5d}')
                       + f'), b {_g[3]} / {_g[4]} / {_g[5]} (a split normal)')
    plate = cfg.get('plate_rate')                      # None, an upper limit, or (low, high)
    plate = (None if plate is None else (None, float(plate)) if isinstance(plate, (int, float))
             else (float(plate[0]), float(plate[1])))
    ssum = cfg.get('slip_sum')                         # True or False ('all' or 'between' in runs before CROSS_SECTIONS)
    xsec = cfg.get('cross_sections') or (ssum if isinstance(ssum, str) else 'all')
    xsec_txt = 'over all of New Zealand' if xsec == 'all' else 'between the Alpine and Cook Strait edges'
    pxsec = cfg.get('plate_rate_strips', xsec)          # the plate rate's strips: every one since 2026-11-24 (recorded as
    pxsec_txt = 'over all of New Zealand' if pxsec == 'all' else xsec_txt   # 'all'); before, CROSS_SECTIONS' as the sums'
    plate_txt = None if plate is None else (f'at most {plate[1]:g}' if plate[0] is None else
                                            f'between {plate[0]:g} and {plate[1]:g}')
    hard = bool(band or positive or mono or plate)     # any hard constraint, kept in every recorded draw
    tau = cfg.get('band_soft') or None                 # the soft band's width in decades, or None
    allpos = 'misfit' in cfg                           # since 2026-11-10: every prediction above zero (no SLIP_BAND setting)
    grp = 'slip_band' in cfg or allpos                 # since November 2026: a band per row group (slip rates, paleo)
    pband_set = 'paleo_band' in cfg                    # PALEO_BAND a setting (until 2026-11-05); since, paleo positivity
    pband = (cfg.get('paleo_band') if pband_set        # comes with PALEO_MISFIT = 'years'
             else 'positive' if (cfg.get('paleo_misfit') or 'gaussian') != 'gaussian' or allpos else None)
    g_band = ({'slip-rate': cfg.get('slip_band') or ('positive' if allpos else None), 'paleo': pband}
              | ({'MFD bin': 'positive'} if allpos else {})) if grp else {}
    g_soft = {'slip-rate': cfg.get('slip_band_soft'), 'paleo': cfg.get('paleo_band_soft')} if grp else {}
    pmis = cfg.get('paleo_misfit') or 'gaussian'       # the paleo rows' misfit
    mmis = cfg.get('mfd_misfit') or 'gaussian'         # the MFD bins' misfit
    cfm = bool(cfg.get('cfm_sliprates'))               # the slip rates as split normals from the CFM's SR_pref/min/max
    cpref = cfg.get('cfm_pref') or 'mode'              # SR_pref as each split normal's mode or its median
    cround = bool(cfg.get('cfm_rounding'))             # each side's sd widened by the CFM numbers' rounding
    ctf = bool(cfg.get('cfm_timeframe'))               # each fault's slip rate corrected for its timeframe (Coffey et al.)
    ctmpl = cfg.get('cfm_template_rho')                # template groups' correlation, or None
    clinks = bool(cfg.get('cfm_rate_links'))           # with ctmpl, also the faults whose rate the CFM borrowed
    srf = float(cfg.get('slip_rate_factor') or 0.8)    # the fraction of each fault's slip rate the ruptures take up
    smis = cfg.get('slip_misfit') or 'split'            # the slip rows' misfit: the split normal, or half it plus half log10
    amis = cfg.get('misfit')                            # MISFIT (since 2026-11-10): every group's misfit, 'linear', 'log10' or 'half'
    gmis = {g_: cfg.get(k_) for g_, k_ in (('slip', 'misfit_slip'), ('mfd', 'misfit_mfd'), ('paleo', 'misfit_paleo'))}
    mixed = amis == 'mixed'                             # since 2026-11-09 one setting per group, MISFIT_SLIP, _MFD, _PALEO:
    gnames = {'slip': ('linear', 'log10', 'half'), 'mfd': ('linear', 'log10', 'half'), 'paleo': ('rate', 'years', 'half')}
    exact_slip = gmis.get('slip') == 'exact'         # MISFIT_SLIP 'exact' (2026-11-23): each fault's exact corrected density
    EXACT_SET = ('the slip rates scored by each fault\u2019s exact timeframe-corrected density (\u22122 ln p, tabulated: '
                 'Coffey et al.\u2019s construction rebuilt, its timeframe factor simulated), weighted as its split normal '
                 'would be; with SLIP_SUM, each cross-section\u2019s sum by its parent faults\u2019 densities convolved')
    EXACT_TXT = ('The slip rates are scored by each fault\u2019s exact timeframe-corrected density (with SLIP_SUM, each '
                 'cross-section\u2019s summed slip rate by its parent faults\u2019 densities convolved)')
    if mixed:                                           # MISFIT then their common setting, or 'mixed'
        amis = None
    whole_ = lambda m_: m_ not in ('gaussian', 'split') and '+' not in m_   # a group scored by its log misfit alone
    sdx = float(cfg.get('slip_sd_multiplier') or 2)     # each slip-rate sd this many times its uncertainty (2: doubled)
    old_cfm = cpref != 'mode' or cround or sdx != (1 if cfm else 2.5)   # CFM_PREF, CFM_ROUNDING, SLIP_SD_MULTIPLIER: settings until
                                                        # 2026-11-09, since fixed (mode, no rounding, sds as given); listed if they differ
    if grp:
        isf = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        positive = any(v == 'positive' for v in g_band.values())
        band = next((float(v) for v in g_band.values() if isf(v)), None)
        tau = next((float(v) for v in g_soft.values() if v), None)
        hard = bool(band or positive or mono or plate)

    def rows_txt(groups):                              # 'each subsection's slip rate and each paleo rate'
        word = {'slip-rate': 'each subsection\u2019s slip rate', 'paleo': 'each paleo rate', 'MFD bin': 'each MFD bin'}
        w_ = [word[k] for k in ('slip-rate', 'paleo', 'MFD bin') if k in groups]
        return ', '.join(w_[:-1]) + (' and ' if len(w_) > 1 else '') + w_[-1] if w_ else ''
    pos_g = [k for k, v in g_band.items() if v == 'positive']
    band_g = [k for k, v in g_band.items() if v not in (None, 'positive')]
    soft_g = [k for k, v in g_soft.items() if v]
    dec = lambda t: f'{t:g} decade' + ('' if t == 1 else 's')
    l0 = cfg.get('slip_sum_l0', 8.5)
    ssw = cfg.get('slip_sum_weights', 'extent')        # SLIP_SUM's strip weights: crossings since 2026-11-26, each subsection's own extent before
    dtm = cfg.get('down_the_middle')                   # the balance term: False, True or 'zero-model'
    floor = cfg.get('floor', -10)
    preset = cfg.get('preset', 'n/a')                  # a run before 2026-11-17: its preset
    rmin, targets = cfg.get('run_minutes'), cfg.get('targets')   # since: RUN_MINUTES, its plan, and TARGETS
    if targets is None:
        targets = {'quick': 'exploratory', 'conservative': 'production', 'very_conservative': 'precise'}.get(preset)
    plan = {}
    for f_ in ((cfg.get('run_plan') or ''), os.path.join(RUN, 'run_plan.json')):
        if f_ and os.path.exists(f_):
            with open(f_) as fh:
                plan = json.load(fh)
            break
    csum = {}                                          # check_convergence.py's summary, for the plan's prediction
    if os.path.exists(os.path.join(PR, 'convergence_summary.json')):
        with open(os.path.join(PR, 'convergence_summary.json')) as fh:
            csum = {r_['run']: r_ for r_ in json.load(fh).get('runs', [])}
    length = f'{rmin:g} min' if rmin is not None else preset
    reps = cfg.get('representatives')
    sb, bb = cfg.get('slip_block', 'S'), cfg.get('bin_block', 'MFD')
    ref_path = cfg.get('reference')
    ref = os.path.basename(os.path.dirname(os.path.dirname(ref_path))) if ref_path else None
    if ref and a.ref_name:                             # a shorter name for the reference solution in the text
        ref = a.ref_name
    data_name = os.path.basename(str(cfg.get('data_dir', '')).rstrip('/')) or 'the inputs'

    pre = read(os.path.join(RUN, 'prelim_summary.txt'))
    m_ = re.search(r'SR_min and SR_max at ([\d.]+) sigma, times ([\d.]+)', pre or '')   # --cfm-sliprates' reading
    cfm_ns, cfm_fa = ((float(m_.group(1)), float(m_.group(2))) if m_ else   # else the recorded multiplier (the
                      (2.0, float(cfg.get('slip_sd_multiplier') or 2)))           # timeframe runs' report has no such line)
    cfm_k = cfm_fa / cfm_ns                            # each side's sd over its width
    raw_rows, raw_cols, raw_nnz = grab(pre, r'== raw: G (\d+) x (\d+), nnz (\d+)', 'raw size', int, (1, 2, 3))
    pen_rows, pen_par = grab(pre, r'(\d+) penalty rows contain .*?they apply to (\d+) parameters', 'penalty rows', int, (1, 2))
    from_rs = re.search(r'== inputs from the rupture set (\S+)', pre)   # G and d built from the rupture set (2026-11-21)
    soft = 0 if from_rs else grab(pre, r'(\d+) rows after the slip-rate rows have a target of 0', 'soft zero-forcing rows', int)
    zero_rows = grab(pre, r'(\d+) all-zero rows and', 'all-zero rows', int)
    zero_chi2 = grab(pre, r'constant chi\^2 = ([\d.]+)', 'constant chi2')
    n_rows, n_cols = grab(pre, r'cleaned G: (\d+) x (\d+)', 'cleaned size', int, (1, 2))
    n_nnz = grab(pre, r'cleaned G: \d+ x \d+, nnz (\d+)', 'cleaned nonzeros', int)
    removed = None if raw_cols is None or n_cols is None else raw_cols - n_cols
    blocks = {m.group(1): int(m.group(2)) for m in re.finditer(r'row block (\S+)\s+original rows .*?:\s+(\d+) rows', pre)}
    paleo_b = next((b for b in blocks if b not in (sb, bb)), None)
    n_slip, n_bins, n_paleo = blocks.get(sb), blocks.get(bb), blocks.get(paleo_b) if paleo_b else None
    n_sec = grab(pre, r'rows in (\d+) sections \(runs', 'sections', int)
    fc, fc_sd = grab(pre, r'should be near (\d+) \+- (\d+)', 'fit check', int, (1, 2))
    u_lo, u_hi = grab(pre, r'relative uncertainties of .*?\(from ([\d.]+)% .*? to ([\d.]+)%', 'MFD uncertainties', float, (1, 2))
    t_lo, t_hi, t_tot = grab(pre, r'targets R_j from ([\d.e+-]+) to ([\d.e+-]+)/yr, total ([\d.]+)/yr', 'bin targets',
                             float, (1, 2, 3))
    rank = grab(pre, r'numerical rank (\d+)', 'rank', int)
    res_med = grab(pre, r'resolution diagonal R_ii: .*?median ([\d.e+-]+)', 'resolution')
    swc = float(cfg.get('swap_cos', 0.99))           # the swap moves' threshold, if a run recorded one (0.99)
    dup = grab(pre, r'cos>' + re.escape(f'{swc:g}') + r'\s*:\s*(\d+) pairs', 'near-duplicate pairs', int)
    has_nnls = bool(re.search(r'== best fit \(Lawson-Hanson', pre))   # cleaning's best fit (none since 2026-11-21: --no-nnls)
    nn_s = grab(pre, r'best fit \(Lawson-Hanson NNLS, \d+ outer iterations, ([\d.]+)s\)', 'best-fit time') if has_nnls else None
    nn_chi2, nn_nz, nn_sum = (grab(pre, r'chi\^2_min = ([\d.]+) .*?nonzeros (\d+);.*?sum m = ([\d.]+)', 'best fit',
                                   float, (1, 2, 3)) if has_nnls else (None, None, None))
    nn_blk = {m.group(1): float(m.group(2)) for m in re.finditer(r'block (\S+)\s*: chi\^2 =\s*([\d.]+) over', pre)}
    nb_lo, nb_hi, nb_med, _, _, nb_pct = grab(pre, r'totals ([+-][\d.]+)% to ([+-][\d.]+)% of their targets \(median '
                                          r'([+-][\d.]+)%\).*?total ([\d.]+) against ([\d.]+) \(([+-][\d.]+)%\)',
                                          'best-fit bins', float, (1, 2, 3, 4, 5, 6)) if has_nnls else (None,) * 6

    runs = sorted(glob.glob(os.path.join(PR, 'main_rep*.npz')), key=lambda p: int(re.findall(r'\d+', os.path.basename(p))[0]))
    runs = [r for r in runs if re.fullmatch(r'main_rep\d+\.npz', os.path.basename(r))]
    hours, outside, chains, recs = [], 0, None, None
    for r in runs:
        with np.load(r) as z:
            hours.append(float(z['seconds']) / 3600)
            if 'band_outside' in z.files:
                outside = max(outside, int(z['band_outside'].max()))
            if 'y' in z.files:
                chains, recs = z['y'].shape[:2]
    n_rec = None if chains is None else chains * recs * len(runs)
    log0 = read(os.path.join(PR, 'main_rep0_log.txt')) if runs else ''
    swaps = grab(log0, r'swap moves: (\d+) near-duplicate pairs', 'swap pairs', int)
    acc = grab(log0, r'swap acceptance ([\d.]+)', 'swap acceptance')
    start_out = grab(log0, r'the start leaves (\d+) rows outside', 'band start', int) if band else None
    logs = [read(r[:-4] + '_log.txt') for r in runs]
    start_chi2 = (re.findall(r'penalty [\d.e+]+: chi2 ([\d.]+), 0 rows outside', ''.join(logs)) or [None])[0]
    pos_rows, pos_on = grab(log0, r'positivity: the start predicts 0 for (\d+) rows; (\d+) ruptures', 'positivity start',
                            int, (1, 2)) if positive else (None, None)
    plate_start = re.search(r'plate rate: the start is above [\d.]+ in (\d+) of (\d+) chains; their rates scaled down by '
                            r'([\d.]+)', log0) if plate else None
    # the terms recorded apart from chi2, per replicate: the soft band's (on chi2's scale) and the summed slip rates'
    lb_re = (r'^soft band \(--log-band.*?([\d.]+) on average \(5-95% ([\d.]+)-([\d.]+)\)[^\n]*?beyond its tau of their '
             r'targets: ([\d.]+) per draw')
    lb = [tuple(float(x) for x in m.groups()) for m in (re.search(lb_re, t, re.M) for t in logs) if m] if tau else []
    if tau and not lb:
        MISSING.append('soft band term')
    lb_start, lb_start_out = grab(log0, r"soft band: .*?the start's ([\d.]+) \(on chi2's scale\), (\d+) rows beyond",
                                  'soft band start', float, (1, 2), flags=re.M) if tau else (None, None)
    ss_re = r'^summed slip rates \(--slip-sum\): ([\d.]+) on average \(5-95% ([\d.]+)-([\d.]+); near ([\d.]+) if'
    ssr = [tuple(float(x) for x in m.groups()) for m in (re.search(ss_re, t, re.M) for t in logs) if m] if ssum else []
    st_re = (r'^MFD misfit \(--mfd-gr-tau [\d.]+(?: per sqrt\(unit M\)| a step)?, [^)]*\): ([\d.]+) on average \(5-95% ([\d.]+)-([\d.]+); near (\d+) if.*?'
             r"the curve's b ([\d.]+) \(5-95% ([\d.]+)-([\d.]+)\), its level s m \([^)]*\) ([\d.]+) \(5-95% ([\d.]+)-([\d.]+)\)")
    stp = [tuple(float(x) for x in m.groups()) for m in (re.search(st_re, t, re.M) for t in logs) if m] if mtau else []
    if mtau and not stp:
        MISSING.append('MFD curve (MFD_GR_TAU)')
    if ssum and not ssr:
        MISSING.append('summed slip rates term')
    rise_cap = re.search(r'^\s*(\d\.\d\d)-\d\.\d\d -> \S+: the target rises .*?at most ([\d.]+) times the lower\'s '
                         r'\(the target difference plus ([\d.]+) sd', log0, re.M) if mono else None   # since 2026-11-03
    rise_cap = (rise_cap.group(1), float(rise_cap.group(2)), float(rise_cap.group(3))) if rise_cap else None
    old_whole = mono is True and 'the whole MFD is non-increasing' in log0   # True from 2026-11-30 to 12-01: the whole MFD
    mono_ov = mono in ('overall', 'both') or old_whole                       # MFD_MONO_OVERALL
    mono_ru = mono in ('ruptures', 'both') or (mono is True and not old_whole)   # MFD_MONO_RUPTURES (MFD_MONOTONIC before 11-30)
    pr_txt = read(os.path.join(PR, 'plate_rate.txt')) if plate else ''
    plate_top = re.search(r'comes closest to the plate rate \(kept draws\' 97\.5%\):\s*strip\s+([+-]\d+) \(([\d.]+) E, '
                          r'([\d.]+) S\):.*?kept draws ([\d.]+)-([\d.]+); (\w[^,]*), (\w[^,]*?) [\d.]+', pr_txt, re.S)
    plate_in = re.search(r'kept draws: (\d+); limits .*?: all strips inside in ([\d.]+)% of them', pr_txt)
    sweep_s = [float(x[-1]) for x in (re.findall(r'([\d.]+)s/sweep\)', t) for t in logs) if x]
    pm_re = r'^paleo misfit \(--paleo-misfit [\w+]+;.*?\): ([\d.]+) on average \(5-95% ([\d.]+)-([\d.]+)\)'
    pmr = [tuple(float(x) for x in m.groups()) for m in (re.search(pm_re, t, re.M) for t in logs) if m] if pmis != 'gaussian' else []
    if pmis != 'gaussian' and not pmr:
        MISSING.append('paleo misfit term')
    mm_re = r'^MFD misfit \((?:--mfd-misfit log10;|log10 part,|pdf,).*?\): ([\d.]+) on average \(5-95% ([\d.]+)-([\d.]+)\)'
    mmr = [tuple(float(x) for x in m.groups()) for m in (re.search(mm_re, t, re.M) for t in logs) if m] if mmis != 'gaussian' else []
    if mmis != 'gaussian' and not mmr and not mtau:     # (with MFD_GR_TAU the bins' term is the G-R curve's, above)
        MISSING.append('MFD misfit term')
    pm_poor = grab(log0, r'(\d+) site\(s\) above [\d.]+ decades', 'paleo curves', int) if pmis != 'gaussian' else None
    wlogs = sorted(glob.glob(os.path.join(PR, 'workflow_log_*.txt')))
    stamps = re.findall(r'^----- (\d{4}-\d\d-\d\d \d\d:\d\d)', read(wlogs[-1]) if wlogs else '', re.M)
    t_start, t_end = (cfg.get('started') or (stamps[0] if stamps else None)), (stamps[-1] if stamps else None)

    conv = read(os.path.join(PR, 'convergence_report.txt'))
    crow = {m.group(1): m.groups()[1:] for m in re.finditer(
        r'^\s*(\S*main_rep\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.e+]+)\s+([\d.e+]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+'
        r'([\d.e+]+)\s+([\d.e+]+)', conv, re.M)}
    on = {m.group(1): (int(m.group(2)), m.group(3), m.group(4)) for m in re.finditer(
        r'^\s*(\S*main_rep\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$', conv, re.M)}
    verdict = dict(re.findall(r'^(\S*main_rep\d+): (PASS|CHECK)', conv, re.M))
    why_check = dict(re.findall(r'^(\S*main_rep\d+): CHECK: (.*?)(?:: run longer.*)?$', conv, re.M))
    slow = {m.group(1): (int(m.group(2)), m.group(3), float(m.group(4)), float(m.group(5)), int(m.group(6).replace(',', '')))
            for m in re.finditer(r'^(\S*main_rep\d+): slow-mixing minority: (\d+) ruptures \(([\d.]+)%\) with R-hat > '
                                 r'[\d.]+ \(worst ([\d.]+)\), carrying ([\d.]+)% of the total rate; .*?fewest ([\d,]+)',
                                 conv, re.M)}
    rep_sd = [float(x) for x in re.findall(r'sd ([\d.]+) \(1 expected\)', conv)]
    rep_z3 = [float(x) for x in re.findall(r'\|z\| > 3: ([\d.]+)%', conv)]
    names = sorted(crow, key=lambda k: int(re.findall(r'\d+$', k)[0]))
    if not names:
        MISSING.append('convergence table')

    bf = read(os.path.join(PR, 'block_fit_report.txt'))
    brow = [m.groups() for m in re.finditer(
        r'^(.+?)\s+(\d+)\s+([\d.]+)\s+([\d.]+) \+-\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([+-]?[\d.]+)\s+([\d.]+)\s+'
        r'([\d.]+)\s*$', bf, re.M)]
    bmap = {r[0].strip(): r for r in brow}
    tot = bmap.get('total')
    chi2, chi2_sd, z_all = (float(tot[3]), float(tot[4]), float(tot[8])) if tot else (None, None, None)
    fa_ = re.search(r'fit check as fitted ([\d.]+) \+- ([\d.]+)', bf or '')   # chi2 as fitted: block_fit's own fit check
    fc_fit = (float(fa_.group(1)), float(fa_.group(2))) if fa_ else None
    if not tot:
        MISSING.append('row-block table')

    tab = read(os.path.join(PR, 'tables_report.txt'))
    bt_med, bt_lo, bt_hi = grab(tab, r'posterior median ([\d.]+) \(range ([\d.]+) to ([\d.]+)\)', 'bin totals', float, (1, 2, 3))
    bt_nn = grab(tab, r'posterior median [\d.]+ \(range [\d.]+ to [\d.]+\); best fit ([\d.]+)', 'best-fit bin totals') \
        if has_nnls else None
    undet = grab(tab, r'subsections median (\d+)%', 'undetectable share', int)

    sel = read(os.path.join(PR, 'select_report.txt'))
    n_kept = grab(sel, r'from (\d+) kept draws', 'kept draws', int)

    def sel_last(label):
        m = re.search(r'^' + re.escape(label) + r'.*$', sel, re.M)
        return re.split(r'\s{2,}', m.group(0).strip())[-1] if m else None
    s_tot, s_bin, s_sub = (sel_last('weighted mean total rate'), sel_last('weighted mean bin totals'),
                           sel_last('weighted mean subsection totals'))
    s_verdict = (re.findall(r'^\s*K = (\d+): (.*)$', sel, re.M) or [(None, None)])[-1]

    sol = read(os.path.join(PR, 'solution_report.txt'))
    post_tot = grab(sol, r'total ([\d.]+)/yr', 'posterior total rate')
    sol_ok = grab(sol, r'([\d,]+) of ([\d,]+) kept ruptures have exactly the sections', 'solution check', int, (1, 2))

    st_ = re.search(r'dispersed starts: (\d+) chains; (\d+) from randomized best fits.*? and (\d+) from prior draws',
                    read(os.path.join(RUN, 'starts_report.txt')) if os.path.exists(os.path.join(RUN, 'starts_report.txt')) else '')
    n_sfit, n_sprior = (int(st_.group(2)), int(st_.group(3))) if st_ else (None, None)   # the starts' mix (dispersed_starts.py)
    st_all = re.search(r'dispersed starts: (\d+) chains, each from a prior draw', read(os.path.join(RUN, 'starts_report.txt'))
                       if os.path.exists(os.path.join(RUN, 'starts_report.txt')) else '')
    if st_all:                                           # since 2026-11-21 every chain from a prior draw (no fits)
        st_, n_sfit, n_sprior = st_all, 0, int(st_all.group(1))
    start_mix = ('every one from the prior' if n_sfit == 0 else 'all from randomized best fits' if n_sprior == 0
                 else f'{n_sfit} from randomized best fits and {n_sprior} from the prior' if st_ else
                 'half from randomized best fits, half from the prior')
    rm = read(os.path.join(PR, 'fig_rate_magnitude.txt'))
    ref_tot = grab(rm, r'reference: .*?total rate ([\d.]+) against', 'reference total rate') if ref else None
    post_part = rm[rm.find('\n' + a.prior + ' ('):] if ('\n' + a.prior + ' (') in rm else ''
    ratios = [(float(m.group(1)), float(m.group(3))) for m in
              re.finditer(r'^(\d\.\d\d)-(\d\.\d\d)\s+\d+\s+\S+\s+\S+\s+([\d.]+)', post_part, re.M)][:n_bins or 99]

    gr_sd, gr_pct = None, []                           # MFD_GR: its PDFs' widths against the inputs', and where each bin total
    if mfdgr:                                          # falls within its PDF (cleaning's quantile table, in x target)
        m_ = re.search(r"sd / target ([\d.]+)-([\d.]+) \(the inputs' ([\d.]+)-([\d.]+)\)", pre)
        gr_sd = m_.groups() if m_ else None
        hq = pre.find('97.7%')
        qt = {round(float(m_.group(1)), 2): [float(m_.group(k)) for k in range(2, 7)] for m_ in
              re.finditer(r'^\s+(\d\.\d\d)\s+\S+\s+\S+\s+[\d.]+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s',
                          pre[hq:] if hq >= 0 else '', re.M)}
        pz = [-2.0, -1.0, 0.0, 1.0, 2.0]
        for m0_, r_ in ratios:
            q_ = qt.get(round(m0_ + 0.05, 2))
            if q_ and r_ > 0:
                z_ = float(np.interp(np.log(r_), np.log(q_), pz, left=-3.0, right=3.0))
                gr_pct.append((m0_, 50.0 * (1.0 + math.erf(z_ / math.sqrt(2.0)))))
    nz_pat = r'NZSHM22 bins ½/½ χ² (\S+) \(linear (\S+), log10 (\S+)\)'
    nz_m = re.search(nz_pat, post_part)                # the bins as MISFIT_MFD 'half' scores NZSHM22's (plot_rate_magnitude.py)
    nz_r = re.search(nz_pat, rm[:rm.find('\n' + a.prior + ' (')]) if ref and nz_m else None
    gw_ = re.search(r'group weights \(--group-weights equal\).*', log0) if gwts else None
    gwv = ({g_: (float(n_), float(w_)) for g_, n_, w_ in re.findall(r'(slip|mfd|paleo) ([\d.]+) measurements x ([\d.]+)', gw_.group(0))}
           if gw_ else {})
    gw_each = grab(gw_.group(0), r'= ([\d.]+) each', 'group weights', float) if gw_ else None
    ge_ = re.search(r'group weights \(--group-weights equal-weight.*', log0) if gwe else None
    gev = ({g_: (float(I_.replace(',', '')), float(E_), float(w_)) for g_, I_, E_, w_
            in re.findall(r'(slip|mfd|paleo) I ([\d,.]+), E ([\d.]+), x ([\d.]+)', ge_.group(0))} if ge_ else {})
    gl_re = r'(slip|mfd|paleo) ([\d.]+) \(5-95% ([\d.]+)-([\d.]+); its uncertainties x ([\d.]+); misfit ([\d.]+) against ([\d.]+) expected\)'
    gwlv = {}                                          # DATATYPES_EQUAL 'learned': each group's weight, per replicate
    for t_ in (logs if gwl else []):
        m_ = re.search(r'^(?:learned group weights \((?:DATATYPES_EQUAL|REWEIGHT) [\w-]+\)|group weights after burn-in \(REWEIGHT even[^)]*\)): .*', t_, re.M)
        for g_, *v_ in (re.findall(gl_re, m_.group(0)) if m_ else []):
            gwlv.setdefault(g_, []).append(tuple(float(x) for x in v_))
    if gwl and not gwlv:
        MISSING.append('learned group weights')
    mtau_eff = [float(m_.group(1)) for m_ in (re.search(r"^   the MFD's G-R tolerance in effect, MFD_GR_TAU / sqrt\(w\): ([\d.]+)", t_, re.M)
                                              for t_ in (logs if gwl and mtau else [])) if m_]

    sr = read(os.path.join(PR, 'fig_slip_rates.txt'))
    s_chi2, s_in1, s_in2, s_med = grab(sr, r'^' + re.escape(a.prior) + r' \(.*?(?:chi2|misfit) over the slip-rate rows, as the '
                                       r'likelihood weights them(?: \([^)]*\))?, (?:chi2(?: as fitted)? )?([\d.]+|inf)\b.*?(\d+)% of sections within one .*?(\d+)% within '
                                       r'two.*?median ([\d.]+)', 'slip-rate fit', float, (1, 2, 3, 4))
    r_schi2, r_sin1 = grab(sr, r'^reference: .*?as the likelihood weights them(?: \([^)]*\))?, (?:chi2(?: as fitted)? )?([\d.]+|inf)\b.*?(\d+)% of sections within one',
                           'reference slip-rate fit', float, (1, 2)) if ref else (None, None)
    pr_ = read(os.path.join(PR, 'fig_paleo_rates.txt'))
    p_chi2, p_in1, p_in2, p_med = grab(pr_, r'^' + re.escape(a.prior) + r' \(.*?(?:chi2|misfit) over the paleo rows(?: as the likelihood scores them \([^)]*\))?,? (?:chi2(?: as fitted)? )?([\d.]+|inf)\b.*?(\d+)% '
                                       r'of rows within one .*?(\d+)% within two; prediction / target: median ([\d.]+)',
                                       'paleo fit', float, (1, 2, 3, 4))
    r_pchi2 = grab(pr_, r'^reference: .*?(?:chi2|misfit) over the paleo rows(?: as the likelihood scores them \([^)]*\))?,? (?:chi2(?: as fitted)? )?([\d.]+|inf)\b', 'reference paleo fit') if ref else None

    ss = read(os.path.join(PR, 'fig_slip_sections.txt'))
    faults = []
    hdr = re.search(r'^column .*$', ss, re.M)
    if hdr:                                              # sections and rows may hold spaces: anchor on the numbers after
        n_ref = len(re.findall(r'\bref \d\b', hdr.group(0))) or (1 if 'reference' in hdr.group(0) else 0)
        row_re = re.compile(r'^\s*\d+\s+.*?\s+\d+\s+(\d+)\s+\d+\s+[\d.]+%\s+(\S+)\s+(\S+)\s+(?:\S+\s+){5}([\d.]+)%\s+'
                            + r'\S+\s+' * n_ref + r'(.+?)\s*$')
        for line in ss[hdr.end():].split('\n')[1:]:
            m = row_re.match(line)
            if not m:
                break
            faults.append(dict(connected=int(m.group(1)), target=float(m.group(2)), mean=float(m.group(3)),
                               at0=float(m.group(4)), name=m.group(5)))
    named = re.search(r'the (\d+) named faults', ss) is not None

    # ------------------------------------------------------------------ the document
    if not MD:
        FONTS = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')
        for nm, f in (('DV', 'DejaVuSans.ttf'), ('DV-B', 'DejaVuSans-Bold.ttf'), ('DV-I', 'DejaVuSans-Oblique.ttf'),
                      ('DV-BI', 'DejaVuSans-BoldOblique.ttf'), ('DVM', 'DejaVuSansMono.ttf')):
            pdfmetrics.registerFont(TTFont(nm, os.path.join(FONTS, f)))
        pdfmetrics.registerFontFamily('DV', normal='DV', bold='DV-B', italic='DV-I', boldItalic='DV-BI')
    INK, INK2, MUTED, RULE = (colors.HexColor(c) for c in ('#0b0b0b', '#3d3c39', '#6f6e69', '#d6d5cd'))
    body = ParagraphStyle('body', fontName='DV', fontSize=BODY_PT, leading=BODY_LEAD, textColor=INK, spaceAfter=7,
                          alignment=4)   # justified
    h1 = ParagraphStyle('h1', fontName='DV-B', fontSize=13, leading=17, textColor=INK, spaceBefore=12, spaceAfter=6,
                        keepWithNext=1)   # a heading never ends a page alone
    h1top = ParagraphStyle('h1top', parent=h1, spaceBefore=0)   # a heading that opens a page
    title = ParagraphStyle('title', fontName='DV-B', fontSize=18, leading=23, textColor=INK, spaceAfter=6)
    sub = ParagraphStyle('sub', fontName='DV', fontSize=10, leading=14, textColor=INK2, spaceAfter=3)
    small = ParagraphStyle('small', fontName='DV', fontSize=8.3, leading=11.2, textColor=MUTED)
    cap = ParagraphStyle('cap', fontName='DV', fontSize=8.4, leading=11.6, textColor=INK2, spaceBefore=4, spaceAfter=10)
    cell = ParagraphStyle('cell', fontName='DV', fontSize=8.4, leading=10.8, textColor=INK)
    cellb = ParagraphStyle('cellb', parent=cell, fontName='DV-B')
    P_W, P_H = A4
    L_W, L_H = landscape(A4)
    M = 1.5 * cm
    FW, LW = P_W - 2 * M, L_W - 2 * M
    tt = lambda s: f'<font name="DVM" size="8.4">{s}</font>'
    short = (f'cru_workflow run summary: {data_name}, {length}' + (f', band {band:g}' if band else ', positivity' if positive
                                                                   else '') + (f', soft band {tau:g}' if tau else ''))
    # the constraints and soft terms in words, for the subtitle
    parts = ((([f'positivity on the {" and ".join(pos_g)} rows'] if pos_g else [])
              + [f'a band on the {k} rows (factor {float(g_band[k]):g})' for k in band_g]
              + [f'a soft band on the {k} rows ({dec(float(g_soft[k]))} at 1 sd)' for k in soft_g]
              + (['the paleo rows scored by their recurrence-interval PDFs'] if pmis != 'gaussian' else [])
              + (['the slip rates as lopsided distributions from the CFM'] if cfm else [])) if grp else
             ([f'the band (factor {band:g})'] if band else ['positivity'] if positive else [])
             + ([f'a soft band ({dec(tau)} at 1 sd)'] if tau else [])) + (['a monotonic MFD'] if mono else []) + (['the bins scored jointly about each draw\u2019s G-R curve'] if mtau else []) \
        + (['the summed slip rates'] if ssum else []) + ([f'the plate rate ({plate_txt})'] if plate else [])
    model_txt = ', '.join(parts[:-1]) + (' and ' if len(parts) > 1 else '') + parts[-1] if parts else ''

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont('DV', 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(M, 1.0 * cm, short)
        canvas.drawRightString(canvas._pagesize[0] - M, 1.0 * cm, f'{doc.page}')
        canvas.restoreState()

    if not MD:
        doc = BaseDocTemplate(out, pagesize=A4, leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=M,
                              title=f'{a.title}: workflow summary', author='cru_workflow', subject=run_name)
        doc.addPageTemplates([
            PageTemplate('portrait', [Frame(M, M, FW, P_H - 2 * M, id='p')], onPage=footer, pagesize=A4),
            PageTemplate('landscape', [Frame(M, M, LW, L_H - 2 * M, id='l')], onPage=footer, pagesize=landscape(A4))])
    story, md = [], []                                   # the PDF's flowables, or the Markdown's blocks

    # the figures that exist, numbered in the order they appear
    FIGS = ['prelim.png', 'nnls/fig_rate_magnitude_nnls.png', 'nnls/fig_slip_rates_nnls.png',
            'nnls/fig_paleo_rates_nnls.png', 'fig_targets_slip.png', 'fig_targets_paleo.png', 'fig_targets_mfd.png'] + [f'{a.prior}/{f}' for f in (
                'fig_rate_magnitude.png', 'fig_slip_rates.png', 'fig_slip_map.png', 'fig_paleo_rates.png', 'fig_paleo_map.png',
                'fig_slip_sections_ruptures_by_magnitude_1.png', 'fig_slip_sections_ruptures_by_magnitude_2.png',
                'along_strike/Alpine_George_to_Jacksons.png', 'along_strike/Akatore.png')]
    present = [f for f in FIGS if os.path.exists(os.path.join(RUN, f))
               and os.path.basename(f) not in a.skip_figs]
    for f in FIGS:
        if f not in present and os.path.basename(f) not in a.skip_figs:
            MISSING.append(f)
    num = {f: i + 1 for i, f in enumerate(present)}
    has_faults = any(f'{a.prior}/{f}' in num for f in ('fig_slip_sections.png', 'fig_slip_sections_ruptures_1.png',
                     'fig_slip_sections_ruptures_2.png', 'fig_slip_sections_ruptures_by_magnitude_1.png',
                     'fig_slip_sections_ruptures_by_magnitude_2.png'))
    SN = {k: i + 1 for i, k in enumerate(['inputs', 'cleaning'] + (['bestfit'] if has_nnls else []) + [   # the steps,
        'model', 'sampling', 'convergence', 'fit', 'posterior'] + (['faults'] if has_faults else [])   # numbered
        + ['opensha', 'points'])}                                                                              # as present
    def fref(*fs):                                       # 'Figure 3', 'Figures 3\u20135' (a run), 'Figures 3, 5'
        k = sorted(num[f] for f in fs if f in num)
        if not k:
            return 'the figures (not found)'
        if len(k) == 1:
            return f'Figure {k[0]}'
        return 'Figures ' + (f'{k[0]}\u2013{k[-1]}' if k[-1] - k[0] == len(k) - 1 else ', '.join(map(str, k)))

    def to_md(t, cell_=False):
        """The PDF's paragraph markup as Markdown (GitHub's: <sub> and <sup> kept as HTML)."""
        t = re.sub(r'<font name="DVM"[^>]*>(.*?)</font>', lambda m_: '`' + m_.group(1) + '`', str(t))
        t = re.sub(r'<font[^>]*>(.*?)</font>', r'\1', t)
        t = t.replace('<b>', '**').replace('</b>', '**').replace('<i>', '*').replace('</i>', '*')
        t = t.replace('<super>', '<sup>').replace('</super>', '</sup>')
        t = t.replace('<br/><br/>', '\n\n')                # a paragraph break
        t = re.sub(r'<br/>(\d+)\. ', r'\n\1. ', t)          # a numbered list's items
        t = t.replace('<br/>• ', '\n- ').replace('<br/>', '  \n')
        if t.startswith('• '):
            t = '- ' + t[2:]
        return t.replace('|', '\\|').replace('\n', ' ') if cell_ else t

    def para(t, s=body):
        if MD:
            md.append(('# ' if s is title else '') + to_md(t))
            return
        story.append(Paragraph(t, s))

    def head(t, new_page=False):
        if MD:
            md.append('## ' + to_md(t))
            return
        if new_page:                                     # the PDF: this section opens a page (a trailing spacer dropped
            while story and isinstance(story[-1], Spacer):   # first, so it cannot spill onto a blank page of its own)
                story.pop()
            story.append(PageBreak())
        story.append(Paragraph(t, h1top if new_page else h1))

    def figure(path, caption, width, max_h=None):
        if path not in num:
            return
        if MD:
            rel = path[len(a.prior) + 1:] if path.startswith(a.prior + '/') else os.path.basename(path)
            link = (a.fig_dir.rstrip('/') + '/' + rel) if a.fig_dir else path
            md.append(f'![Figure {num[path]}]({link})\n\n*Figure {num[path]}.* {to_md(caption)} `{os.path.basename(path)}`')
            return
        w, h = Image.open(os.path.join(RUN, path)).size
        W, H = width, width * h / w
        if max_h and H > max_h:
            W, H = W * max_h / H, max_h
        img = RLImage(os.path.join(RUN, path), width=W, height=H)
        img.hAlign = 'CENTER'
        story.append(KeepTogether([img, Paragraph(f'<b>Figure {num[path]}.</b> {caption} '
                                                  f'<font name="DVM" size="7.2" color="#6f6e69">{path}</font>', cap)]))

    def table(rows, widths):
        if MD:
            r0 = [to_md(c, True) for c in rows[0]]
            md.append('\n'.join(['| ' + ' | '.join(r0) + ' |', '|' + '---|' * len(r0)]
                                 + ['| ' + ' | '.join(to_md(c, True) for c in r) + ' |' for r in rows[1:]]))
            return
        data = [[Paragraph(str(c), cellb if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
        t = Table(data, colWidths=widths, hAlign='LEFT')
        sty = [('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LINEBELOW', (0, 0), (-1, 0), 0.6, INK2),
               ('LINEBELOW', (0, -1), (-1, -1), 0.4, RULE), ('TOPPADDING', (0, 0), (-1, -1), 2.5),
               ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5), ('LEFTPADDING', (0, 0), (-1, -1), 4),
               ('RIGHTPADDING', (0, 0), (-1, -1), 4)]
        sty += [('LINEBELOW', (0, i), (-1, i), 0.25, RULE) for i in range(1, len(rows) - 1)]
        t.setStyle(TableStyle(sty))
        story.extend([t, Spacer(1, 8)])

    nrep, ch, sw, bu, th = len(runs), st.get('chains'), st.get('sweeps'), st.get('burn'), st.get('thin')
    refname = ref or 'the reference model'

    # title
    para(a.title, title)
    para('This workflow samples the Bayesian posterior of the annual rate of every rupture in an NZSHM22 rupture set, '
         'from the same constraints and a stated prior, with an exact Gibbs sampler. It is an alternative to the NZSHM22 '
         'inversion summarized below.')
    on_draw = [v[0] for v in on.values()]               # ruptures on per draw, each replicate
    floor_m = f'{floor:g}'.replace('-', '−')             # the floor's exponent with a minus sign
    per_col = n_nnz / n_cols if n_nnz and n_cols else None
    head('Predecessors, and why this workflow')
    para('The 2022 New Zealand National Seismic Hazard Model (NZSHM22) builds its fault-based earthquake rates by an '
         'inversion (Gerstenberger et al., 2022, 2024) that follows the UCERF3 recipe (Field et al., 2014; Page et al., '
         '2014) in OpenSHA (Milner and Field, 2023): each rupture in a rupture set (411,270 for the crustal faults) gets an '
         'annual rate such that the predicted slip rates, paleoseismic event rates and regional magnitude-frequency '
         'distribution (MFD, from a regional rate N of M ≥ 5 earthquakes and a b-value) match their targets: a linear '
         'system <i>G m</i> ≈ <i>d</i> with far more '
         'unknowns than independent data. NZSHM22 solves it by fast simulated '
         'annealing (Szu and Hartley, 1987) from all rates at zero, over about 3 billion iterations. Each '
         'logic-tree branch gets one solution, with a few hundred to about 1,700 crustal ruptures at non-zero rates.')
    para('That leaves three things this workflow sets out to supply:'
         '<br/>• <b>The range of rates the data allow, carried into hazard.</b> The data fix sums of rates far better '
         'than single rates'
         + (f' (here <i>G</i> has rank {fmt(rank)} for {fmt(n_cols)} unknowns)' if rank and n_cols else '') + '. Each '
         'annealing run lands on a different model depending on its seed (Gerstenberger et al., 2022), but a branch keeps '
         'one. Here the whole set is sampled as a Bayesian posterior: every rate and derived quantity gets a mean and a '
         'spread, and representative draws carry it into hazard.'
         '<br/>• <b>Freedom from the annealing’s settings, weighting and nuances.</b> Combining slip rates, the MFD and paleo '
         'rates into one objective needs a weight on each, set subjectively for the subduction interfaces and, for the '
         'crustal faults, rebalanced as the inversion runs until each fits equally well relative to its uncertainties (by '
         'its own chosen misfit measure): '
         'either way a choice, to be treated as epistemic uncertainty (Gerstenberger et al., 2024). Here each datum counts '
         'by its own uncertainty in the likelihood'
         + (', and this run then draws a weight for each data type with the rates, so each is fitted about as its '
            'uncertainties, scaled, say it should be (DATATYPES_EQUAL \u2018learned\u2019, ' f'step {SN["model"]}' ')' if gwl else
            ', and this run then weights the data types to count equally (DATATYPES_EQUAL, ' f'step {SN["model"]}' '), a weighting fixed in '
            'advance by how many measurements each type has, not tuned to the fit' if gwts else
            ', and this run then weights the data types to carry the same total relative precision (REWEIGHT \u2018equal-weight\u2019, '
            f'step {SN["model"]}' '), a weighting fixed in advance from the likelihood\u2019s own curves, not tuned to the fit' if gwe
            else ', with no weights between data types')
         + (', and the MFD bins’ uncertainties too come from N and b (MFD_GR)' if mfdgr else
            '; with MFD_GR even the MFD bins’ uncertainties come from N and b rather than a set level') + '. The '
         'annealing’s perturbations, cooling schedule, start and iteration count also shape its solution; a posterior '
         'does not depend on how it is sampled (' f'step {SN["convergence"]}' ').'
         '<br/>• <b>Ability to fit the constraints within their own inherent PDFs rather than as Gaussian misfits in '
         'rate.</b> The inversion scores every constraint as a Gaussian in rate: each slip rate with one symmetric sd; each '
         'paleo site with a symmetric sd about its best estimate, though its recurrence-interval PDF is lopsided (its '
         'one-sigma range a median 1.9 times longer below than above) and a Gaussian caps the cost of predicting no events '
         'there; each MFD bin with a set relative uncertainty. Here each is scored in the space its uncertainty was worked '
         'out in: slip rates by ' + ('their exact' if exact_slip else 'split normals of their') + ' timeframe-corrected '
         'densities from the NZ Community Fault Model (Seebeck et al., 2023; Coffey et al., accepted); paleo sites by their '
         'recurrence-interval PDFs in years; MFD bins ' + ('by their own PDFs from N and b.' if mfdgr else
                                                            'half in rate and half in log10.'))

    head('The Gibbs sampler, and why it suits this problem', new_page=True)
    para('A Markov chain Monte Carlo (MCMC) sampler draws a sequence of models whose distribution settles on the '
         'posterior: the models that fit the data, each weighted by how well it fits and by the prior. A Gibbs sampler does '
         'it one unknown at a time: it draws each rupture’s rate from its exact distribution given all the other rates '
         f'and the data, then moves to the next rupture; one sweep updates all {fmt(n_cols)} rates. Three things make that '
         'efficient here:'
         '<br/>• <b>Each update is exact and cheap.</b> A rate enters the predictions linearly, so with the others fixed '
         'its misfit is a quadratic in it (or, for the terms scored in log space, a smooth one-dimensional function), and '
         'one rupture’s column of <i>G</i> holds only '
         + (f'{per_col:.0f} nonzero entries on average' if per_col else 'a few dozen nonzero entries') + '. With each '
         'chain’s residuals kept current, an update reads one sparse column and draws from a one-dimensional '
         'distribution exactly: there is no step size to tune and no update wasted by a step that was too large.'
         '<br/>• <b>Hard constraints become simple limits.</b> Positivity, the monotonic MFD and the plate rate each '
         'become, for one rate with the others fixed, a range of allowed values, so every draw keeps them exactly instead '
         'of paying a penalty for breaking them.'
         '<br/>• <b>Switching a rupture on or off is part of its update.</b> Under spike-and-slab each update decides '
         'exactly whether the rupture is off or on, so the chains move between sparser and denser models as the data allow.')
    dec = re.search(r'up to R_j \(([\d.]+) to ([\d.]+) decades', log0 or '')   # the slab's span, from the run's log
    para('<b>Why in log rate.</b> The rates that matter span '
         + (f'{float(dec.group(1)):.1f}–{float(dec.group(2)):.1f} decades' if dec else 'about seven decades')
         + f', from the slab floor of 10<super>{floor_m}</super> per year up to each magnitude bin’s target. Each rupture '
         'that is on is '
         'updated by a slice sampler (Neal, 2003) in the logarithm of its rate, so its steps are proportional to its own '
         'size: a rate near 10<super>−8</super> per year and one near 10<super>−3</super> move equally readily in relative '
         'terms, where any fixed step in linear rate would be far too large for the first or far too small for the second. '
         'The prior is uniform in log rate as well, so the update works in the variable the prior is flat in. Log space '
         'also matches what matters downstream: hazard responds to rates over orders of magnitude, and the MFD and paleo '
         'misfits are themselves scored partly in log space.')
    para('<b>Where it is slow.</b> One rate at a time is slow where rates are strongly correlated. Near-duplicate '
         'ruptures'
         + (f' ({fmt(dup)} pairs with cosine similarity above {swc:g})' if dup else '') + ' can trade rate between them almost '
         'freely, which single-rate updates do only in small steps; swap moves, which exchange two such ruptures’ '
         'rates in one step, address this. The slowest quantities are the fractions of ruptures on in the highest '
         'magnitude bins, which change only as individual ruptures switch (' f'step {SN["convergence"]}' ').')

    if not a.no_alternatives:                        # the section on other samplers (left out of the README)
        head('Other ways to explore the model space', new_page=True)
        para('The sampler suits this problem’s shape: hundreds of thousands of unknowns, a sparse linear forward model, '
             'exact zeros and hard limits. How other approaches would fare, judged from how they scale (none was run here):'
             '<br/>• <b>Simulated annealing</b> (NZSHM22, UCERF3) is an optimizer: the spread of many runs reflects the search '
             '(seed, start, stopping point), not a stated probability.'
             '<br/>• <b>Random-walk Metropolis</b> must step small enough for the most tightly fit direction; with '
             f'{fmt(n_cols)} unknowns on scales many decades apart, nearly every proposal is rejected or barely moves.'
             '<br/>• <b>Hamiltonian Monte Carlo and NUTS</b> (Neal, 2011; Hoffman and Gelman, 2014) move all rates along the '
             'gradient, at about a Gibbs sweep’s cost, and excel on smooth, correlated posteriors. But spike-and-slab’s '
             'exact zeros are discrete, which they cannot sample; the hard limits need reflections or transformations (log rate '
             'makes a funnel near the floor); and the stiffest direction (sums fit within a few percent) sets a step size that '
             'leaves the loosest (single rates unresolved over decades) thousands of steps from mixing. The discreteness is the '
             'single point of slowdown.'
             '<br/>• <b>The Neighbourhood Algorithm</b> (Sambridge, 1999a, 1999b) partitions parameter space into Voronoi '
             f'cells around the models tried: effective for tens of unknowns, unable to cover {fmt(n_cols)}.'
             '<br/>• <b>Ensemble samplers</b> (Goodman and Weare, 2010) need more walkers than twice the number of unknowns. '
             '<b>Parallel tempering</b> helps with separated modes, around an inner sampler such as this one, at several times '
             'its cost.'
             '<br/>• <b>Analytic and approximate posteriors</b> (Gaussian, Laplace, variational) are fast, but the exact zeros, '
             'hard limits and long tails toward zero break their assumptions.'
             '<br/>• <b>This Gibbs sampler</b>’s single point of slowdown is correlation its one-at-a-time updates cannot '
             'cross in one move: near-duplicate ruptures (handled by the swaps) and the fraction on in each bin. Its cost per '
             'sweep grows only with the nonzero entries of <i>G</i>, so it scales to the full rupture sets.')
    para('<i>References.</i> Coffey, G. L., et al. (accepted), Reassessing geologic fault slip rates and their '
         'uncertainties in Aotearoa New Zealand, <i>Bull. Seismol. Soc. Am.</i> Field, E. H., et al. (2014), <i>Bull. Seismol. Soc. Am.</i> 104, 1122–1180 (UCERF3). '
         'Gerstenberger, M. C., et al. (2022), <i>GNS Science Report</i> 2022/47, doi:10.21420/2EXG-NP48; (2024), '
         '<i>Bull. Seismol. Soc. Am.</i>, doi:10.1785/0120230165 (the NZSHM22 seismicity rate model). '
         + ('' if a.no_alternatives else 'Goodman, J., and J. Weare (2010), <i>Commun. Appl. Math. Comput. Sci.</i> 5, '
            '65–80. Hoffman, M. D., and A. Gelman (2014), <i>J. Mach. Learn. Res.</i> 15, 1593–1623. ')
         + 'Milner, K. R., and E. H. Field (2023), <i>Bull. Seismol. Soc. Am.</i>, '
         'doi:10.1785/0120230122. Neal, R. M. (2003), <i>Ann. Stat.</i> 31, 705–767 (slice sampling)'
         + ('. ' if a.no_alternatives else '; (2011), in <i>Handbook of Markov Chain Monte Carlo</i>, CRC Press, '
            '113–162 (HMC). ')
         + 'Page, M. T., et al. (2014), <i>Bull. '
         'Seismol. Soc. Am.</i> 104, 1181–1204 (the UCERF3 grand inversion). Seebeck, H., et al. (2023), <i>N. Z. J. '
         'Geol. Geophys.</i> (the NZ Community Fault Model, version 1.0). '
         + ('' if a.no_alternatives else 'Sambridge, M. (1999a, b), <i>Geophys. J. Int.</i> 138, 479–494 and 727–746. ')
         + 'Szu, H., and R. Hartley (1987), <i>Phys. Lett. A</i> 122, 157–162.')

    head('This run, step by step', new_page=True)
    para(f'The sections below follow the notebook {tt("cru_workflow.ipynb")} step by step for one run; each figure is '
         'one this run wrote.')

    head(f'{SN["inputs"]}. Inputs and configuration')
    para((f'The inputs (<i>G</i>, {fmt(raw_rows)} rows by {fmt(raw_cols)} ruptures, {fmt(raw_nnz and raw_nnz / 1e6, "{:.1f}")} '
          f'million nonzeros, and <i>d</i>) are built from the OpenSHA rupture set in {tt(data_name)}.' if from_rs else
          f'The inputs are the inversion matrices in {tt(data_name)}: {tt(cfg.get("a_file", "cru_A.txt"))} (<i>G</i>, '
          f'{fmt(raw_rows)} rows by {fmt(raw_cols)} ruptures, {fmt(raw_nnz and raw_nnz / 1e6, "{:.1f}")} million nonzeros) '
          f'and {tt(cfg.get("d_file", "cru_D.txt"))} (<i>d</i>).')
         + (f' The OpenSHA solution for the rupture set ({tt(refname)}) supplies the fault geometry, the named faults and '
            'a reference model, drawn in black on every figure.' if ref else '')
         + ' One configuration cell sets everything; this run used:')
    dtm_txt = {False: 'no balance term: the Gaussian misfit alone', True: 'a balance term, one weight for every data type',
               'zero-model': 'a balance term, each data type\u2019s own weight'}.get(dtm, str(dtm))
    table([['setting', 'value', 'meaning']]
          + ([['run', '', f'<font name="DVM" size="7">{run_name}</font>; started {t_start or "n/a"}'
               + (f', last step {t_end}' if t_end else '')]] if not a.no_preamble else []) + [
           ['SLIP_SECTIONS', repr(cfg.get('slip_sections')), 'how the slip-rate rows count (\u2019auto\u2019: each fault '
            'section\u2019s slip rate as one measurement, however many subsections it is copied to)'],
          ] + ([['MFD_UNCERTAINTY', repr(cfg.get('mfd_uncertainty')), 'the MFD bins\u2019 uncertainty level, not as the inputs '
                 'give them (a fixed setting since 2026-11-18, here for a sensitivity test)']]
               if cfg.get('mfd_uncertainty') not in (None, 'as-given') else []) + ([['MFD_GR', mgr_txt, 'each MFD bin scored by its own target PDF in log rate, propagated from b, N(M\u22655) and the N scaling '
                 'through NZSHM22\u2019s partitioning of the total GR (less the off-fault and sub-seismogenic MFDs; mfd_gr.py), '
                 'in place of cru_D\u2019s targets (gibbs.py --mfd-misfit pdf)']]
               if mfdgr else []) + ([[f'{nm}_BAND', repr(g_band[k]) if g_band[k] in (None, 'positive') else f'{float(g_band[k]):g}',
                 (f'each {k} prediction kept above zero (a hard constraint)' if g_band[k] == 'positive' else
                  f'each {k} prediction kept within a factor {float(g_band[k]):g} of its target (a hard constraint)'
                  if g_band[k] else 'no limit')] for nm, k in (('SLIP', 'slip-rate'), ('PALEO', 'paleo'))
                 if (nm == 'SLIP' and 'slip_band' in cfg) or (nm == 'PALEO' and pband_set)]
                + [[f'{nm}_BAND_SOFT', 'None' if not g_soft[k] else f'{float(g_soft[k]):g}',
                    f'each {k} prediction within {dec(float(g_soft[k]))} of its target at 1 sd (a soft band: a penalty on '
                    'the log ratio of prediction to target, beside the misfit)' if g_soft[k] else 'no soft band']
                   for nm, k in (('SLIP', 'slip-rate'), ('PALEO', 'paleo')) if (nm == 'SLIP' and 'slip_band_soft' in cfg) or (nm == 'PALEO' and pband_set)]
                + ([['MISFIT', repr(amis), {'linear': 'every group scored linearly: the slip rates by their split normals, the '
                     'MFD bins and the paleo rows by the inputs\u2019 Gaussians in rate',
                     'log10': 'every group scored in log: the slip rates and the MFD bins by Gaussians in log10(prediction / '
                     'target) with sd log10(1 + sd / target) on each side (sd the effective one, the template weights\u2019 '
                     'included), the paleo rows by each site\u2019s recurrence-interval PDF in years',
                     'half': 'every group half linear and half log: half the linear misfit plus half the log one above (the '
                     'paleo rows: half the Gaussian in rate, half the PDF in years), the geometric mean of the two densities, '
                     'with the same sds; an order of magnitude off is unlikely, two far more so'}.get(amis, str(amis))
                     + '; every prediction kept above zero']] if amis else [])
                + [[f'MISFIT_{g_.upper()}', repr(gmis[g_]), dict(zip(gnames[g_], (lin_, log_, 'half linear, half log: '
                    + half_ + ', with the same sds'))).get(gmis[g_], EXACT_SET if gmis[g_] == 'exact' else str(gmis[g_]))
                    if not (g_ == 'mfd' and mfdgr) else ('set aside by MFD_GR: the bins scored by their own PDFs in log rate '
                                                        '(\u22122 ln of each bin\u2019s density, from N, b and the N scaling)')]
                   for g_, lin_, log_, half_ in (
                       ('slip', 'the slip rates scored linearly, by their split normals',
                        'the slip rates scored in log, by Gaussians in log10(prediction / target) with sd log10(1 + sd / '
                        'target) on each side (sd the effective one, the template weights\u2019 included)',
                        'half their split normals plus half the Gaussian in log10'),
                       ('mfd', 'the MFD bins scored linearly, by the inputs\u2019 Gaussians in rate',
                        'the MFD bins scored in log, by Gaussians in log10(total / target) with sd log10(1 + sd / target)',
                        'half their Gaussians plus half the Gaussian in log10'),
                       ('paleo', 'the paleo rows scored linearly, by the inputs\u2019 Gaussians in rate',
                        'the paleo rows scored by each site\u2019s recurrence-interval PDF in years',
                        'half their Gaussians in rate plus half the PDF in years')) if mixed]
                + ([['PALEO_MISFIT', repr(pmis), 'the paleo rows scored by each site\u2019s recurrence-interval PDF in years '
                    '(\u22122 ln of its density, a curve through its quantiles with its mode at 1/bestEstimate'
                    + ('' if pband_set else '; each paleo prediction kept above zero') + '), in place of '
                    'the Gaussian' if pmis == 'years' else 'the paleo rows\u2019 Gaussian, as the inputs give it'
                    if pmis == 'gaussian' else 'the paleo rows scored by their curves\u2019 density in log rate']] if not amis and not mixed else [])
                + ([['MFD_MISFIT', repr(mmis), 'each MFD bin\u2019s total scored in log10, ((log10 total \u2212 log10 R<sub>j</sub>) / '
                    's<sub>j</sub>)\u00b2 with s<sub>j</sub> = log10(1 + \u03c3<sub>j</sub>/R<sub>j</sub>), each bin kept above zero, in '
                    'place of the Gaussian' if mmis == 'log10' else 'the bins\u2019 Gaussian in rate, as the inputs give it']] if not amis and not mixed else [])
                + [
                   ['CFM_SLIPRATES', str(cfm), ('each slip rate in mm/yr from the NZ Community Fault Model ' if exact_slip else
                                                'each slip rate a split normal in mm/yr from the NZ Community Fault Model ')
                    + (f'corrected for its timeframe (CFM_TIMEFRAME) and scaled as a whole by {srf:g}, the slip sums too' if ctf else
                       f'scaled as a whole by {srf:g} (SR_min and SR_max at {cfm_ns:g} sd from SR_pref, times {cfm_fa:g}), the slip sums too')
                    if cfm else 'the slip rates\u2019 Gaussians, as the inputs give them'],
                   *([['CFM_PREF', repr(cpref), 'SR_pref as each split normal\u2019s ' + ('median (each shifted, its sds kept)'
                       if cpref == 'median' else 'mode, the most likely slip rate')],
                      ['CFM_ROUNDING', str(cround), 'each side\u2019s sd widened in quadrature by the rounding of the fault\u2019s '
                       'numbers, each known to half the finest step among them as written' if cround else 'the CFM\u2019s numbers as written']]
                     if old_cfm else []),
                   ['CFM_TIMEFRAME', str(ctf), 'each fault\u2019s slip rate corrected for its timeframe (Coffey et al.): '
                    + ('the corrected distribution itself scores each slip rate (MISFIT_SLIP \'exact\'); a split normal '
                       'through its 16%, 50% and 84% points sets each row\u2019s centre and scale' if exact_slip else
                       'a split normal through the corrected distribution\u2019s 16%, 50% and 84% points'
                       if cfg.get('cfm_timeframe_shape') == 'fit' else
                       'the corrected distribution\u2019s mode and 2.5% and 97.5% points in place of SR_pref, SR_min and SR_max, '
                       'no further multiplier') if ctf else 'the CFM\u2019s SR_pref, SR_min and SR_max'],
                   ['CFM_TEMPLATE_RHO', 'None' if ctmpl is None else f'{float(ctmpl):g}',
                    'faults of quality codes 2\u20135 with identical SR_pref / SR_min / SR_max correlated, each weighted '
                    f'1/\u221a(1 + (n \u2212 1) \u00d7 {float(ctmpl):g}) in a group of n' if ctmpl is not None
                    else 'every fault\u2019s slip rate an independent measurement'],
                   ['CFM_RATE_LINKS', str(clinks), 'also faults whose rate the CFM borrowed from another (named as the '
                    'source, or an identical triple nearby or of the same name), each weighted 1/\u221a(1 + m \u00d7 \u03c1) for '
                    'its m correlated faults'
                    if clinks else ('the templates alone' if ctmpl is not None else 'off (with CFM_TEMPLATE_RHO only)')],
                   ['SLIP_RATE_FACTOR', f'{srf:g}', 'the assumed fraction of each fault\u2019s slip rate the ruptures take up, '
                    'scaling each slip-rate distribution as a whole, target and sd' + (' (the inputs\u2019 own)' if srf == 0.8 else '')],
                   *([['SLIP_SD_MULTIPLIER', f'{sdx:g}', 'each slip-rate sd this many times its uncertainty'
                       + ', before the slip-rate factor' + (' (the inputs\u2019 doubling)' if sdx == 2 else ' (the uncertainties as given)'
                          if sdx == 1 else ' (with 0.8, the inputs\u2019 slip rates exactly as given)' if sdx == 2.5 else '')]] if old_cfm else [])]
                if grp else
                [['BAND', repr('positive') if positive else f'{band:g}' if band else 'None',
                  'every prediction kept above zero (a hard constraint)' if positive else
                  f'every prediction kept within a factor {band:g} of its target (a hard constraint)' if band else
                  'neither positivity nor the band'],
                 ['BAND_SOFT', 'None' if not tau else f'{tau:g}',
                  f'each prediction within {dec(tau)} of its target at 1 sd (a soft band: a penalty on the log ratio of '
                  'prediction to target, beside the misfit)' if tau else 'no soft band']]) + [
          ] + ([['MFD_MONO_OVERALL', 'True', 'the whole MFD non-increasing: no magnitude bin\u2019s total plus the fixed '
                 'off-fault and sub-seismogenic rates there above its lower neighbour\u2019s (a hard constraint, gibbs.py '
                 '--mfd-monotonic overall)']] if mono_ov else []) + (
          [['MFD_MONO_RUPTURES', 'True', 'no magnitude bin\u2019s total above its lower neighbour\u2019s where the '
            'targets do not rise' + (f', and where they rise, the rise capped {rise_cap[2]:g} sd above the target '
                                     'difference' if rise_cap else '') + ' (a hard constraint, gibbs.py --mfd-monotonic ruptures)']]
           if mono_ru else []) + (
          [['REWEIGHT', repr(rwname or 'even-RMS'), 'each data group\u2019s weight on its log likelihood (the slip rates, the MFD, the paleo '
            'sites) adjusted over burn-in as OpenSHA\u2019s even-fit reweighting does, until every group\u2019s RMS misfit (its '
            'misfit over its expected value, square-rooted) is the same, then frozen for every chain (gibbs.py --group-weights '
            'even); \u03c7\u00b2 as fitted and each group\u2019s misfit are reported unweighted']] if rwmode == 'even' else
          [['REWEIGHT', repr(rwname or 'even-MAD'), 'each data group\u2019s weight on its log likelihood (the slip rates, the MFD, the '
            'paleo sites) adjusted over burn-in by OpenSHA\u2019s even-fit rule, on each group\u2019s mean absolute deviation '
            'per measurement (a slip section, a bin, a site: the root of its misfit over its expected misfit), over its value '
            'were the uncertainties right, until it is the same for every group, then frozen for every chain (gibbs.py '
            '--group-weights even-mad); \u03c7\u00b2 as fitted and each group\u2019s misfit are reported unweighted']] if rwmode == 'even-mad' else
          [['REWEIGHT', repr(rwmode), 'each data group\u2019s weight on its log likelihood drawn with the rates, per chain, at '
            'every recorded draw, '
            + ('every group with the same Gamma shape, so each pulls on the rates by the same share of the log of its misfit '
               'whatever its number of measurements (its prior Jeffreys\u2019 truncated to 1/100-100; gibbs.py --group-weights '
               'learned-equal)' if rwmode == 'learned-equal' else
               (f'each under a Gamma({cfg["reweight_nu"] / 2:g}, {cfg["reweight_nu"] / 2:g}) prior, mean 1 (\u03bd = '
                f'{cfg["reweight_nu"]:g}), ' if cfg.get('reweight_nu') else 'Jeffreys\u2019 prior, ')
               + 'so each group settles where its misfit matches its uncertainties (variance components, '
               'Fukuda & Johnson 2010; gibbs.py --group-weights learned' + (' --group-weights-nu' if cfg.get('reweight_nu') else '') + ')')
            + '; \u03c7\u00b2 as fitted and each group\u2019s misfit are reported unweighted']] if gwl else
          [['REWEIGHT', repr(rwname or 'equal-count'), 'each data group\u2019s log likelihood weighted so that the slip rates (with the summed '
            'slip rates), the MFD bins and the paleo rates count equally, each a third of their effective measurements in all '
            '(gibbs.py --group-weights); \u03c7\u00b2 as fitted and each group\u2019s misfit are reported unweighted']] if gwts else
          [['REWEIGHT', repr(rwname or 'equal-weight'), 'each data group\u2019s log likelihood weighted so that the slip rates, the MFD '
            'bins and the paleo rates carry the same total relative precision (what shifting all of a group\u2019s predictions '
            'by a relative \u03b5 costs, from the curvature of each row\u2019s misfit as fitted), the total expected misfit kept; '
            'fixed from the cleaned problem before sampling (gibbs.py --group-weights equal-weight); \u03c7\u00b2 as fitted and '
            'each group\u2019s misfit are reported unweighted']] if gwe else []) + (
          [['MFD_GR_TAU', f'{mtau:g}', f'the bins scored jointly about each draw\u2019s G-R curve, its b and level drawn under '
            f'MFD_GR\u2019s priors; '
            + (f'their departure from it a random walk in log10 rate of sd {mtau:g} decades per \u221a(unit of magnitude), '
               f'each 0.1 step within about {100 * (10 ** mtau_step - 1):.1f}% of the curve\u2019s and the mean level within '
               f'{mtau:g} decades' + (' (both divided by the square root of the MFD\u2019s learned weight)' if gwl else '')
               if mtau_unit else
               f'each pair of neighbouring bins\u2019 step within about {100 * (10 ** mtau - 1):.0f}% of the curve\u2019s, '
               'their mean level within the same')
            + ' (gibbs.py --mfd-gr-tau), in place of each bin\u2019s own PDF']]
          if mtau else []) + (
          [['MFD_GR', 'summary', 'the MFD scored by the model\u2019s own b and N5: its rate above M6.8 and its mean magnitude '
            '(Aki\u2019s sufficient statistics) against their Gaussian under the catalogue\u2019s b, N5 and N scaling through '
            'NZSHM22\u2019s partitioning, the bins\u2019 shape otherwise free (gibbs.py --mfd-summary)']] if msum else []) + (
          [['NEUTRAL_PRIOR', 'True', 'each rupture\u2019s prior odds of being on weighted (each bin\u2019s weights averaging 1) '
            'so that the prior\u2019s own slip-rate profile has the targets\u2019 shape rather than the rupture set\u2019s '
            'combinatorial one (neutral_prior.py; gibbs.py --neutral-prior)']] if cfg.get('neutral_prior') else []) + [['SLIP_ALONG_RUPTURE', repr(dsr), 'each rupture’s slip spread along its subsections: '
          + ('UCERF3’s sqrt-sine taper by area, its average kept (less near the ends, up to 1.31 times it mid-rupture)'
             if dsr == 'tapered' else 'the same average slip on each, as the inputs have it')],
          ['MOMENT_CONSTANT', f'{mcon:g}', 'c in M\u2080 = 10^(1.5 Mw + c) N m, each rupture\u2019s average slip M\u2080 / (\u03bcA) '
           '(\u03bc 3\u00d710\u00b9\u2070 Pa, M = log\u2081\u2080 A + 4.2, A in km\u00b2): '
           + ('NZSHM22\u2019s, the rupture set\u2019s own slips' if mcon == 9.05 else
              f'every slip {10 ** (mcon - 9.05):.3f} times the rupture set\u2019s (NZSHM22\u2019s 9.05)')],
          ['CSEP_REGION', str(eepr), 'the faults entirely outside the CSEP region (the gridded seismicity\u2019s '
           'footprint) whose ruptures reach no fault inside it left out, with their slip rates and ruptures (written as '
           '0); a fault partly outside, or linked to the region by a rupture, kept whole with all its ruptures, and the '
           'whole Alpine Fault'
           if eepr else 'every subsection and rupture of the rupture set, inside the CSEP region or not'],
          ] + ([['TRACE_JUMP_MAX', f'{tjmax:g}',
           'every rupture with no jump between faults over ' + f'{tjmax:g}' + ' km trace to trace (NZSHM22 limits jumps to 15 km '
           'in 3D, between the faults\u2019 surfaces); the others left out (written as 0) (a retired setting, set for this run)']]
           if tjmax is not None else []) + [
          ['TURN_MAX', 'False' if turnmax is None else f'{turnmax:g}',
           f'every rupture turning more than {turnmax:g} degrees from one subsection\u2019s orientation to the next\u2019s, along '
           'the rupture, left out (written as 0); conjugate faults turn about 120, doubling back 180' if turnmax is not None else
           'every rupture of the rupture set, however it turns from fault to fault'],
          ['MMIN', f'{jmin:g}', f'the smallest magnitude kept: every rupture binned below it (or below its sections\u2019 '
           f'minimum magnitude, at least this) left out in cleaning' + (' (NZSHM22\u2019s 6.8)' if jmin == 6.8 else '')],
          ['JUNCTION_CUTS', f'{jcut:g}' if jcut else 'None',
           (f'the rupture set with pieces of its ruptures added, each cut at a junction between two faults whose slip rates '
            f'are equal with probability below {jcut:g} (from their exact densities), M \u2265 {jmin:g}, not already in the '
            'set; the through-going ruptures kept (junction_cuts.py)') if jcut else 'the rupture set as it is'],
          ['SPLIT_MERGE', f'{smrg:g}', f'{smrg:,} split/merge proposals per chain per sweep (gibbs.py --split-merge): one '
           'rupture\u2019s rate moved to two shorter ruptures that make it up, or back; they change how fast the sampler '
           'mixes, not the posterior' if smrg else 'no split/merge moves']] + [
           ['CROSS_SECTIONS', repr(xsec), 'the strips of cross-sections perpendicular to the plate motion that SLIP_SUM '
            + ('and PLATE_RATE use' if plate and pxsec == xsec else 'uses') + f', 8.5 km wide {xsec_txt}'
            + (' (PLATE_RATE’s cap applies to every strip, over all of New Zealand)' if plate and pxsec != xsec else '')],
           ['SLIP_SUM', str(bool(ssum)),
            'the slip along the plate motion (each fault\u2019s slip vector projected on it) summed along each '
            'cross-section perpendicular to it, against the targets\u2019 sums (a soft term)' if ssum else 'not added']]
          + ([['SLIP_SUM_L0', f'{l0:g}', f'the summed slip rates\u2019 weight: each {l0:g} km of the plate boundary counts '
               'as one measurement']] if ssum else [])
          + ([['(strip weights)', repr(ssw), 'each subsection\u2019s weight in a strip\u2019s sum: the share of the strip\u2019s '
               'cross-sections that cross it, so a fault counts once however many of its subsections the strip holds (as the '
               'plate rate counts it)' if ssw == 'crossings' else 'each subsection\u2019s weight in a strip\u2019s sum: the '
               'fraction of its own extent inside the strip (before 2026-11-26), which counts a fault with short subsections '
               'once per subsection']] if ssum else [])
          + ([['PLATE_RATE', f'{plate[1]:g}' if plate[0] is None else f'({plate[0]:g}, {plate[1]:g})',
               f'each strip\u2019s share of the plate rate {plate_txt} (a hard constraint, gibbs.py --plate-rate'
               + ('; PLATE_RATE = True: at SLIP_RATE_FACTOR' if 'misfit' in cfg else '') + ')']] if plate else [])
          + ([['DOWN_THE_MIDDLE', str(dtm), dtm_txt]] if dtm else [])   # a fixed setting since 2026-11-17: shown when on
          + [['FLOOR', f'{floor:g}', f'the lowest rate an active rupture can take, 10<super>{floor:g}</super> per year'],
          ] + ([['PRESET', repr(preset), f'{nrep} replicates' + (f' (of the preset\u2019s {st["replicates"]}; stopped early)'
                                     if st.get('replicates') and nrep < st['replicates'] else '') + f' × {ch} chains × {fmt(sw)} sweeps (burn-in {fmt(bu)}, a draw kept '
            f'every {th})']] if rmin is None else
               [['RUN_MINUTES', f'{rmin:g}', ('the run\u2019s length; ' if not plan.get('fixed') else 'a fixed plan (a test): ')
                 + f'{nrep} replicate' + ('s' if nrep != 1 else '') + (f' (of the plan\u2019s {st["replicates"]}; stopped early)'
                 if st.get('replicates') and nrep < st['replicates'] else '') + f' × {ch} chains × {fmt(sw)} sweeps (burn-in '
                 f'{fmt(bu)}, a draw kept every {th})' + (f', planned from a calibration ({plan["sweep_s"]:.3f} s per sweep) '
                 f'to take about {plan["expected_min"]:.0f} min in all' if plan.get('sweep_s') else '')],
                ['TARGETS', repr(targets), 'the convergence verdict\u2019s targets (check_convergence.py)']]) + [
           ['REPRESENTATIVES', str(reps), 'representative draws for hazard, equally weighted, evenly spaced over the kept draws']],
          [3.7 * cm, 3.3 * cm, FW - 7.0 * cm])

    head(f'{SN["cleaning"]}. Cleaning and diagnostics', new_page=True)
    para(f'Cleaning ({tt("preliminaries.py")}) turns the raw system into the problem the sampler sees. '
         + (f'With MFD_GR it builds that system from the rupture set alone ({tt("rupture_set_inputs.py")}; '
            f'{tt("cru_A.txt")} and {tt("cru_D.txt")} are not read), in the inputs\u2019 form: the slip-rate rows from each '
            'rupture\u2019s average slip, the magnitude bins from its magnitude and the paleo rows from UCERF3\u2019s '
            f'probability that each site sees it; {fmt(removed)} ruptures below their sections\u2019 minimum magnitude '
            '(the larger of 6.8 and the smallest rupture confined to the section\u2019s fault, compared by 0.1 bin, as '
            'NZSHM22 has it) are removed (at rate 0 in every output). ' if from_rs else
            f'The {fmt(pen_rows)} penalty rows with very large entries fix {fmt(pen_par)} ruptures at zero, and {fmt(soft)} soft '
            f'zero-forcing rows fix {fmt(soft)} more, so {fmt(removed)} ruptures are removed (at rate 0 in every output). '
            f'{fmt(zero_rows)} rows that then hold no remaining rupture add a constant χ² of {fmt(zero_chi2, "{:.1f}")} that '
            f'no model can change, and are dropped. ')
         + f'What remains is {fmt(n_rows)} rows by {fmt(n_cols)} ruptures: '
         f'{fmt(n_slip)} slip-rate rows, {fmt(n_bins)} MFD bins and {fmt(n_paleo)} paleo rows. '
         + (f'The slip-rate rows form {fmt(n_sec)} fault sections; each section\u2019s rows are divided by √k for its k '
            'subsections, so a section\u2019s slip rate counts once rather than k times. '
            if cfg.get('slip_sections') == 'auto' else '')
         + f'The MFD bin targets run from {fmt(t_lo, "{:.2g}")} to {fmt(t_hi, "{:.2g}")} per year and sum to '
         f'{fmt(t_tot, "{:.4f}")} per year, with relative uncertainties of {fmt(u_lo, "{:.1f}")}% to {fmt(u_hi, "{:.1f}")}%. '
         f'If the stated uncertainties are right, a model drawn from the posterior should have χ² near {fmt(fc)} ± '
         f'{fmt(fc_sd)}: this is the <i>fit check</i>'
         + (', for the Gaussians; with the paleo rows scored by their sites\u2019 recurrence-interval PDFs, each site\u2019s own '
            'expected misfit replaces its Gaussian share in the fit check used below (section 7)'
            if (cfg.get('paleo_misfit') or 'gaussian') != 'gaussian' else ' used below')
         + '. The diagnostics (' + (fref('prelim.png') if 'prelim.png' in num else
                                    f'{tt("prelim.png")} in the run folder, not shown here') + ') show how weakly '
         f'individual rates are determined: <i>G</i> has rank {fmt(rank)}, and the median diagonal of the resolution '
         f'matrix is {fmt(res_med, "{:.3f}")}, so the data fix sums of rates far better than single rates. There are also '
         f'{fmt(dup)} pairs of near-duplicate ruptures (cosine similarity above {swc:g}), which the sampler handles with swap '
         'moves.')
    figure('prelim.png', 'Cleaning diagnostics. Top left: per-rupture scales (the rate at which one rupture alone moves a '
           'prediction by one uncertainty, the most any datum allows it, and an even share of each datum). Top right: the '
           'singular values of <i>G</i>. Bottom left: the resolution diagonal. Bottom right: the best fit\u2019s residuals, '
           'row by row, coloured by data type.', FW * 0.86)

    nn_shown = False
    if has_nnls:                                       # cleaning's best fit, when it made one (tests; --no-nnls since 2026-11-21)
        head(f'{SN["bestfit"]}. The best fit (no prior)')
        nn_shown = any(f in num for f in ('nnls/fig_rate_magnitude_nnls.png', 'nnls/fig_slip_rates_nnls.png',
                                          'nnls/fig_paleo_rates_nnls.png'))
        para(f'Cleaning also computes the best nonnegative least-squares fit (Lawson\u2013Hanson NNLS, {fmt(nn_s)} s). It '
             f'reaches χ² = {fmt(nn_chi2, "{:.1f}")} over the {fmt(n_rows)} rows with only {fmt(nn_nz)} ruptures above zero: '
             f'{fmt(nn_blk.get(sb), "{:.1f}")} from the slip rates, {fmt(nn_blk.get(bb), "{:.1f}")} from the MFD bins and '
             f'{fmt(nn_blk.get(paleo_b), "{:.1f}")} from the paleo rows. Its total rate is {fmt(nn_sum, "{:.4f}")} per year, '
             f'{fmt(nb_pct, "{:+.1f}")}% against the bin targets, with every bin between {fmt(nb_lo, "{:+.1f}")}% and '
             f'{fmt(nb_hi, "{:+.1f}")}%. A fit chooses among all the rates to match far fewer numbers, so its χ² lies well '
             'below the fit check; it is a reference with no prior and the starting point of the chains, not a sample of the '
             'posterior. '
             + (f'{fref("nnls/fig_rate_magnitude_nnls.png", "nnls/fig_paleo_rates_nnls.png")} show its fit to each data type'
                + (f', with {refname} for comparison' if ref else '') + '; the same three figures for the posterior follow in '
                '' f'step {SN["posterior"]}' '.' if nn_shown else
                f'Its fit to each data type is drawn in the run\u2019s {tt("nnls/")} folder (not shown here); the posterior\u2019s '
                'follows in ' f'step {SN["posterior"]}' '.')
             + (f' The best fit leaves {fmt(start_out)} rows outside the band, so the chains cannot start from it as it '
                'stands (' f'step {SN["sampling"]}' ').' if band and start_out else ''))
        figure('nnls/fig_rate_magnitude_nnls.png', 'Best fit: each rupture\u2019s rate against its magnitude bin (ruptures at '
               'zero on the axis at the bottom; dashed: the slab floor), each bin\u2019s target (black line) and total (blue dot)'
               + (f', and {refname}\u2019s bin totals (black squares)' if ref else '') + '. Lower panel: each bin\u2019s total '
               'over its target, with the band within one uncertainty.', FW * 0.6)
        ns_phys = drawn_in('nnls/fig_slip_rates_nnls.txt', 'slip rates in mm/yr')
        np_phys = drawn_in('nnls/fig_paleo_rates_nnls.txt', 'rates per year')
        figure('nnls/fig_slip_rates_nnls.png', 'Best fit: each fault section\u2019s slip-rate target against the predicted '
               'section mean, ' + ('in mm/yr' if ns_phys else 'in units of the section\u2019s measurement uncertainty')
               + ', on linear and log scales' + ('; open squares are the reference\u2019s predictions' if ref else '') + '. '
               + ('Each target\u2019s bar spans one sd either side.' if ns_phys else 'The grey band is within one uncertainty of '
                  'the target.'), FW * 0.8)
        figure('nnls/fig_paleo_rates_nnls.png', 'Best fit: each paleo row\u2019s target against its prediction, '
               + ('in events per year, on linear and log scales; each target\u2019s bars span its site\u2019s own 15.9\u201384.1% '
                  'and 2.3\u201397.7% ranges.' if np_phys else 'in units of its uncertainty, log-log; the shaded bands are '
                  'within one and two uncertainties.'), FW * 0.8 if np_phys else FW * 0.6, max_h=15 * cm)

    head(f'{SN["model"]}. The model: prior, likelihood' + (' and constraints' if hard or tau or ssum else ''), new_page=True)
    para(f'• <b>Prior.</b> Each rupture is either off, with a rate of exactly zero, or on, with a rate that is uniform in log '
         f'rate from 10<super>{floor:g}</super> per year up to its magnitude bin\u2019s target rate (spike-and-slab). The '
         'top is soft, a Gaussian shoulder as wide as the bin\u2019s own uncertainty, since no single rupture can carry more '
         'than its bin\u2019s total. The fraction of ruptures switched on is estimated separately in each bin (uniform prior '
         'on each fraction), so the data decide how many ruptures are active, and the prior puts no pressure on the bin '
         'totals.<br/>• <b>Likelihood.</b> Gaussian, exp(−χ²/2) with the stated uncertainties, except where the items below '
         'score a group otherwise'
         + ('.' if not dtm else ', plus a balance term that penalizes a data type predicted all low or all high.')
         + (f'<br/>• <b>Band.</b> In addition, '
            + (rows_txt(band_g) + ' must lie' if grp else 'every prediction with a positive target (each subsection\u2019s '
               'slip rate, each MFD bin and each paleo rate) must lie')
            + f' within a factor {band:g} of its target, from <i>d</i>/{band:g} to {band:g} '
            '<i>d</i>. This is a hard constraint, a prior that is zero outside it. Its main effect is on faults that share '
            'few ruptures with others: without it the posterior often leaves such faults with no events at all, since '
            'their weak slip-rate targets tolerate a prediction of zero; with it every subsection must slip at no less '
            f'than 1/{band:g} of its target rate. The factor is a modelling choice the data do not make.' if band else '')
         + ('<br/>• <b>Positivity.</b> In addition, '
            + (rows_txt(pos_g) + ' must be above zero' + ('' if allpos else ' (the MFD bins have no such limit)') if grp else
               'every prediction with a positive target (each subsection\u2019s slip rate, each MFD bin and each paleo rate) '
               'must be above zero')
            + ', so at least one rupture is on in each, with no other limit: a hard constraint.' if positive else '')
         + (f'<br/>• <b>A soft band.</b> A penalty beside the misfit on each prediction\u2019s ratio to its target, '
            f'\u00bd (log<sub>10</sub>(prediction / target) / {tau:g})\u00b2, so a prediction {dec(tau)} from its target costs as '
            'much as a one-uncertainty miss in \u03c7\u00b2, on '
            + (' and '.join(f'the {k} rows' + (f' ({dec(float(g_soft[k]))} at 1 sd)' if len(soft_g) > 1 else '') for k in soft_g)
               if grp else 'every row with a positive target')
            + ' (each slip-rate subsection\u2019s term divided by the k subsections of its section, so a section counts once). It ignores each row\u2019s '
            'uncertainty, so it acts where a target is weak and the data alone would accept a prediction near zero; where '
            'a target is strong the Gaussian likelihood already holds the prediction far closer than a decade. A '
            'prediction of zero would cost infinitely much, which is why it comes with positivity. It is recorded apart '
            'from \u03c7\u00b2, on \u03c7\u00b2\u2019s scale (twice its share of the negative log posterior), so the fit check stays over the '
            'data alone.' if tau else '')
         + ('<br/>• <b>The MFD bins in log10.</b> The bins leave the Gaussian likelihood: each bin\u2019s total is scored instead by '
            '((log10 total \u2212 log10 R<sub>j</sub>) / s<sub>j</sub>)\u00b2, s<sub>j</sub> = log10(1 + \u03c3<sub>j</sub>/R<sub>j</sub>), '
            'centred on its target, so a bin 20% high costs a little less than one 20% low; each bin is kept above zero, and '
            'the term is kept exactly by the soft band\u2019s Metropolis steps and recorded apart; \u03c7\u00b2 still counts the '
            'bins\u2019 Gaussian, for comparison.' if mmis == 'log10' else '')
         + ('<br/>• <b>The paleo misfit.</b> The paleo rows leave the Gaussian likelihood: each is scored instead by its site\u2019s '
            'recurrence-interval PDF from the paleoseismic analysis, \u22122 ln of its density in years, measured from its '
            'minimum, a curve through the site\u2019s 2.275, 15.865, 84.135 and 97.725% points with its mode at '
            '1/bestEstimate exactly (the rupture set\u2019s paleo_constraint_data.json)'
            + (f'; {pm_poor} site(s) fit their quantiles to worse than 0.05 decades' if pm_poor else '')
            + '. The ranges are lopsided, and the Gaussian caps a site’s misfit, so this penalizes paleo rates predicted '
            'well below their targets far more; it is kept exactly by Metropolis steps.' if pmis == 'years' else '')
         + ('<br/>• <b>Half linear, half log</b> (MISFIT \'half\'). Every data group is scored by half its linear misfit and half its '
            'log misfit, the geometric mean of the two densities, so each measurement still counts once: the slip rates by '
            'half their split normals and half a Gaussian in log10(prediction / target), the MFD bins by half their Gaussians '
            'and half a Gaussian in log10, both with the same sds (log10(1 + sd / target) on each side, sd the effective one, '
            'the template weights\u2019 included), and the paleo rows by half their Gaussians in rate and half their '
            'recurrence-interval PDFs in years. Near a target the halves agree; away from it the log half grows with the '
            'decades off, so a prediction an order of magnitude off is unlikely, two far more so, and every prediction is kept '
            'above zero. Each log half is kept exactly by Metropolis steps, and \u03c7\u00b2 as fitted counts both halves.'
            if amis == 'half' else '')
         + (f'<br/>• <b>Misfit by data group</b> (MISFIT_SLIP {gmis["slip"]!r}, MISFIT_MFD {gmis["mfd"]!r}, MISFIT_PALEO '
            f'{gmis["paleo"]!r}). '
            + '; '.join(dict(zip(gnames[g_], (lin_, log_, half_))).get(gmis[g_], EXACT_TXT if gmis[g_] == 'exact' else str(gmis[g_]))
                        if not (g_ == 'mfd' and mfdgr) else 'the MFD bins by their own PDFs in log rate (MFD_GR, in place of MISFIT_MFD)'
                        for g_, lin_, log_, half_ in (
                            ('slip', 'The slip rates are scored by their split normals',
                             'The slip rates are scored by Gaussians in log10(prediction / target) with sd log10(1 + sd / target) '
                             'on each side, sd the effective one',
                             'The slip rates are scored by half their split normals and half a Gaussian in log10(prediction / '
                             'target) with the same sds'),
                            ('mfd', 'the MFD bins by their Gaussians in rate', 'the MFD bins by Gaussians in log10',
                             'the MFD bins by half their Gaussians and half a Gaussian in log10 with the same sds'),
                            ('paleo', 'the paleo rows by their Gaussians in rate',
                             'the paleo rows by their recurrence-interval PDFs in years',
                             'the paleo rows by half their Gaussians in rate and half their recurrence-interval PDFs in years')))
            + '. A half-and-half group’s score is the geometric mean of its two densities, so each measurement still '
            'counts once; each log part is kept exactly by Metropolis steps.' if mixed else '')
         + ('<br/>• <b>Slip rates from the CFM.</b> Each subsection\u2019s slip-rate row is rebuilt from its parent fault\u2019s '
            'line of the NZ Community Fault Model (SR_pref, SR_min, SR_max in mm/yr), corrected for its slip-rate timeframe '
            '(CFM_TIMEFRAME; Coffey et al., accepted) and scaled as a whole by ' + f'{srf:g}' + ' (SLIP_RATE_FACTOR, the '
            'assumed fraction of the slip rate the ruptures take up), and scored by its exact density (below, \u201cHow each '
            'slip rate is scored\u201d).' if cfm and exact_slip else '')
         + ('<br/>• <b>Slip rates from the CFM.</b> Each subsection\u2019s slip-rate row is rebuilt from its parent fault\u2019s '
            'line of the NZ Community Fault Model (SR_pref, SR_min, SR_max in mm/yr): a split normal in the slip rate itself, '
            f'scaled as a whole by {srf:g} (SLIP_RATE_FACTOR, the assumed fraction of the slip rate the ruptures take up): '
            + ('each fault’s numbers corrected for its slip-rate timeframe (CFM_TIMEFRAME; Coffey et al., accepted: the '
               'range widened for the few earthquakes a short timeframe captures), and the split normal '
               + ('fitted to that distribution’s 16%, 50% and 84% points (or, for the most right-skewed faults, in log10, '
                  'whichever is closer in Kullback\u2013Leibler divergence)' if cfg.get('cfm_timeframe_shape') == 'fit' else
                  'with its mode at the corrected distribution\u2019s mode and its 2.5% and 97.5% points at 2 sd')
               + f', times {srf:g}' if ctf else 'its '
               + (f'distribution shifted, sds kept, so that its median is {srf:g} \u00d7 SR_pref (SR_pref read as the median, CFM_PREF; a fault '
               'whose mode would then fall at or below 0 keeps SR_pref as the mode), its sd below the mode ' if cpref == 'median' else
               f'mode at {srf:g} \u00d7 SR_pref, its sd below the mode ')
            + (f'{cfm_k:g} \u00d7 ' if cfm_k != 1 else '') + f'{srf:g} \u00d7 (SR_pref \u2212 SR_min) and above it '
            + (f'{cfm_k:g} \u00d7 ' if cfm_k != 1 else '') + f'{srf:g} \u00d7 (SR_max \u2212 SR_pref) '
            f'(SR_min and SR_max at {cfm_ns:g} sd, times {cfm_fa:g}' + (', the inputs\u2019 doubling' if cfm_fa == 2 else '')
            + '; a side of zero width takes the other\u2019s)')
            + '. The inputs’ Gaussian has one sd for both sides; here each side has its own, and the misfit is '
            'evaluated exactly in every update.' if cfm and not exact_slip else '')
         + (f'<br/>• <b>The MFD from N(M\u22655) and b</b> (MFD_GR: {mgr_txt}). The MFD bins are not scored against cru_D\u2019s '
            'targets but by their own probability densities: the on-fault supra-seismogenic MFD that NZSHM22\u2019s OpenSHA code '
            'derives from N(M\u22655) and b (the total Gutenberg\u2013Richter MFD, less the truly off-fault MFD and the '
            'sub-seismogenic on-fault MFD, with the rupture set\u2019s sections, minimum magnitudes and seismicity shares from its '
            'inversion solution; mfd_gr.py reproduces the solution’s own MFDs exactly), propagated exactly to each bin '
            + ('from NZSHM22’s knobs (Rollins et al., 2024): b a split normal through its 10th percentile, mean and 90th '
               'percentile; N(M\u22655) the mean conditioned on b, so the two are correlated; and the N scaling, a factor on the '
               'whole MFD independent of b, a split normal in log about 1 through its 2\u03c3 values'
               + ('; and a further factor on N for how the catalogue\u2019s magnitude uncertainties are read '
                  '(RECONSIDER_MAGUNCERT): NZSHM22\u2019s N take them as downward-skewed (Rhoades, 1996), half that skew gives '
                  'N(M\u22655) 3.92 rather than 3.40, and Gaussian ones about twice that rise, so the factor has three branches of equal weight, '
                  + ' / '.join(str(mfdgr).split(',')[8:11]) + ' (by default 1, 3.92/3.40 and 1 + 2(3.92/3.40 \u2212 1)), independent '
                  'of the others, each bin\u2019s density the mean of the N scaling\u2019s shifted by each branch. ' if len(str(mfdgr).split(',')) == 11 else '. ')
               if len(str(mfdgr).split(',')) in (8, 11) else 'from the two knobs’ distributions. ')
            + 'Each bin costs \u22122 ln of its density in log rate, measured from its minimum; the bins are scored '
            'independently, and the prior’s soft top on each bin takes its upper spread. Each bin’s share of the fit '
            'check is its own misfit’s mean and variance.'
            if mfdgr else '')
         + ('<br/>• <b>A monotonic MFD, the whole of it.</b> In every model the whole MFD, each magnitude bin\u2019s total plus the '
            'off-fault and sub-seismogenic rates NZSHM22\u2019s partition puts there, is non-increasing from M6.75 up, so a bin '
            'may exceed the next lower one by the drop in those fixed parts between them.' if mono_ov else '')
         + ('<br/>• <b>A monotonic MFD, the ruptures\u2019 own.</b> Wherever a magnitude bin\u2019s target is not above the next lower bin\u2019s, its '
            'total rate may not be either, in every model'
            + (f'; where a target rises (from the M{rise_cap[0]}\u2013{float(rise_cap[0]) + 0.1:.2f} bin to the next), the upper bin\u2019s total may be at '
               f'most {rise_cap[1]:.3f} times the lower\u2019s, a cap {rise_cap[2]:g} sd above the targets\u2019 own difference, as far as the other pairs\u2019 '
               'limits sit above theirs (the median).' if rise_cap else '.') if mono_ru else '')
         + (f'<br/>• <b>The bins jointly.</b> With MFD_GR_TAU the bins are not scored one by one: each chain draws a G-R curve, its b '
            'and its level (the N scaling times the magnitude-uncertainty factor) under the same priors MFD_GR\u2019s bin PDFs '
            'come from, drawn exactly given the bins each sweep, and the bins are scored about that curve (NZSHM22\u2019s '
            f'partitioning, its bends included): each pair of neighbouring bins\u2019 step within {mtau_step:.3g} decades of the '
            f'curve\u2019s (about {100 * (10 ** mtau_step - 1):.1f}%' + (f'; MFD_GR_TAU {mtau:g} decades per \u221a(unit M), a random '
            'walk, so the term does not depend on the binning' if mtau_unit else '') + ')'
            + (f', and their mean level within {mtau:g} decades' if mtau_unit else ', and their mean level within the same')
            + (f'; with DATATYPES_EQUAL \u2018learned\u2019 both are divided by the square root of the MFD\u2019s learned weight '
               f'(in effect {rng(mtau_eff, "{:.3f}")} decades per \u221a(unit M) here)' if gwl and mtau_eff else '')
            + ', so the MFD\u2019s level '
            'and tilt are the curve\u2019s and only its shape is the tolerance\u2019s. The catalogue\u2019s information enters '
            'once, as the priors on b and the level, where independent bins would count a shift in level once per bin.'
            if mtau else '')
         + ('<br/>• <b>Tapered slip.</b> Each rupture’s slip on its subsections follows UCERF3’s sqrt-sine taper along '
            'it by area (SLIP_ALONG_RUPTURE), its average and moment unchanged: less slip near its ends, up to 1.31 times '
            'the average mid-rupture, in the slip-rate rows, the summed slip rates and the plate rate alike.'
            if dsr == 'tapered' else '')
         + (f'<br/>• <b>The plate rate.</b> In each 8.5-km strip of cross-sections perpendicular to the plate motion '
            f'{pxsec_txt}, the crustal faults must take up {plate_txt} of the Pacific\u2013Australia plate rate, each '
            'fault\u2019s slip vector projected on the local plate motion and averaged over the strip\u2019s '
            f'cross-sections ({tt("plate_rate.txt")}).' if plate else '')
         + ('<br/>• <b>Summed slip rates.</b> A soft term in the misfit: along every cross-section perpendicular to the plate '
            f'motion {xsec_txt}, the model\u2019s slip along the plate motion added up (each fault\u2019s slip vector projected on '
            'it) should match the targets\u2019 added up, within that sum\u2019s '
            'uncertainty, ' + ('each fault counting once wherever a cross-section crosses it' if ssw == 'crossings'
                               else 'each subsection counting once in all') + '; each ' + f'{cfg.get("slip_sum_l0", 8.5):g}' + ' km of the '
            'plate boundary counts as one measurement, and it is recorded apart from χ² (' + tt('plate_rate.txt') + ').'
            if ssum else ''))

    if mfdgr:                                          # MFD_GR's nuances: wide, independent bins, and what holds them
        para('<b>What MFD_GR changes, and its nuances.</b> Its central targets are cru_D\u2019s'
             + (f', but its PDFs are much wider: sd over target {gr_sd[0]}\u2013{gr_sd[1]}, against the inputs\u2019 '
                f'{gr_sd[2]}\u2013{gr_sd[3]}' if gr_sd else ', but its PDFs are much wider than the inputs\u2019 Gaussians')
             + ', widening with magnitude, because each carries the whole uncertainty in N(M\u22655), b and the N scaling '
             'rather than a set level. ' + ('Scored one by one, such wide bins hold the MFD\u2019s level only loosely and '
             'its shape hardly at all: a shift in level is charged once per bin, while a shape no Gutenberg\u2013Richter '
             'curve could make costs little. Without anything else holding them, the paleo rates on the major faults pull '
             'the bins from about M7.2 to M7.9 up towards the tops of their PDFs, as more mid-size events carrying much '
             'the same moment (REPORT.md, \u201cThe MFD from N5 and b\u201d). Two settings hold them: DATATYPES_EQUAL, '
             'which weights the bins as a group (in effect narrowing each PDF by about the square root of its weight), and '
             'MFD_GR_TAU, which scores the bins jointly about a drawn G-R curve. '
             + ('This run uses the first. ' if (gwts or gwe) and not mtau else 'This run uses both. ' if (gwts or gwe) and mtau
                else 'This run uses the second. ' if mtau else 'This run uses neither, so read its M7.2\u20137.9 bins with '
                'that in mind. ') if not mtau or gwts or gwe else '')
             + 'The prior\u2019s soft top on each bin is its PDF\u2019s 84% point (a 97.7% top changed nothing beyond noise), '
             'and the MFD figure also scores each model against NZSHM22\u2019s own bins, as the runs without MFD_GR do, '
             'so the two kinds of run can be compared (' f'step {SN["posterior"]}' ').')
    if gwlv:                                           # DATATYPES_EQUAL 'learned': the weights the data chose
        nm_ = {'slip': 'the slip rates', 'mfd': 'the MFD bins', 'paleo': 'the paleo sites'}
        para('<b>Learned weights for the data types</b> (DATATYPES_EQUAL \u2018learned\u2019). Each chain draws a weight for '
             'each data type\u2019s log likelihood along with the rates, given how well that type is fitted (Jeffreys\u2019 '
             'prior: variance components, as in Fukuda & Johnson 2010), so each type ends up fitted about as well as its '
             'own uncertainties, scaled, say it should be. Posterior mean weights (over replicates): '
             + '; '.join(f'{nm_[g_]} {rng([v[0] for v in gwlv[g_]], "{:.3f}")} (5\u201395% {min(v[1] for v in gwlv[g_]):.3f}'
                         f'\u2013{max(v[2] for v in gwlv[g_]):.3f}), its uncertainties in effect \u00d7'
                         f'{rng([v[3] for v in gwlv[g_]], "{:.2f}")}, its misfit {rng([v[4] for v in gwlv[g_]], "{:.1f}")} '
                         f'against {gwlv[g_][0][5]:.1f} expected'
                         for g_ in ('slip', 'mfd', 'paleo') if g_ in gwlv)
             + '. A weight below 1 means the type is fitted worse than its stated uncertainties allow, so the model treats '
             'them as too tight; that may be the uncertainties, or what the model cannot fit (the rupture set\u2019s '
             'geometry, for example). The summed slip rates take the slip rates\u2019 weight, and every misfit reported '
             'here is unweighted.')
    if gwv:                                            # DATATYPES_EQUAL: the weights, and what they mean
        nm_ = {'slip': 'the slip rates', 'mfd': 'the MFD bins', 'paleo': 'the paleo sites'}
        para('<b>Equal weight for the data types</b> (DATATYPES_EQUAL). Each type\u2019s log likelihood is multiplied by '
             'a weight so that ' + ', '.join(nm_[g_] for g_ in ('slip', 'mfd', 'paleo') if g_ in gwv)
             + ' (' + ', '.join(f'{gwv[g_][0]:g}' for g_ in ('slip', 'mfd', 'paleo') if g_ in gwv)
             + f' effective measurements) each count as {gw_each:g}: weights '
             + ', '.join(f'{gwv[g_][1]:.2f}' for g_ in ('slip', 'mfd', 'paleo') if g_ in gwv) + ', the total kept; the summed slip rates take the slip rates\u2019 weight, and every misfit reported here is '
             'unweighted. It is a design choice, not a correction for misfit: a type fitted worse than its uncertainties '
             'allow is held more tightly, not less (a variance-component estimate would weight the other way), so the '
             'posterior is surer of the MFD and the paleo rates than their stated uncertainties alone would make it, and '
             'the slip rates bear the cost (' f'step {SN["fit"]}' '\u2019s table).')
    if gev:                                            # REWEIGHT 'equal-weight': the precisions, the weights, what they mean
        nm_ = {'slip': 'the slip rates', 'mfd': 'the MFD bins', 'paleo': 'the paleo sites'}
        gs_ = [g_ for g_ in ('slip', 'mfd', 'paleo') if g_ in gev]
        para('<b>Equal weight for the data types</b> (REWEIGHT \u2018equal-weight\u2019). Each type\u2019s log likelihood is '
             'multiplied by a weight so that the types carry the same total relative precision: shifting all of a type\u2019s '
             'predictions by a relative \u03b5 costs I \u03b5\u00b2 in \u03c7\u00b2 as fitted, I the sum over its rows of the '
             'curvature of each row\u2019s misfit about its target (the likelihood\u2019s own curves: the slip rates\u2019 densities, '
             'the paleo sites\u2019 curves, the bins\u2019 Gaussians or PDFs). For ' + ', '.join(nm_[g_] for g_ in gs_) + ' I is '
             + ', '.join(f'{gev[g_][0]:,.0f}' for g_ in gs_) + ', and the weights '
             + ', '.join(f'{gev[g_][2]:.2f}' for g_ in gs_) + ' (proportional to 1/I), scaled so that the total expected misfit '
             'is kept (each type\u2019s expected misfit as fitted, ' + ', '.join(f'{gev[g_][1]:.1f}' for g_ in gs_) + ', times its '
             'weight, summed). They are fixed from the cleaned problem before sampling; the summed slip rates take the slip '
             'rates\u2019 weight, and every misfit reported here is unweighted. It is a design choice, not a correction for misfit: '
             'a type whose measurements are many or tight is weighted down until its pull on the rates, for a common relative '
             'shift, is no larger than any other type\u2019s.')

    # the targets: the inputs' Gaussians against the distributions this run scores the data by (plot_targets.py)
    if any(f in num for f in ('fig_targets_slip.png', 'fig_targets_paleo.png', 'fig_targets_mfd.png')):
        para('<b>The targets, old and new.</b> NZSHM22\u2019s inversion scores every datum by a Gaussian in rate, as its '
             'inputs give it. This workflow scores each type by the distribution its uncertainty was worked out in: the '
             + ('slip rates by each fault\u2019s exact density from the NZ Community Fault Model, corrected for its '
                'timeframe (lopsided where the CFM\u2019s ranges are, and long above)' if exact_slip else
                'slip rates by the NZ Community Fault Model\u2019s split normals (lopsided where the CFM\u2019s ranges are, and '
                'corrected for each fault\u2019s timeframe)') + ', the paleo rates by each site\u2019s recurrence-interval PDF, and, '
             'with MFD_GR, the magnitude bins by the PDFs that NZSHM22\u2019s own uncertainty in N(M\u22655) and b gives them. '
             + fref('fig_targets_slip.png', 'fig_targets_paleo.png', 'fig_targets_mfd.png') + ' set the two side by side.')
    _tk = re.search(r'sd ([\d.]+) SlipRateStdDev', open(os.path.join(RUN, 'fig_targets_slip.txt')).readline()) \
        if os.path.exists(os.path.join(RUN, 'fig_targets_slip.txt')) else None
    old_k = float(_tk.group(1)) if _tk else 2.0          # plot_targets.py --old-sd: the grey Gaussian's sd in SlipRateStdDev
    _l0 = open(os.path.join(RUN, 'fig_targets_slip.txt')).readline() if os.path.exists(os.path.join(RUN, 'fig_targets_slip.txt')) else ''
    _gc = re.search(r"grey cfm \(the CFM's SR_min to SR_max, times ([\d.]+)\)", _l0)   # plot_targets.py --grey cfm (since 2026-11-25)
    figure('fig_targets_slip.png', 'Slip-rate targets. For each fault section, at the inputs\u2019 target (the x axis, 0.8 '
           'SlipRate), ' + (f'the wide grey bar is the NZ Community Fault Model\u2019s SR_min to SR_max for its fault, times the '
                            f'slip-rate factor {float(_gc.group(1)):g} as this run\u2019s distributions are, ' if _gc else
           'the wide grey bar is the 2.3\u201397.7% range of a Gaussian read from the rupture set\u2019s fault_sections.geojson, '
           f'mean 0.8 SlipRate and sd {old_k:g} SlipRateStdDev (the 0.8 on the mean only'
           + ('; NZSHM22\u2019s inversion inputs, as here' if old_k == 2 else '; NZSHM22\u2019s inversion inputs use 2')
           + '), ') + 'and the coloured bar the 2.3\u201397.7% range of the distribution this run '
           'scores the section by, with a dot at its mode; linear and log axes, as in the fit figures, and the same '
           'colours. ' + ('Here that is each fault\u2019s exact timeframe-corrected density (MISFIT_SLIP \'exact\'): the modes '
           'stay close to the inputs\u2019 targets, and the ranges are lopsided, long above, and never reach zero; the slip-rate factor scales the whole distribution.' if exact_slip else
           'With the CFM\u2019s slip rates the modes stay close to the inputs\u2019 targets but the ranges are '
           'narrower and lopsided: the CFM\u2019s SR_min and SR_max are read as 2\u03c3, where SlipRateStdDev, about half '
           f'their spread, is {old_k:g}\u03c3 here, and the slip-rate factor scales the whole distribution, sds included; '
           'many of the Gaussians reach below zero.'), FW)
    if exact_slip:                                       # MISFIT_SLIP 'exact': how each slip rate is scored, in full
        CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository: data/'s reports
        m_r = re.search(r'slip misfit \(exact\): the (\d+) slip-rate rows .*?\((\d[\d,]*) tables, ([\d,]+) points', log0 or '', re.S)
        m_s = re.search(r'summed slip rates \(exact\): each of the (\d+) cross-sections .*?its expected term ([\d.]+) '
                        r'\(the Gaussian\'s ([\d.]+)\)', log0 or '', re.S)
        m_e = re.search(r"the slip sections' ([\d.]+) \+- ([\d.]+) in place of ([\d.]+) \+- ([\d.]+)", log0 or '', re.S)
        tf_rep = read(os.path.join(CODE, 'data', 'cfm_timeframe_sliprates_report.txt')) if os.path.exists(
            os.path.join(CODE, 'data', 'cfm_timeframe_sliprates_report.txt')) else ''
        m_4 = re.search(r"medians ([\d.]+) of S4's \(5-95% ([\d.]+)-([\d.]+)\)", tf_rep or '')
        m_t = re.search(r'periodic: rms log error ([\d.]+).*?aperiodic: rms log error ([\d.]+)', read(os.path.join(
            CODE, 'data', 'styron_factor_report.txt')) if os.path.exists(os.path.join(CODE, 'data', 'styron_factor_report.txt'))
            else '', re.S)
        para('<b>How each slip rate is scored (MISFIT_SLIP \u2018exact\u2019).</b> Each fault\u2019s slip rate enters the '
             'likelihood through its whole timeframe-corrected distribution, not a fitted shape, built in four steps. '
             '<br/>1. <b>The CFM\u2019s numbers.</b> The NZ Community Fault Model gives each fault SR_pref, SR_min and SR_max. '
             'Following Coffey et al. (accepted, BSSA), a Gaussian is fitted to the bounds alone: centred at the midpoint of '
             'SR_min and SR_max, with an sd of their width / 3.92, and its negative part set to zero. SR_pref does not set the '
             'centre; it only decides whether a fault counts as periodic (1 mm/yr or more) or aperiodic. '
             '<br/>2. <b>The timeframe factor.</b> That Gaussian is multiplied by a factor, the ratio of a fault\u2019s true '
             'long-term slip rate to one measured over a finite window, which captures only a few earthquakes. Its '
             'distribution comes from simulating the paper\u2019s earthquake histories (after Styron, 2019): a reference '
             'fault slipping 1 mm/yr with a mean recurrence of 1,000 years; periodic faults\u2019 times between events '
             'Brownian Passage Time or lognormal, with a coefficient of variation drawn between 0.2 and 0.7; aperiodic '
             'faults\u2019 BPT, lognormal or exponential (25/25/50%), with a coefficient of variation of 1 to 1.5; each '
             'event\u2019s slip lognormal with a mean of 1 m and an sd of 0.75 m; each window placed uniformly in time and '
             'measured between the two earthquakes that bound it, the rule that reproduces the paper\u2019s Tables 1 and 2'
             + (f' (an rms error of {m_t.group(1)} and {m_t.group(2)} in log over their seven quantiles at eight timeframes)'
                if m_t else '') + '. The factor passes exactly through those tables\u2019 seven quantiles and takes the '
             'simulation\u2019s shape between and beyond them. Each fault\u2019s scaled timeframe (its timeframe \u00d7 1,000 '
             '/ its recurrence interval, which the paper does not publish) is fitted so that its 97.5% point matches the '
             'paper\u2019s Table S4' + (f'; S4\u2019s medians, which do not enter that fit, are then matched to '
             f'{m_4.group(2)}\u2013{m_4.group(3)} (5\u201395% of faults)' if m_4 else '') + '. '
             '<br/>3. <b>The density.</b> The product\u2019s density is computed exactly, by quadrature over the factor on a fine '
             'grid of its normal score, scaled as a whole by the slip-rate factor (target and spread alike), and tabulated as '
             '\u22122 ln p on a uniform grid of slip rates: 120 points across its 16\u201384% width, from its 0.01% to its 99.99% '
             'point, continued linearly beyond. Where the simulation\u2019s sampling noise ripples a density (faults with a '
             'narrow or zero CFM range, and far tails), the table is made unimodal, the closest falling-then-rising curve. '
             '<br/>4. <b>Into the likelihood.</b> Each slip-rate row\u2019s residual is proportional to the slip rate\u2019s '
             'difference from the row\u2019s target, and the table is weighted so that, were the density the row\u2019s '
             'split normal, its misfit would be the split normal\u2019s exactly: the template weights, a section\u2019s k '
             'rows and DATATYPES_EQUAL\u2019s weights carry over unchanged. '
             + (f'The sampler reads the tables in every update and swap: here {m_r.group(1)} slip-rate rows through '
                f'{m_r.group(2)} tables ({m_r.group(3)} points). ' if m_r else 'The sampler reads the tables in every update '
                'and swap. ')
             + 'These densities are not log-concave (their upper tails are long), so the slice sampler\u2019s shortcut, '
             'which skips evaluations on stretches it can bound, uses each row\u2019s quasiconvexity instead (its largest '
             'misfit on an interval is at one end), and stays exact. The fit check counts each section by its own '
             'density\u2019s mean and variance of \u22122 ln p'
             + (f': {m_e.group(1)} \u00b1 {m_e.group(2)} for the slip sections, in place of the Gaussian\u2019s '
                f'{m_e.group(3)} \u00b1 {m_e.group(4)}' if m_e else '') + ' (a skewed density\u2019s expected misfit is '
             'larger than a Gaussian\u2019s 1). '
             + (('<br/><br/><b>The summed slip rates.</b> With SLIP_SUM, each cross-section is scored the same way. Its target sum '
                 'is the sum, over its parent faults, of each one\u2019s slip rate times its subsections\u2019 projected '
                 'weights (each parent one rate, the parents independent, as the Gaussian version has them), so its density '
                 'is the convolution of their exact densities, computed by FFT (a parent too narrow for the grid enters as '
                 'a Gaussian of its own mean and variance). Each is weighted so that a Gaussian density would give exactly '
                 'the Gaussian term about the summed targets'
                 + (f'. Here {m_s.group(1)} cross-sections, their expected term {m_s.group(2)} (a Gaussian\u2019s '
                    f'{m_s.group(3)})' if m_s else '') + '. ') if ssum else ''))

    figure('fig_targets_paleo.png', 'Paleo-rate targets. For each site, at its bestEstimate, the grey bar is the inputs\u2019 '
           'Gaussian in rate (bestEstimate \u00b1 twice its one-sigma sd, 2.3\u201397.7%) and the coloured bar the 2.3\u201397.7% '
           'range of the site\u2019s recurrence-interval PDF (its two-sigma bounds), as rates, which the paleo misfit in years '
           'scores it by. Both are centred on bestEstimate (the PDF\u2019s mode in years); the PDF is lopsided, the skew of a '
           'recurrence interval seen in rate, and never reaches zero, where several of the Gaussians do.', FW)
    figure('fig_targets_mfd.png', 'The magnitude bins. Left, per bin: the total Gutenberg\u2013Richter MFD and NZSHM22\u2019s '
           'partitioning of it (the truly off-fault and the sub-seismogenic on-fault MFDs), the supra-seismogenic target '
           'that remains (cru_D\u2019s, dark grey dots), the 16\u201384% (target \u00b11\u03c3) of each NZSHM22 inversion '
           'the run refers to, each with its own uncertainty scalar on the recipe\u2019s \u03c3 (black and red lines: '
           'here MFD \u03c3 \u00d70.1 and \u00d71; where \u03c3 exceeds the target the lower line leaves the log axis), '
           'and MFD_GR\u2019s PDF for each bin (blue: 16\u201384% and 2.3\u201397.7%), propagated from the logic tree\u2019s correlated (b, N) pairs, the N '
           'scaling and, with RECONSIDER_MAGUNCERT, the magnitude-uncertainty factor on N. Right, cumulative: the same '
           'targets summed from each magnitude up, with the band the bins give when each is drawn from its own PDF, as '
           'the sampler scores them (independently). The central target is cru_D\u2019s either way; MFD_GR widens each '
           'bin to the uncertainty N and b give it (at 630,000 ruptures about \u00b125% at M6.85 and a factor of about '
           '1.8 at M8.55, where cru_D\u2019s recipe gives 10\u201320%). '
           + ('This run scores the bins by these PDFs (MFD_GR).' if mfdgr else
              'This run used cru_D\u2019s Gaussians; MFD_GR\u2019s default PDFs are shown for comparison.'), FW)

    head(f'{SN["sampling"]}. Sampling')
    para(f'The sampler ({tt("gibbs.py")}, a C kernel run from Python) is an exact Gibbs sampler: it updates one rupture at '
         'a time, drawing its rate from its exact conditional distribution by a slice sampler in log rate, with an exact '
         'step that switches the rupture on or off. '
         + ('Under the band each update is restricted to the rates that keep every row the rupture touches inside it. '
            if band else '')
         + ('Each update is restricted to the rates that keep the hard constraints ('
            + ', '.join(([f'no {" or ".join(pos_g)} row predicted at zero' if grp else 'no positive-target row predicted at zero']
                         if positive else [])
                        + (['the MFD’s monotonicity'] if mono else []) + (['the plate-rate limit'] if plate else []))
            + '). ' if not band and hard else '')
         + ('The soft band is not quadratic in the rates, so the sampler keeps it exactly by Metropolis steps: a switch '
            'on or off takes the penalty’s change in its log odds, and a slab move or a swap is accepted by its change; '
            'for the many off ruptures, bounds from cached log ratios settle most decisions without logarithms'
            + (f' (here {rng(sweep_s, "{:.3f}")} s per sweep for {ch} chains on {cfg.get("threads", "n/a")} threads)'
               if sweep_s else '') + '. ' if tau else '')
         + (('The summed slip rates are scored, like the slip rates, by exact densities (below), so they too enter every '
             'update exactly, as extra rows of the misfit each read from its own table; not being quadratic in the rates, '
             'they are no longer folded into the slip-rate rows. ' if exact_slip else
             'The summed slip rates are quadratic in the rates, so they enter the exact updates as extra rows of the misfit. ')
            if ssum else '')
         + f'Swap moves exchange the rates of near-duplicate ruptures ({fmt(swaps)} pairs; '
         f'{fmt(acc and 100 * acc, "{:.1f}")}% of swaps accepted), and the fraction on in each bin is redrawn after every '
         'sweep. '
         + (f'The chains start from the best fit moved inside the band by a penalized least-squares fit (χ² '
            f'{start_chi2 or "n/a"}, no rows outside). ' if band else
            (f'Every chain starts from its own draw (dispersed_starts.py), {start_mix}'
             + ('' if n_sfit == 0 else ' (a randomized best fit: the best fit to the data plus twice their stated noise)')
             + ('' if n_sprior == 0 else ' (a prior draw: each bin\u2019s fraction on uniform, rates log-uniform up to its '
                'target, the bin scaled around its target)') + ', each polished for feasibility in the '
             'sampler\u2019s own model space so that it meets the hard constraints while staying over-dispersed; the starts are over-dispersed, so R̂ across the chains '
             'tests whether the run has forgotten where it started' if cfg.get('dispersed_starts') else
             'The chains start from the best fit')
            + (f', with {fmt(pos_on)} ruptures switched on at twice the slab floor so that none of the {fmt(pos_rows)} '
               'rows it predicts at zero is left there' if positive and pos_on else '')
            + (f'; in {plate_start.group(1)} of {plate_start.group(2)} chains it took up more than the plate-rate limit, '
               f'and their rates were scaled down (by a factor {float(plate_start.group(3)):.3f} at most)'
               if plate_start else '') + '. ')
         + f'Each of the {nrep} replicates ran {ch} chains for {fmt(sw)} sweeps in '
         f'{rng(hours, "{:.1f}")} hours, '
         f'keeping {fmt(recs)} draws per chain after burn-in: {fmt(n_rec)} recorded draws in all.'
         + (' No recorded draw broke the hard constraints.' if hard and outside == 0 and runs else
            f' Some recorded draws broke the hard constraints ({outside} rows at most): a sign of a problem.'
            if hard and runs else '')
         + ' The runs keep running summaries rather than every draw, plus whole draws for the representative models and '
         'the figures.')

    head(f'{SN["convergence"]}. Convergence')
    passes = [verdict.get(n) for n in names]
    ess_c = [float(crow[n][3]) for n in names]
    ess_t = [float(crow[n][4]) for n in names]
    on_n = [on[n][0] for n in names if n in on]
    sl = [slow[n] for n in names if n in slow]
    pred = plan.get('predicted') or {}
    pred_txt = ''
    if pred and csum:                                  # the plan's prediction against what was achieved
        got = [(lab, pred[m], csum[n][m]) for n in names if n in csum for m, lab in
               (('ess_rate_5pct', '95% of ruptures'), ('ess_total', 'the total rate'), ('ess_pi_min', 'each bin\u2019s fraction on'))
               if m in pred and m in csum[n]]
        pred_txt = ('The run plan predicted, from an earlier run\u2019s autocorrelation times, ' + '; '.join(
            f'{p_:,.0f} effective draws for {lab} ({g_:,.0f} achieved)' for lab, p_, g_ in got) + '. ') if got else ''
    para(f'{tt("check_convergence.py")} judges each replicate against '
         + (f'the targets of its preset: ' if rmin is None else f'TARGETS {targets!r}: ')
         + ((f'all {len(names)} <b>pass</b>. ' if len(names) > 1 else 'the run <b>passes</b>. ')
            if passes and all(p == 'PASS' for p in passes) else
            'verdicts ' + ', '.join(n.split('/')[-1] + ' ' + verdict.get(n, 'n/a') for n in names) + ' ('
            + ('; '.join(n.split('/')[-1] + ': ' + why_check[n] for n in names if n in why_check) or
               f'see {tt("convergence_report.txt")} for the reasons') + '). ') + pred_txt
         + f'For χ² and the total rate the effective sample sizes are {rng(ess_c)} and {rng(ess_t)} per replicate, and '
         f'for the rupture rates the 5th percentile is {rng([float(crow[n][9]) for n in names])}. About {rng(on_n)} '
         'ruptures are on in each draw. With so many rates even perfectly independent draws give a worst R̂ above 1, so '
         f'R̂ is judged against that noise baseline ({crow[names[0]][6] if names else "n/a"} here). '
         + (f'A small minority of ruptures mixes slowly, mostly ruptures that switch on and off rarely: {rng([s[0] for s in sl])} '
            f'ruptures per replicate with R̂ above the threshold (worst {rng([s[2] for s in sl], "{:.3f}")}), carrying '
            f'{rng([s[3] for s in sl], "{:.1f}")}% of the total rate, with at least {min(s[4] for s in sl):,} effective '
            'draws each. ' if sl else '')
         + (f'The replicates agree rupture by rupture as independent runs should: the standardized differences of their '
            f'mean log rates have a standard deviation of {rng(rep_sd, "{:.3f}")} (1 expected), with '
            f'{rng(rep_z3, "{:.2f}")}% beyond 3 (0.27% expected).' if rep_sd else ''))
    table([['replicate', 'χ² (mean)', 'effective draws: χ² / total rate', 'worst R̂ (baseline)',
            'slow-mixing ruptures (share of rate)', 'verdict']]
          + [[n.split('/')[-1], crow[n][2], f'{float(crow[n][3]):,.0f} / {float(crow[n][4]):,.0f}',
              f'{crow[n][5]} ({crow[n][6]})', f'{slow[n][0]} ({slow[n][3]:.1f}%)' if n in slow else '\u2013',
              verdict.get(n, 'n/a')] for n in names],
          [2.2 * cm, 1.8 * cm, 3.8 * cm, 2.9 * cm, 3.6 * cm, FW - 14.3 * cm])

    head(f'{SN["fit"]}. Fit to the data')
    if chi2 is not None and z_all is not None:
        how = ('consistent with it' if abs(z_all) <= 2 else f'below it ({fmt(z_all, "{:+.1f}")} standard deviations)'
               if z_all < 0 else f'above it ({fmt(z_all, "{:+.1f}")} standard deviations)')
        why = (' The fit check assumes the Gaussian likelihood alone; the band is stricter than the data wherever a '
               'target is weak (a section whose target is less than about one uncertainty above zero would otherwise '
               'accept a prediction of zero), so under the band χ² sits below it, and the fit check no longer tests the '
               'uncertainties.' if band and z_all < -2 else
               ' The fit check assumes the Gaussian likelihood alone; the soft band pulls the predictions of weak-target '
               'rows towards their targets, closer than the data alone would hold them, so χ² sits lower than it would '
               'without it.' if tau and z_all < -2 else
               ' A χ² below the fit check means the data are fitted more closely than their uncertainties imply.'
               if z_all < -2 else ' A χ² above the fit check means some data are fitted worse than their uncertainties '
               'allow, or the uncertainties are too small.' if z_all > 2 else '')
        fc_txt = (f'the fit check as fitted, {fc_fit[0]:.1f} ± {fc_fit[1]:.1f} (χ² as the likelihood scores the data: '
                  + (f'each group as MISFIT {amis!r} scores it, with its own expected share' if amis else
                     'each group as MISFIT_SLIP, MISFIT_MFD and MISFIT_PALEO score it, with its own expected share' if mixed else 'the '
                  + ' and '.join(w_ for w_, on_ in (('paleo sites by −2 ln of their recurrence-interval PDFs, each with its own '
                                                     'expected share', (cfg.get('paleo_misfit') or 'gaussian') != 'gaussian'),
                                                    ('MFD bins in log10', (cfg.get('mfd_misfit') or 'gaussian') != 'gaussian')) if on_))
                  + f'; cleaning\u2019s, for the Gaussians alone: {fmt(fc)} ± {fmt(fc_sd)})' if fc_fit else
                  f'the fit check\u2019s {fmt(fc)} ± {fmt(fc_sd)}')
        para(f'The posterior\u2019s χ²{" as fitted" if fc_fit else ""} is {chi2:.1f} ± {chi2_sd:.1f}, against {fc_txt}: '
             f'{how}.{why} The row-block fit ({tt("block_fit.py")}) splits χ² by data type: a block\u2019s χ² per measurement '
             'near 1 is fitted as its uncertainties say, below 1 more closely, above 1 worse. In the table, the '
             '\u201cmean model\u201d is the misfit of the posterior-mean prediction and the \u201cspread\u201d is the posterior '
             'variance of the predictions; the two add up to χ².')
    table([['row block', 'rows', 'measurements', 'χ² over the draws', 'per measurement', 'z', 'mean model', 'spread']]
          + [[r[0].strip(), f'{int(r[1]):,}', f'{float(r[2]):g}', f'{r[3]} ± {r[4]}', r[7], r[8].replace('-', '\u2212'),
              r[9], r[10]] for r in brow],
          [2.9 * cm, 1.3 * cm, 2.6 * cm, 2.9 * cm, 2.6 * cm, 1.2 * cm, 2.0 * cm, FW - 15.5 * cm])
    if lb or ssr or pmr or mmr or stp:
        para('Each run also records the terms it adds beside χ², each on χ²’s scale and not counted in it. '
             + (('<b>The MFD bins\u2019 misfit, by their own PDFs (MFD_GR)</b>: ' if mmis == 'pdf' else
                 '<b>The MFD misfit in log10</b>: ') + f'{rng([x[0] for x in mmr], "{:.1f}")} on average per replicate (5–95% of draws '
                f'{fmt(min(x[1] for x in mmr), "{:.1f}")}–{fmt(max(x[2] for x in mmr), "{:.1f}")}), '
                + ('in the likelihood weighted one half, beside half the bins\u2019 Gaussian; χ² counts the whole Gaussian. '
                   if '+' in mmis else 'in the likelihood in place of the bins\u2019 Gaussian, which χ² still counts. ')
                if mmr else '')
             + (f'<b>The paleo misfit</b>: {rng([x[0] for x in pmr], "{:.1f}")} on average per replicate (5–95% of draws '
                f'{fmt(min(x[1] for x in pmr), "{:.1f}")}–{fmt(max(x[2] for x in pmr), "{:.1f}")}), in the likelihood in '
                'place of the paleo rows\u2019 Gaussian, which χ² still counts. ' if pmr else '')
             + (f'<b>The soft band</b>: {rng([x[0] for x in lb], "{:.1f}")} on average per replicate (5–95% of draws '
                f'{fmt(min(x[1] for x in lb), "{:.1f}")}–{fmt(max(x[2] for x in lb), "{:.1f}")}'
                + (f'; the start’s {lb_start:.1f}' if lb_start is not None else '') + '), with '
                f'{rng([x[3] for x in lb], "{:.0f}")} rows per draw predicted more than {dec(tau)} from their targets'
                + (f' (the start: {lb_start_out:.0f})' if lb_start_out is not None else '') + '. ' if lb else '')
             + (f'<b>The summed slip rates</b>: {rng([x[0] for x in ssr], "{:.1f}")} on average per replicate (5–95% '
                f'{fmt(min(x[1] for x in ssr), "{:.1f}")}–{fmt(max(x[2] for x in ssr), "{:.1f}")}), against about '
                f'{ssr[0][3]:.1f} expected if the model matched the truth (one per {l0:g} km of strip); '
                f'{tt("plate_rate.txt")} lists the strips furthest from their target sums.' if ssr else '')
             + (f' <b>The MFD about its G-R curve</b>: a misfit of {rng([x[0] for x in stp], "{:.1f}")} on average (5–95% '
                f'{fmt(min(x[1] for x in stp), "{:.1f}")}–{fmt(max(x[2] for x in stp), "{:.1f}")}), against about '
                f'{stp[0][3]:.0f} if the bins scatter about it as MFD_GR_TAU says; the curve\u2019s b {stp[0][4]:.3f} '
                f'(5–95% {stp[0][5]:.3f}–{stp[0][6]:.3f}) and its level s m {stp[0][7]:.3f} ({stp[0][8]:.3f}–{stp[0][9]:.3f}).'
                if stp else '')
             + (f' <b>The plate rate</b>: every strip is inside the limits in {float(plate_in.group(2)):.1f}% of the '
                f'{int(plate_in.group(1)):,} kept draws, as a hard constraint requires'
                + (f'; the strip closest to the limit, {plate_top.group(1)} ({plate_top.group(2)}° E, '
                   f'{plate_top.group(3)}° S, mostly {plate_top.group(6).rsplit(" ", 1)[0]} and '
                   f'{plate_top.group(7)} in the fault model), reaches {float(plate_top.group(5)):.3f} at the kept '
                   'draws\u2019 97.5%' if plate_top else '') + '.' if plate_in else ''))

    # (section 7, posterior tables, rate vectors and representative models, removed 2026-11-25, the user's request)

    head(f'{SN["posterior"]}. The posterior\u2019s fit, data type by data type')
    hi_bins = [r for m_, r in ratios if m_ >= 7.1]
    span = lambda v: rng([100 * (r - 1) for r in v], '{:+.1f}').replace('\u2013', '% to ')   # +1.5% to +4.6
    lo_bins = [r for m_, r in ratios if m_ < 7.1]
    paleo_txt = ('the posterior underpredicts them, with a median ratio of prediction to target of ' if p_med and p_med < 0.85
                 else 'the posterior overpredicts them, with a median ratio of ' if p_med and p_med > 1.15
                 else 'the median ratio of prediction to target is ')
    para((f'The next three figures repeat {fref("nnls/fig_rate_magnitude_nnls.png", "nnls/fig_paleo_rates_nnls.png")} '
          'for the posterior. ' if nn_shown else 'The next three figures show the posterior\u2019s fit to each data type. ')
         + 'Each coloured dot is the posterior mean'
         + (', and each faint x one of the kept draws, so where the draws gather shows darkest' if n_kept else '')
         + ('; open black squares are ' + refname if ref else '') + '. '
         + (f'<b>Rates by magnitude</b> ({fref(a.prior + "/fig_rate_magnitude.png")}): the posterior spreads each bin\u2019s '
            'rate over many ruptures at low mean rates' + (', where the best fit puts a few ruptures high and the rest at '
            'zero' if has_nnls else '') + '. '
            + (f'The bin totals are {span(lo_bins)}% from their targets below M7.1 and '
               f'{span(hi_bins)}% from M7.1 upward. '
               if lo_bins and hi_bins else '')
            + (f'Within their own MFD_GR PDFs they sit between the {ordn(min(p_ for _, p_ in gr_pct))} and '
               f'{ordn(max(p_ for _, p_ in gr_pct))} percentiles' + (
               f' (M7.2\u20137.9: {ordn(min(p_ for m_, p_ in gr_pct if 7.15 < m_ < 7.95))}\u2013'
               f'{ordn(max(p_ for m_, p_ in gr_pct if 7.15 < m_ < 7.95))})'
               if any(7.15 < m_ < 7.95 for m_, _ in gr_pct) else '') + '. ' if gr_pct else '')
            + (f'Scored as the runs without MFD_GR score them (half in rate, half in log10, against NZSHM22\u2019s bins), '
               f'the mean model\u2019s χ² is {nz_m.group(1)} (linear {nz_m.group(2)}, log10 {nz_m.group(3)})'
               + (f'; {refname}\u2019s {nz_r.group(1)} ({nz_r.group(2)}, {nz_r.group(3)})' if nz_r else '') + '. '
               if nz_m else ''))
         + f'<b>Slip rates</b> ({fref(a.prior + "/fig_slip_rates.png")}): {fmt(s_in1)}% of the {fmt(n_sec)} sections\u2019 '
         f'posterior means lie within one measurement uncertainty of their targets and {fmt(s_in2)}% within two'
         + (f' ({refname}: {r_sin1:.0f}% within one)' if r_sin1 is not None else '')
         + f', with a median ratio of prediction to target of {fmt(s_med, "{:.2f}")} (mean-model χ² {fmt(s_chi2, "{:.1f}")}'
         + (f'; {refname}: {r_schi2:.1f}' if r_schi2 is not None else '') + '). '
         + f'<b>Paleo rates</b> ({fref(a.prior + "/fig_paleo_rates.png")}): {paleo_txt}{fmt(p_med, "{:.2f}")}; '
         f'{fmt(p_in1)}% of rows lie within one uncertainty and {fmt(p_in2)}% within two (mean-model χ² '
         f'{fmt(p_chi2, "{:.1f}")}' + (f'; {refname}: {r_pchi2:.1f}' if r_pchi2 is not None else '') + ').')
    xs = ' Faint x\u2019s: each kept draw\u2019s' if n_kept else ''
    figure(f'{a.prior}/fig_rate_magnitude.png', 'Posterior: each rupture\u2019s posterior mean rate against its magnitude '
           'bin (dashed: the slab floor; means below the axis, 0 included, on it), each bin\u2019s target (black line) and total of the means (blue dot)'
           + (f', and {refname}\u2019s bin totals (black squares)' if ref else '') + '.' + (xs + ' bin totals.' if xs else '')
           + ' Lower panel: each bin\u2019s total over its target.', FW * 0.6)
    ps_phys = drawn_in(f'{a.prior}/fig_slip_rates.txt', 'slip rates in mm/yr')
    pp_phys = drawn_in(f'{a.prior}/fig_paleo_rates.txt', 'rates per year')
    figure(f'{a.prior}/fig_slip_rates.png', 'Posterior: each fault section\u2019s slip-rate target against its '
           'posterior-mean section mean (dots), ' + ('in mm/yr, each target\u2019s bar one sd either side.' if ps_phys else
                                                    'in units of its measurement uncertainty.')
           + (xs + ' section means.' if xs else '') + (' Open squares: the reference.' if ref else ''), FW * 0.88)
    if f'{a.prior}/fig_slip_map.png' in num:          # the slip-rate maps (plot_slip_map.py, since 2026-11-25)
        zs_ = []
        for ln_ in (open(os.path.join(RUN, a.prior, 'fig_slip_map.txt')).read().splitlines()[2:]
                    if os.path.exists(os.path.join(RUN, a.prior, 'fig_slip_map.txt')) else []):
            try:
                zs_.append(float(ln_.rsplit(',', 1)[1]))
            except (ValueError, IndexError):
                pass
        zs_ = [z_ for z_ in zs_ if z_ == z_]
        figure(f'{a.prior}/fig_slip_map.png', 'Posterior: each subsection\u2019s slip rate against its target, its fault '
               'plane projected to the surface: the posterior mean less the target (mm/yr), their ratio, and where the '
               'posterior median sits in the target\u2019s own density (as a z-score)'
               + (f'; |z| above 2 for {sum(abs(z_) > 2 for z_ in zs_):,} of {len(zs_):,} subsections and above 3 for '
                  f'{sum(abs(z_) > 3 for z_ in zs_):,}' if zs_ else '')
               + ('. Lower row: the reference against the same targets.' if ref else '.')
               + ' Targets: each density\u2019s mode, with the slip-rate factor; grey: no slip-rate row.', FW, max_h=19 * cm)
    figure(f'{a.prior}/fig_paleo_rates.png', 'Posterior: each paleo row\u2019s target against its posterior-mean prediction '
           '(dots)' + (', in events per year, each target\u2019s bars its site\u2019s own 15.9\u201384.1% and 2.3\u201397.7% '
                       'ranges.' if pp_phys else '.') + (xs + ' predictions.' if xs else '') + (' Open squares: the reference.' if ref else ''),
           FW * 0.88 if pp_phys else FW * 0.6, max_h=15 * cm)
    if f'{a.prior}/fig_paleo_map.png' in num:        # the paleo sites' map (plot_paleo_map.py, since 2026-11-26)
        zp_, zr_ = [], []
        f_ = os.path.join(RUN, a.prior, 'fig_paleo_map.txt')
        for ln_ in (open(f_).read().splitlines()[2:] if os.path.exists(f_) else []):
            v_ = ln_.split(',')
            try:
                zp_.append(float(v_[6]))
                if len(v_) > 8:
                    zr_.append(float(v_[8]))
            except (ValueError, IndexError):
                pass
        cnt_ = lambda zs: f'|z| above 1 at {sum(abs(x_) > 1 for x_ in zs)} and above 2 at {sum(abs(x_) > 2 for x_ in zs)} of {len(zs)} sites'
        figure(f'{a.prior}/fig_paleo_map.png', 'Posterior: each paleo site on the map (after NZSHM22\u2019s solution reports), '
               'coloured by where the posterior median\u2019s event rate sits in the site\u2019s own target density, as a '
               'z-score from \u22122 to 2' + (f': {cnt_(zp_)}' if zp_ else '')
               + (f'. Right: the reference against the same densities, {cnt_(zr_)}.' if zr_ else '.'), FW, max_h=14 * cm)

    fig_ss = [f'{a.prior}/{f}' for f in ('fig_slip_sections.png', 'fig_slip_sections_ruptures_1.png',
                                          'fig_slip_sections_ruptures_2.png', 'fig_slip_sections_ruptures_by_magnitude_1.png',
                                          'fig_slip_sections_ruptures_by_magnitude_2.png')]
    if any(f in num for f in fig_ss):
        head(f'{SN["faults"]}. Faults one by one')
        unit = 'named faults' if named else 'slip-rate sections'
        txt = (f'{tt("plot_slip_sections.py")} looks at {len(faults) or "the"} {unit}, ordered from the most isolated '
               + (f'({faults[0]["name"]}, which shares '
                  + ('no rupture with any other section' if faults[0]['connected'] == 0 else
                     f'ruptures with {faults[0]["connected"]} other sections')
                  + f') to the most connected ({faults[-1]["name"]}, which shares ruptures with {faults[-1]["connected"]}). '
                  if faults else 'to the most connected. '))
        if faults and fig_ss[0] in num:
            n0 = sum(f['at0'] > 0 for f in faults)
            worst = min((f for f in faults if f['target'] > 0), key=lambda f: f['mean'] / f['target'])
            txt += (f'<b>{fref(fig_ss[0])}</b> shows each one\u2019s mean slip-rate prediction against its target. '
                    + (f'Every one has an event in every draw (the middle panel is 0% throughout). ' if n0 == 0 else
                       f'{n0} of them have draws without any event (the middle panel). ')
                    + f'The lowest ratio of prediction to target is {worst["name"]}\u2019s ({worst["mean"]:.2g} against '
                    f'{worst["target"]:.2g}, in units of its uncertainty). ')
        if any(f in num for f in fig_ss[1:3]):
            txt += (f'<b>{fref(*fig_ss[1:3])}</b> count each one\u2019s ruptures by rate: the posterior means spread rate '
                    'over many ruptures at low rates, whereas a single draw switches on only a few ruptures per rate bin, at '
                    'higher rates' + (f', as {refname} (black outline) does: a single model compares with a single draw, not '
                                      'with the mean' if ref else '') + '. ')
        if any(f in num for f in fig_ss[3:5]):
            txt += (f'<b>{fref(*fig_ss[3:5])}</b> sum each one\u2019s rupture rates by magnitude bin, its rate of events of '
                    'each size' + ('; the circles are the posterior means, the x\u2019s the kept draws\u2019 sums, and the '
                                   'strip marked 0 shows by its opacity how often a draw has no event in the bin' if n_kept
                                   else '') + '.')
        para(txt)
        story += [NextPageTemplate('landscape'), PageBreak()]
        lmax = L_H - 2 * M
        figure(fig_ss[0], 'Each column\u2019s mean slip-rate prediction over its subsections (posterior mean: dot'
               + ('; kept draws: x\u2019s' if n_kept else '') + ('; reference: open square' if ref else '') + ') against its '
               'target (black line; grey: within one uncertainty), in units of its sections\u2019 uncertainties. Below: the '
               'share of draws in which no rupture crossing it is on, and the number of other sections sharing a rupture '
               'with it.', LW * 0.78, max_h=lmax - 2.2 * cm)
        figure(fig_ss[1], 'Rupture rates, first part: the ruptures crossing each column counted by their posterior mean '
               'rates (bars)' + (', each kept draw\u2019s counts of the ruptures on in it (x\u2019s)' if n_kept else '')
               + (', and the reference\u2019s rates of the same ruptures (black outline)' if ref else '') + '.', LW,
               max_h=lmax - 1.8 * cm)
        figure(fig_ss[2], 'Rupture rates, second part.', LW * 0.86, max_h=lmax - 1.4 * cm)
        figure(fig_ss[3], 'Rupture rates by magnitude, first part: each column\u2019s ruptures\u2019 rates summed by magnitude '
               'bin' + (' for each kept draw (x\u2019s), their posterior mean (circles) and the share of draws with no event '
                        'in each bin (the strip marked 0)' if n_kept else '')
               + (', and the reference\u2019s sums (black outline)' if ref else '') + '.', LW, max_h=lmax - 1.8 * cm)
        figure(fig_ss[4], 'Rupture rates by magnitude, second part.', LW * 0.86, max_h=lmax - 1.4 * cm)
        story += [NextPageTemplate('portrait'), PageBreak()]

    _as = f'{a.prior}/along_strike/Alpine_George_to_Jacksons.png'    # a well-connected fault, then an isolated one (2026-11-25,
    _as2 = f'{a.prior}/along_strike/Akatore.png'                      # the user's choice; Alpine: Jacksons to Kaniere before)
    if os.path.isdir(os.path.join(RUN, a.prior, 'along_strike')):
        n_as = len([f for f in os.listdir(os.path.join(RUN, a.prior, 'along_strike')) if f.endswith('.png')])
        para('<b>Along strike.</b> ' + tt('plot_along_strike.py') + f' draws each of the {n_as} named faults along its '
             'strike, subsection by subsection, after NZSHM22\u2019s \u201cAlong-Strike Values\u201d on its solution '
             'reports\u2019 special fault pages (without their nucleation-rate, moment-rate and b-value panels). Each '
             'subsection is drawn as a step across its own trace\u2019s extent in longitude (in latitude for a fault that '
             'runs more north\u2013south), in geographical order. Four panels share that axis: the participation rate, the '
             'rate of every rupture through the subsection, and of those of M \u2265 7 and M \u2265 8; the paleo-visible '
             'participation rate, each rupture weighted by UCERF3\u2019s probability that a site at the subsection\u2019s '
             'middle would record it (as the paleo rows weight them), with the fault\u2019s paleo sites (best estimate, 1\u03c3 '
             'and 2\u03c3); the slip rate, with the run\u2019s target and its 2.275% and 97.725% points, '
             'and the posterior; and the magnitudes of the ruptures through each subsection: its posterior mean '
             'participation rate in each 0.1-magnitude bin, in colour on a log scale (each column the subsection\u2019s '
             'participation MFD), with its rate-weighted median magnitude. Panels 1\u20133 show the posterior mean as a line '
             'and the kept draws shaded by density (each subsection\u2019s column darker where more draws fall, on its own '
             'scale), with the reference solutions dash-dotted. '
             + (fref(_as) + ' is the Alpine Fault\u2019s George-to-Jacksons section, which shares ruptures with 92 other '
                'sections, and ' + fref(_as2) + ' Akatore, which shares them with only 5; ' if _as in num and _as2 in num else '')
             + 'the rest are in ' + tt(f'{a.prior}/along_strike/') + ' (one PNG per fault and along_strike.csv, every '
             'value per subsection).')
        _cap = (' From the top: participation rate (all ruptures, M \u2265 7, M \u2265 8), paleo-visible participation '
                'rate with the paleo sites, slip rate (the target in grey and its 2.275% and 97.725% points dashed, '
                'the posterior), each with the kept draws shaded by density, and the magnitudes of the ruptures through each '
                'subsection (participation rate per 0.1-magnitude bin, and the median magnitude).')
        figure(_as, 'Along strike: the Alpine Fault, George to Jacksons, sharing ruptures with 92 other sections.' + _cap,
               FW * 0.75, max_h=22 * cm)
        figure(_as2, 'Along strike: Akatore, sharing ruptures with 5 other sections.' + _cap, FW * 0.75, max_h=22 * cm)

    head(f'{SN["opensha"]}. Output for OpenSHA')
    para(f'{tt("make_solution.py")} writes the posterior-mean rates as an OpenSHA fault-system solution\u2019s rates file '
         f'({tt(a.prior + "/rates.csv")}, one row per rupture of the rupture set, removed ruptures at zero)'
         + (f', and the best fit\u2019s as {tt("nnls/rates.csv")}' if has_nnls else '') + '. Before writing, it checks that the rates and the rupture set describe the '
         'same ruptures: '
         + (f'{sol_ok[0]:,} of {sol_ok[1]:,} kept ruptures cross exactly the fault sections the rupture set lists, and '
            'each one\u2019s magnitude lies in its bin. ' if sol_ok[0] is not None else 'see its report. ')
         + f'With {tt("--zip")} it also writes a complete archive that OpenSHA loads. Any representative model can be '
         'written the same way.')

    head(f'{SN["points"]}. Points to keep in mind')
    pts = []
    if band and z_all is not None and z_all < -2:
        pts.append(f'<b>The fit check under the band.</b> χ² is {-z_all:.1f} standard deviations below the fit check, '
                   'because the band is stricter than the data where targets are weak; a fit check under the band would '
                   f'need its expected χ² from simulated data. The factor {band:g} is a modelling choice, and a run at '
                   'another factor would show how much the results depend on it.')
    elif tau and z_all is not None and z_all < -2:
        pts.append(f'<b>The fit check under the soft band.</b> χ² is {-z_all:.1f} standard deviations below the fit '
                   'check, which assumes the Gaussian likelihood alone; a fit check with the soft band would need its '
                   f'expected χ² from simulated data. Its width ({dec(tau)} at 1 sd) is a modelling choice, and a run at '
                   'another width would show how much the results depend on it.')
    elif z_all is not None and abs(z_all) > 2:
        pts.append(f'<b>The fit check.</b> χ² is {fmt(z_all, "{:+.1f}")} standard deviations from the fit check.')
    if p_med and (p_med < 0.85 or p_med > 1.15):
        pts.append(f'<b>Paleo rates.</b> The posterior mean {"under" if p_med < 1 else "over"}predicts them (median ratio '
                   f'{p_med:.2f}).')
    if sl:
        pts.append(f'<b>Slow mixing.</b> {rng([s[0] for s in sl])} ruptures per replicate, carrying '
                   f'{rng([s[3] for s in sl], "{:.1f}")}% of the total rate, mix slowly; their individual rates are less '
                   'precise than the rest, though sums over many ruptures are not affected.')
    if passes and not all(p == 'PASS' for p in passes):
        pts.append('<b>Convergence.</b> Not every replicate passes'
                   + (': ' + '; '.join(n.split('/')[-1] + ': ' + why_check[n] for n in names if n in why_check)
                      + ' (the report suggests longer runs).' if why_check else '; see the reasons in convergence_report.txt.'))
    if cfg.get('dispersed_starts'):                   # each chain from its own over-dispersed start
        pts.append(f'<b>Starts.</b> The {nrep * (ch or 0)} chains started from over-dispersed points, {start_mix}, so R\u0302 across them tests whether the run forgot its starts; the slow '
                   'minority above is what it has not yet settled.')
    else:
        pts.append(f'<b>Starts.</b> All {nrep * (ch or 0)} chains started from the same point (the best fit'
                   + (' moved inside the band' if band else ', with ruptures switched on for positivity' if positive and pos_on
                      else '') + '); runs from dispersed starts remain untested.')
    if reps and s_verdict[1] and 'miss' in s_verdict[1]:
        pts.append(f'<b>Representative models.</b> The {reps} representatives miss some of their tolerances; the '
                   'posterior-mean rate vector is the exact input for mean hazard.')
    if mfdgr:
        pts.append('<b>The MFD under MFD_GR.</b> Its bins are wide and, without MFD_GR_TAU, scored independently, so the '
                   'MFD\u2019s shape rests on ' + ('the bins\u2019 weight (DATATYPES_EQUAL)' if gwts else
                                                    'the bins\u2019 weight (REWEIGHT \u2018equal-weight\u2019)' if gwe else 'the other data alone')
                   + (f'; this run\u2019s M7.2\u20137.9 bins sit at the {ordn(min(p_ for m_, p_ in gr_pct if 7.15 < m_ < 7.95))}'
                      f'\u2013{ordn(max(p_ for m_, p_ in gr_pct if 7.15 < m_ < 7.95))} percentiles of their PDFs'
                      if any(7.15 < m_ < 7.95 for m_, _ in gr_pct) else '') + '.')
    if gwlv:
        pts.append('<b>Learned weights.</b> The data set their own weights: ' + ', '.join(
                   {'mfd': 'the MFD bins', 'paleo': 'the paleo sites', 'slip': 'the slip rates'}[g_]
                   + f' \u00d7{np.mean([v[0] for v in gwlv[g_]]):.2f}' for g_ in ('slip', 'mfd', 'paleo') if g_ in gwlv)
                   + ', each type fitted about as its scaled uncertainties say; the posterior carries the weights\u2019 '
                   'uncertainty too.')
    if gwv:
        pts.append('<b>Equal weights.</b> DATATYPES_EQUAL holds ' + ' and '.join(
                   {'mfd': 'the MFD bins', 'paleo': 'the paleo sites', 'slip': 'the slip rates'}[g_] + f' {gwv[g_][1]:.1f}\u00d7'
                   for g_ in ('mfd', 'paleo', 'slip') if g_ in gwv and gwv[g_][1] > 1)
                   + ' as tightly as their own uncertainties would, and the slip rates less; their uncertainties in the '
                   'posterior follow from that choice.')
    if gev:
        pts.append('<b>Equal weights.</b> REWEIGHT \u2018equal-weight\u2019 holds ' + ' and '.join(
                   {'mfd': 'the MFD bins', 'paleo': 'the paleo sites', 'slip': 'the slip rates'}[g_] + f' {gev[g_][2]:.1f}\u00d7'
                   for g_ in ('mfd', 'paleo', 'slip') if g_ in gev and gev[g_][2] > 1)
                   + ' as tightly as their own uncertainties would, and the slip rates less, so that each type\u2019s total '
                   'relative precision is the same; their uncertainties in the posterior follow from that choice.')
    pts.append('<b>What the data determine.</b> Sums of rates (fault, subsection and bin rates) and the probability that a '
               'rupture exceeds about 10<super>−5</super> per year are well determined; individual rates below that are '
               'largely set by the prior.')
    para('<br/>'.join('• ' + p for p in pts))

    if MD:
        if not a.no_preamble:
            md.insert(1, '*The summary of a run, written from its reports by `tools/make_summary_pdf.py --md`'
                      + (f'; the same as a PDF: [{os.path.basename(a.pdf_link)}]({a.pdf_link})' if a.pdf_link else '') + '.*')
        with open(a.md, 'w') as f_:
            f_.write('\n\n'.join(md) + '\n')
        print(f'wrote {a.md}: {len(present)} figures' + (f' (left out: {", ".join(a.skip_figs)})' if a.skip_figs else ''))
    else:
        doc.build(story)
        print(f'wrote {out}: {len(present)} figures, {doc.page} pages')
    if MISSING:
        print('not found (shown as n/a, or left out): ' + ', '.join(dict.fromkeys(MISSING)))


if __name__ == '__main__':
    main()
