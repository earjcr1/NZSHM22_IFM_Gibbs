"""The notebook's derived settings, the settings fixed since 2026-11-09, and the run's name (moved here from the
configuration cell on 2026-11-17, at the user's request).

    from run_config import derived_settings
    globals().update(derived_settings(globals()))

derived_settings(g) reads the configuration cell's settings from g and returns: each data group's misfit mode for
gibbs.py (SLIP_MISFIT, MFD_MISFIT, PALEO_MISFIT) and MISFIT, their common setting or 'mixed'; the fixed settings below
(or the overrides tools/run_nb.py passes in g['_OVERRIDES'], for sensitivity tests); the start time _T0;
RUN_PLAN (None: the runs planned from RUN_MINUTES, tools/run_plan.py; or, through _OVERRIDES only, a fixed plan for tests);
RUN_NAME and RUN_DIR.
"""
import os
import time

from mfd_gr import MAGUNCERT                     # RECONSIDER_MAGUNCERT = True: the magnitude-uncertainty factor's default values

MISFIT_CHOICES = {'slip': ('linear', 'log10', 'half', 'exact'), 'mfd': ('linear', 'log10', 'half'),
                  'paleo': ('rate', 'years', 'half')}
MISFIT_GROUP_MODES = {'slip': {'linear': 'split', 'log10': 'log10', 'half': 'split+log10', 'exact': 'exact'},   # as GROUP_MISFIT_MODES:
                      'mfd': {'linear': 'gaussian', 'log10': 'log10', 'half': 'gaussian+log10'},   # each setting's mode
                      'paleo': {'rate': 'gaussian', 'years': 'years', 'half': 'gaussian+years'}}  # for gibbs.py

# Fixed since 2026-11-09, no longer settings (tools/run_nb.py NAME=VALUE still overrides each one, for sensitivity tests):
SLIP_SECTIONS = 'auto'                         # each run of subsections holding copies of one fault section's slip rate one measurement (its rows
                                               # divided by sqrt(k)), stopping at each parent fault's end; 'none': each subsection its own measurement;
                                               # or a file in DATA_DIR of 'original_row section' lines. Runs are named SLIP_SECTIONS... only when not 'auto'
RUPTURE_SET = 'auto'                           # the OpenSHA rupture set: the one folder in DATA_DIR with a ruptures/ (a rupture set, NZSHM22_RuptureSet-...,
                                               # or an inversion solution, NZSHM22_InversionSolution-211k; its solution/rates.csv, if any, drawn for comparison);
                                               # or that folder's name, or its ruptures/ folder, in DATA_DIR (always needed: the CFM's slip rates map onto its subsections)
CFM_SLIPRATES = True                           # the slip rates from the NZ Community Fault Model (cru_common.CFM_CSV, data/NZ_CFM_v1_0.csv;
                                               # preliminaries.py --cfm-sliprates, with the rupture set), no longer a setting since 2026-11-09:
                                               # each subsection's slip rate a split normal in mm/yr from its parent fault's line, mode
                                               # SLIP_RATE_FACTOR x SR_pref, SR_min and SR_max at 2 sd (each side's sd SLIP_RATE_FACTOR x half its
                                               # width; with CFM_TIMEFRAME the corrected distribution's mode, 2.5% and 97.5% points); the slip sums
                                               # follow. Always True since 2026-11-23 (the user's request: the slip-rate constraint is
                                               # the CFM's, traced in REPORT.md, "The slip-rate constraint, step by step"; NZSHM22's
                                               # own Gaussians, with their factors of 2, are no longer used); not overridable
# CFM_RATE_LINKS = CFM_TEMPLATE_RHO is not None: the CFM's borrowed rates correlated with their sources whenever CFM_TEMPLATE_RHO is on
# Fixed since 2026-11-17 (the user's request, moving them out of the notebook):
DOWN_THE_MIDDLE = False                        # the balance term (gibbs.py --down-the-middle): each data type's relative shortfall s
                                               # = sum of (prediction - target) / sum of targets, a misfit term A s^2 penalizing a type
                                               # predicted all low or all high; off since early November 2026 (REPORT.md, "Balance
                                               # between over- and underprediction"); True (A from the fit check) or 'zero-model'
                                               # (each type's own weight) for sensitivity tests (tools/run_nb.py DOWN_THE_MIDDLE=True;
                                               # the smoke test's reference values have it on)
MFD_UNCERTAINTY = 'as-given'                   # the MFD bins' uncertainties (preliminaries.py --mfd-uncertainty): as the inputs give
                                               # them; out of the notebook since 2026-11-18 (the user's choice: DATATYPES_EQUAL does
                                               # what it was for). 'two-measurements' or the M7.0-7.1 bin's relative sd for
                                               # sensitivity tests (tools/run_nb.py MFD_UNCERTAINTY='two-measurements')
DISPERSED_STARTS = True                        # every chain from its own prior draw (dispersed_starts.py); out of the notebook since
                                               # 2026-11-21 (the user's choice, with the best fit taken out of the workflow): False,
                                               # every chain from the NNLS best fit, which cleaning then computes, for tests only
                                               # (tools/run_quick_checks.sh)
SLIP_BLOCK, BIN_BLOCK = 'S', 'MFD'             # the row groups for the subsection and magnitude-bin summaries (cleaning names them)
FIXED = ('SLIP_SECTIONS', 'RUPTURE_SET', 'CFM_RATE_LINKS', 'DOWN_THE_MIDDLE',
         'SLIP_BLOCK', 'BIN_BLOCK', 'MFD_UNCERTAINTY', 'DISPERSED_STARTS')
# Retired from the notebook on 2026-11-27 (the user's request: to see whether the Alpine Fault's edge-versus-centre misfit
# can be solved without them), their code kept in the scripts: the summed slip rates along cross-sections (SLIP_SUM, its
# SLIP_SUM_L0 and CROSS_SECTIONS), the plate-rate cap (PLATE_RATE; back in the notebook since 2026-12-02, NOTEBOOK_DEFAULTS), the monotonic MFD (MFD_MONOTONIC; back in the notebook since 2026-12-01 as MFD_MONO_OVERALL and MFD_MONO_RUPTURES, NOTEBOOK_DEFAULTS) and the tapered slip
# along ruptures (SLIP_ALONG_RUPTURE; uniform, the inputs'). Off here; an older notebook that still sets one keeps its value,
# and run_nb.py may set them for tests (e.g. run_nb.py ... PLATE_RATE=True).
RETIRED = dict(SLIP_SUM=False, SLIP_SUM_L0=100, CROSS_SECTIONS='all',
               MFD_MONOTONIC=False,                    # an older notebook's or run_nb.py's MFD_MONOTONIC=True: MFD_MONO_OVERALL
               SLIP_ALONG_RUPTURE='uniform',
               TRACE_JUMP_MAX=False,                   # out of the notebook and the docs since 2026-11-30 (the user's request):
                                                       # off; preliminaries.py --trace-jump-max (rupture_jumps.py) kept, run_nb.py
                                                       # TRACE_JUMP_MAX=15 for tests
               MISFIT_SLIP='exact',                    # each slip-rate row by its fault's exact timeframe-corrected density
               MISFIT_PALEO='years',                   # each paleo site by its recurrence-interval PDF, in years (both out of the
                                                       # notebook since 2026-11-27, the user's choice; see REPORT, MISFIT settings
               MISFIT_MFD='linear')                    # with MFD_GR False, NZSHM22's bins scored as NZSHM22 does, a Gaussian in
                                                       # rate (the user, 2026-11-27; 'half' in the notebook before; 'log10' or
                                                       # 'half' for tests); ignored with MFD_GR
# MFD_GR_TAU retired from the workflow on 2026-11-30 (the user's request): MFD_GR True scores each bin by its own PDF
# (reading 1, gibbs.py --mfd-misfit pdf), with nothing else to set. The model's own b and N5 (reading 2, gibbs.py
# --mfd-summary, 2026-11-27) and the bins about a drawn G-R curve (gibbs.py --mfd-gr-tau, 2026-11-18) are set aside: their
# code stays in gibbs.py, reachable from its command line only.
# Back in the notebook since 2026-12-01 (the user's request; both on there): the monotonic MFD in two forms (the user's
# names), the whole MFD (the bins' totals plus the fixed off-fault and sub-seismogenic parts; MFD_MONOTONIC from 2026-11-30)
# and the model's own bins (the rule before), either or both. A notebook without the lines (before 2026-12-01) reads them
# as these, off; run_nb.py NAME=VALUE replaces the notebook's lines, or sets them for a notebook without them.
NOTEBOOK_DEFAULTS = dict(MFD_MONO_OVERALL=False, MFD_MONO_RUPTURES=False,
                         TURN_PIECES=False,   # TURN_PIECES (2026-12-01, the user's switch): with TURN_MAX, the turn pieces added
                         PLATE_RATE=False)    # PLATE_RATE (back in the notebook 2026-12-02, the user's request; retired 2026-11-27
                                              # to 12-02, off): each CROSS_SECTIONS strip's share of the plate rate at most
                                              # SLIP_RATE_FACTOR, a hard constraint (gibbs.py --plate-rate); off for notebooks without it
OVERRIDABLE = FIXED + tuple(RETIRED) + tuple(NOTEBOOK_DEFAULTS) + ('MMIN', 'RUN_DIR', 'RUN_PLAN', 'JUNCTION_CUTS')   # MMIN: out of the notebook since 2026-11-26   # JUNCTION_CUTS (set aside 2026-11-26): run_nb.py only    # what run_nb.py may set through _OVERRIDES (RUN_DIR: its own folder;
                                               # SPLIT_MERGE, set here by run_nb.py from 2026-11-25, is a notebook setting since
                                               # 2026-11-26, the user's request); RUN_PLAN: a fixed
                                               # plan, dict(chains, sweeps, burn, thin, replicates), in place of RUN_MINUTES's, for tests)
PLAN_KEYS = ('chains', 'sweeps', 'burn', 'thin', 'replicates')
# REWEIGHT (2026-11-30, the user's names): None (each data type at its stated uncertainties), 'equal-count' (each type's
# weight from its effective measurements, a third each; gibbs.py --group-weights equal), 'even-RMS' (OpenSHA's even fit on
# the RMS misfit; --group-weights even), 'even-MAD' (the even fit on the mean absolute deviation per measurement;
# --group-weights even-mad), 'equal-weight' (2026-12-02: each type's weight so that the types carry the same total relative
# precision, the curvature of their misfits under a relative shift of their predictions, the total expected misfit kept;
# fixed from the cleaned problem; --group-weights equal-weight). An older notebook's values are read as these (REWEIGHT_ALIASES); the run's config keeps the
# old key and values (datatypes_equal: False, 'fixed', 'even', 'even-mad', REWEIGHT_CONFIG) for older runs' readers, and
# the new name under 'reweight'.
REWEIGHT_CHOICES = (None, 'equal-count', 'equal-weight', 'even-RMS', 'even-MAD')
REWEIGHT_ALIASES = {False: None, True: 'even-RMS', 'even': 'even-RMS', 'fixed': 'equal-count', 'None': None}
REWEIGHT_GIBBS = {'equal-count': 'equal', 'equal-weight': 'equal-weight', 'even-RMS': 'even', 'even-MAD': 'even-mad'}
REWEIGHT_CONFIG = {None: False, 'equal-count': 'fixed', 'equal-weight': 'equal-weight', 'even-RMS': 'even', 'even-MAD': 'even-mad'}
REWEIGHT_TAG = {'equal-count': 'equalcount', 'equal-weight': 'equalweight', 'even-RMS': 'even', 'even-MAD': 'evenmad'}   # run names: _rweven as before


def derived_settings(g):
    """The derived settings, the fixed ones and the run's name, from the configuration cell's settings g (see the module's
    description). Raises ValueError for a misfit setting that is not one of MISFIT_CHOICES."""
    ov = dict(g.get('_OVERRIDES') or {})          # run_nb.py's overrides of the fixed settings
    unknown = set(ov) - set(OVERRIDABLE)
    if unknown:
        raise ValueError(f'overrides of {sorted(unknown)}: only {OVERRIDABLE} are set here')
    out = {}
    groups = (('slip', 'MISFIT_SLIP'), ('mfd', 'MISFIT_MFD'), ('paleo', 'MISFIT_PALEO'))
    g = dict(g, **{nm: ov.get(nm, g.get(nm, RETIRED[nm])) for _, nm in groups})   # out of the notebook (2026-11-27)
    for gr, nm in groups:
        if g[nm] not in MISFIT_CHOICES[gr]:
            raise ValueError(f'{nm} = {g[nm]!r}: use ' + ', '.join(repr(c_) for c_ in MISFIT_CHOICES[gr]))
    out['SLIP_MISFIT'], out['MFD_MISFIT'], out['PALEO_MISFIT'] = (MISFIT_GROUP_MODES[gr][g[nm]] for gr, nm in groups)
    out['MISFIT'] = {('linear', 'linear', 'rate'): 'linear', ('log10', 'log10', 'years'): 'log10',   # each group's mode above,
                     ('half',) * 3: 'half'}.get((g['MISFIT_SLIP'], g['MISFIT_MFD'], g['MISFIT_PALEO']), 'mixed')   # for gibbs.py
    if g['MFD_GR']:                                # MFD_GR: the bins scored by their own PDFs, whatever MISFIT_MFD says
        out['MFD_MISFIT'], out['MISFIT'] = 'pdf', 'mixed'
    fixed = dict(SLIP_SECTIONS=SLIP_SECTIONS, RUPTURE_SET=RUPTURE_SET,
                 CFM_SLIPRATES=CFM_SLIPRATES, CFM_RATE_LINKS=g['CFM_TEMPLATE_RHO'] is not None, DOWN_THE_MIDDLE=DOWN_THE_MIDDLE,
                 SLIP_BLOCK=SLIP_BLOCK, BIN_BLOCK=BIN_BLOCK, MFD_UNCERTAINTY=MFD_UNCERTAINTY)
    fixed['DISPERSED_STARTS'] = DISPERSED_STARTS
    fixed.update({k: ov.get(k, g.get(k, v)) for k, v in RETIRED.items()})   # retired from the notebook (2026-11-27)
    fixed.update({k: ov.get(k, g.get(k, v)) for k, v in NOTEBOOK_DEFAULTS.items()})   # the notebook's, else off (2026-12-01)
    for k in ('MFD_MONO_OVERALL', 'MFD_MONO_RUPTURES', 'PLATE_RATE'):
        if not isinstance(fixed[k], bool):
            raise ValueError(f'{k} = {fixed[k]!r}: use True or False')
    mm_ = fixed['MFD_MONOTONIC']                       # True (an older notebook's) or, once derived, the mode itself
    if mm_ not in (True, False, None, 'overall', 'ruptures', 'both'):
        raise ValueError(f'MFD_MONOTONIC = {mm_!r}: use MFD_MONO_OVERALL and MFD_MONO_RUPTURES (True or False)')
    mo_ = fixed['MFD_MONO_OVERALL'] or mm_ in (True, 'overall', 'both')
    mr_ = fixed['MFD_MONO_RUPTURES'] or mm_ in ('ruptures', 'both')
    fixed['MFD_MONO_OVERALL'] = mo_                    # MFD_MONOTONIC: the mode gibbs.py --mfd-monotonic takes (2026-12-01),
    fixed['MFD_MONOTONIC'] = 'both' if mo_ and mr_ else 'overall' if mo_ else 'ruptures' if mr_ else False   # or False
    fixed['MMIN'] = ov.get('MMIN', g.get('MMIN', 6.8))
    if 'REWEIGHT' in g:                                  # REWEIGHT (names since 2026-11-30, the user's): None, 'equal-count',
        rw_ = g['REWEIGHT']                              # 'even-RMS', 'even-MAD'; an older notebook's values read as them
        fixed['REWEIGHT'] = REWEIGHT_ALIASES.get(rw_, rw_) if rw_ is None or isinstance(rw_, (bool, str)) else rw_
    else:                                                # an older notebook's DATATYPES_EQUAL (before 2026-11-27): True its
        rw_ = g.get('DATATYPES_EQUAL', False)            # equal counts, False or None none
        fixed['REWEIGHT'] = 'equal-count' if rw_ is True else None if rw_ is None or rw_ is False else rw_
    fixed['NEUTRAL_PRIOR'] = g.get('NEUTRAL_PRIOR', False)   # NEUTRAL_PRIOR (2026-11-27): off for notebooks from before it   # out of the notebook since 2026-11-26; run_nb.py MMIN= for tests
    fixed.update({k: v for k, v in ov.items() if k in FIXED})
    fixed['SPLIT_MERGE'] = g.get('SPLIT_MERGE', 0)
    fixed['JUNCTION_CUTS'] = ov.get('JUNCTION_CUTS')   # junction_cuts.py's alpha, None (off) unless run_nb.py sets it: out of
                                                       # the notebook since 2026-11-26 (the user's choice), its code kept   # the notebook's SPLIT_MERGE (2026-11-26); 0 for notebooks from before it
    if not (isinstance(fixed['SPLIT_MERGE'], int) and fixed['SPLIT_MERGE'] >= 0):
        raise ValueError(f"SPLIT_MERGE = {fixed['SPLIT_MERGE']!r}: give the proposals per chain per sweep, 0 for none")
    if 'CFM_SLIPRATES' in ov and ov['CFM_SLIPRATES'] is not True:
        raise ValueError('CFM_SLIPRATES is always True since 2026-11-23 (the slip rates from the CFM; the inputs\' own '
                         'slip-rate Gaussians are no longer used)')
    if not (isinstance(fixed['DOWN_THE_MIDDLE'], bool) or fixed['DOWN_THE_MIDDLE'] == 'zero-model'):
        raise ValueError(f"DOWN_THE_MIDDLE = {fixed['DOWN_THE_MIDDLE']!r}: use True (the balance term), 'zero-model' (its "
                         'per-type weights) or False (the Gaussian misfit alone)')
    out.update(fixed)
    out['RUN_PLAN'] = ov.get('RUN_PLAN')           # None: planned from RUN_MINUTES just before sampling (tools/run_plan.py)
    if out['RUN_PLAN'] is not None:
        if not (isinstance(out['RUN_PLAN'], dict) and set(PLAN_KEYS) <= set(out['RUN_PLAN'])):
            raise ValueError(f"RUN_PLAN = {out['RUN_PLAN']!r}: give dict({', '.join(k + '=...' for k in PLAN_KEYS)})")
        out['RUN_PLAN'] = dict(dict(hyper_every=1), **out['RUN_PLAN'])
    out['_T0'] = int(time.time())                  # the start time: the run's name and, with SEED None, its seed
    out['RUN_NAME'] = run_name(g, out)
    out['RUN_DIR'] = ov.get('RUN_DIR', os.path.join(g['DATA_DIR'], out['RUN_NAME']))   # everything the workflow writes:
    return out                                     # by default a new subfolder of DATA_DIR, so that each run has its own


def run_name(g, d):
    """The default RUN_DIR's name: the settings that tell runs apart, and the start time. g: the settings; d: the derived
    and fixed ones (derived_settings)."""
    S = dict(g)
    S.update(d)
    return (('SLIP_SECTIONS' + str(S['SLIP_SECTIONS']) + '_' if S['SLIP_SECTIONS'] != 'auto' else '')
            + (f"MFD_UNCERTAINTY{S['MFD_UNCERTAINTY']}_" if S['MFD_UNCERTAINTY'] != 'as-given' else '')
            + (f"DOWN_THE_MIDDLE_{S['DOWN_THE_MIDDLE']}_" if S['DOWN_THE_MIDDLE'] is not False else '')
            + f"{S['RUN_MINUTES']:g}min_floor{S['FLOOR']}"
            + (f"_misfit{S['MISFIT']}" if S['MISFIT'] != 'mixed' else
               f"_misfit_slip{S['MISFIT_SLIP']}_mfd{'pdf' if S['MFD_GR'] else S['MISFIT_MFD']}_paleo{S['MISFIT_PALEO']}")
            + ('_mfdmonotonic' if S['MFD_MONOTONIC'] in ('overall', 'both', True) else '')   # MFD_MONO_OVERALL
            + ('_mfdmonorup' if S['MFD_MONOTONIC'] in ('ruptures', 'both') else '')          # MFD_MONO_RUPTURES (2026-12-01)
            + ('_dsrtapered' if S['SLIP_ALONG_RUPTURE'] == 'tapered' else '')
            + (f"_splitmerge{d['SPLIT_MERGE']}" if d.get('SPLIT_MERGE') else '')
            + (f"_mc{S['MOMENT_CONSTANT']:g}" if S.get('MOMENT_CONSTANT', 9.05) != 9.05 else '')
            + ('_csep' if S.get('CSEP_REGION') else '')
            + (f"_jump{S['TRACE_JUMP_MAX']:g}" if S.get('TRACE_JUMP_MAX') else '')   # TRACE_JUMP_MAX (2026-11-26)
            + (f"_turn{S['TURN_MAX']:g}" if S.get('TURN_MAX') else '')               # TURN_MAX (2026-11-30)
            + ('_turnpieces' if S.get('TURN_PIECES') else '')                          # TURN_PIECES (2026-12-01)
            + (f"_cuts{S['JUNCTION_CUTS']:g}" if S.get('JUNCTION_CUTS') else '')   # JUNCTION_CUTS (2026-11-26)
            + (f"_mmin{S['MMIN']:g}" if S.get('MMIN', 6.8) != 6.8 else '')       # MMIN (2026-11-26)     # CSEP_REGION (2026-11-26): on by default, named when on
            + ('_mfdgrb' + '-'.join(f'{x_:g}' for x_ in S['MFD_GR_B']) + 'N' + '-'.join(f'{x_:g}' for x_ in S['MFD_GR_N5'])
               + 's' + '-'.join(f'{x_:g}' for x_ in S['MFD_GR_NSCALE'])
               + ('m' + '-'.join(f'{x_:g}' for x_ in (MAGUNCERT if S['RECONSIDER_MAGUNCERT'] is True else S['RECONSIDER_MAGUNCERT']))
                  if S.get('RECONSIDER_MAGUNCERT') else '') if S['MFD_GR'] else '')
            + (f"_rw{REWEIGHT_TAG.get(S['REWEIGHT'], S['REWEIGHT'])}" if S.get('REWEIGHT') else '')
            + ('_neutral' if S.get('NEUTRAL_PRIOR') else '')   # NEUTRAL_PRIOR (2026-11-27)
            + (f"_platemax{S['SLIP_RATE_FACTOR']:g}all" if S['PLATE_RATE'] else '')   # every strip since 2026-11-24
            + ('_cfm' + ('tf' if S['CFM_TIMEFRAME'] else '')
               + (f"tmpl{S['CFM_TEMPLATE_RHO']:g}" + ('links' if S['CFM_RATE_LINKS'] else '')
                  if S['CFM_TEMPLATE_RHO'] is not None else '') if S['CFM_SLIPRATES'] else '')
            + (f"_srf{S['SLIP_RATE_FACTOR']:g}" if S['SLIP_RATE_FACTOR'] != 0.8 else '')
            + (f"_slipsumproj{S['CROSS_SECTIONS']}_L0{S['SLIP_SUM_L0']:g}" if S['SLIP_SUM'] else '')
            + f"_{d['_T0']}")
