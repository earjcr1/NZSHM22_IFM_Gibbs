#!/usr/bin/env python3
"""cfm_sliprates.py -- the slip-rate rows rebuilt from the NZ Community Fault Model (preliminaries.py --cfm-sliprates).

    python cfm_sliprates.py CFM_CSV RUPTURE_SET --A cru_A.txt --d cru_D.txt      (the rebuild, as a report)

The NZSHM22 inputs (cru_A, cru_D) give each subsection's slip rate as a Gaussian: its row is the rupture set's average
slips over sigma (m/yr) and its target 0.8 SlipRate / sigma, with sigma = 2 SD and SD half the CFM's min-to-max range
(the inversion's 0.8 scaling the rates; REPORT.md, "The slip rates from the CFM"). The CFM's own numbers
(NZ_CFM_v1_0.csv: SR_pref, SR_min, SR_max in mm/yr, one line per parent fault) are lopsided, and that is lost.

With --cfm-sliprates each slip-rate row of the inputs is rebuilt from its parent fault's CFM line (by name), as a split
normal in the slip rate itself (mm/yr, linear, as measured in the field):
  - its mode is f SR_pref (or, with --cfm-pref median, its median is, the mode moved accordingly; a fault whose mode
    would then fall at or below 0 keeps SR_pref as the mode), f the slip-rate factor, the assumed fraction of a fault's slip rate the ruptures take up
    (--slip-rate-factor; by default the inputs' own, 0.8, f = target x sigma / SlipRate, checked on every row);
  - below the mode its sd is sigma_lo = f (SR_pref - SR_min) / NSIG, above it sigma_hi = f (SR_max - SR_pref) / NSIG:
    SR_min and SR_max read as NSIG sigma either side (default 2, the reading agreed with colleagues on 2026-11-05; the
    inputs read them as 1), so each side's sd is f times half its width (no multiplier: --slip-sd-multiplier, 2 until
    2026-11-09 and 1 since, was removed on 2026-11-23, the user's request). The factor f, the
    assumed fraction of a fault's slip rate the ruptures take up, scales the whole distribution, sds included, as a
    fixed factor on an uncertain rate must (the inputs scale only their targets, so their sigma is 1/f too wide);
  - a side of zero width takes the other side's; a fault with SR_min = SR_pref = SR_max, its sd = the mode itself
    (as the inputs do for an SD of 0);
  - the row is rescaled to sigma_ref = (sigma_lo + sigma_hi) / 2: coefficients average slip / sigma_ref, target mode /
    sigma_ref, so a residual r below the target is weighed (sigma_ref / sigma_lo)^2 r^2 and one above
    (sigma_ref / sigma_hi)^2 r^2 (the sampler's split misfit, gibbs.py), and the summed slip rates (--slip-sum), which
    take each subsection's target and sigma from its row, sum the modes with sigma_ref.
Every other row is as the inputs give it."""
import argparse
import csv
import json
import os
import re

import numpy as np
import scipy.sparse as sp

NSIG_DEFAULT = 2.0                            # SR_min and SR_max at 2 sd (the inputs read them at 1)
LINK_KM = 5.0                                 # --cfm-rate-links: identical triples on traces this close are one estimate


RATE_FIXES = 'cfm_rate_fixes.csv'                # beside the CFM's CSV: faults whose rate is another's (Name, same_as, reason)


def rate_fixes(path):
    """The CFM's rate fixes kept beside the CSV at path (cfm_rate_fixes.csv; data/ for cru_common.CFM_CSV): fault name ->
    (the fault whose rate and range it takes, the reason), {} without the file. A fault whose comment says its rate was
    borrowed but whose numbers differ from its source's takes the source's, in the CFM's rates, its rounding steps, the
    timeframe-corrected table and the template and link triples alike (the user's choice for Teviot, 2026-11-18)."""
    f_ = os.path.join(os.path.dirname(os.path.abspath(path)), RATE_FIXES)
    if not os.path.exists(f_):
        return {}
    with open(f_, encoding='utf-8-sig', newline='') as f:
        return {r['Name'].strip(): (r['same_as'].strip(), r.get('reason', '').strip()) for r in csv.DictReader(f)
                if r.get('Name', '').strip()}


def _apply_fixes(out, path):
    """out (name -> value) with each fixed fault's value its source's (rate_fixes)."""
    for p, (src, _) in rate_fixes(path).items():
        if src not in out:
            raise ValueError(f'{RATE_FIXES}: {p} takes the rate of {src!r}, which is not in {os.path.basename(path)}')
        if p in out:
            out[p] = out[src]
    return out


def load_cfm(path):
    """The CFM's slip rates by fault name: name -> (SR_pref, SR_min, SR_max), mm/yr (with rate_fixes applied)."""
    out = {}
    with open(path, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            nm = row['Name'].strip()
            try:
                v = tuple(float(row[k]) for k in ('SR_pref', 'SR_min', 'SR_max'))
            except (KeyError, ValueError):
                raise ValueError(f'{path}: fault {nm!r} has no numeric SR_pref, SR_min and SR_max')
            if nm in out and out[nm] != v:
                raise ValueError(f'{path}: fault {nm!r} appears twice with different slip rates')
            out[nm] = v
    return _apply_fixes(out, path)


def load_cfm_steps(path):
    """Each fault's rounding step (mm/yr): the finest of its SR_pref, SR_min and SR_max as written, 10^-(decimal places)
    of the shortest form of each (neither the CSV nor the spreadsheet keeps trailing zeros, so a '2' beside 1.5 and 2.8
    is taken as given to 0.1, the fault's numbers being set at one precision)."""
    dec = lambda v: len(v.split('.')[1]) if '.' in v else 0
    out = {}
    with open(path, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            out[row['Name'].strip()] = min(10.0 ** -dec(str(row[k]).strip()) for k in ('SR_pref', 'SR_min', 'SR_max'))
    return _apply_fixes(out, path)


def load_rate_sources(path):
    """The faults whose CFM slip rate is their own or borrowed, not a template (data/cfm_rate_sources.csv: Name, kind
    ('own sites', 'own measurement' or 'borrowed'), source (the fault a borrowed rate comes from), evidence): name ->
    (kind, source or None)."""
    with open(path, encoding='utf-8-sig', newline='') as f:
        return {r['Name'].strip(): (r['kind'].strip(), (r.get('source') or '').strip() or None)
                for r in csv.DictReader(f) if r.get('Name', '').strip()}


def template_factors(cfm_csv, rupture_dir, rho, links=False, sources=None):
    """--cfm-template-rho: the faults whose slip rates share one estimate, their errors correlated (rho). Two kinds:
      - templates: faults of QualCode 2-5 (rates from comparisons with nearby faults, geomorphology, geodesy, or none:
        Seebeck et al.'s quality codes) with an identical SR_pref, SR_min and SR_max as written;
      - with links (--cfm-rate-links), rates borrowed from another fault, of any QualCode (rate_links): a comment naming
        the fault the rate was taken from or scaled from, or an identical triple on an adjacent trace or on a fault of the
        same name; the links' connected faults form a cluster.
    Faults i and j are correlated (C_ij = rho) when they share a template or a cluster, and each fault's rows are weighted
    1 / sqrt(sum_j C_ij) = 1 / sqrt(1 + m rho), m the faults it is correlated with: for a template alone (m = n - 1), at
    rho = 1, a group of n counts as one measurement, as a section's subsections do; a fault in both a template and a
    cluster is correlated with both, without the two groups being merged. sources (--cfm-rate-sources,
    load_rate_sources): faults whose identical triple is a coincidence, their rate their own (from their own sites or
    measurement) or borrowed from a named fault, are left out of the templates; a borrowed one is linked to its source
    (with links). Returns (the factor per raw slip-rate row,
    subsections in FaultID order; report lines; the links, one (rule, fault, source, evidence) per line, or []; each raw
    slip-rate row's parent fault and each fault's set of correlated faults, for section_factors)."""
    if not (0.0 < rho <= 1.0):
        raise ValueError(f'--cfm-template-rho {rho:g}: give a correlation above 0 and at most 1')
    sub = load_subsections(rupture_dir)
    used = set(sub['parent'])
    info, rows = {}, {}
    with open(cfm_csv, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            nm = row['Name'].strip()
            if nm in used:
                info[nm] = (tuple(str(row[k]).strip() for k in ('SR_pref', 'SR_min', 'SR_max')), str(row.get('QualCode', '')).strip())
                rows[nm] = row
    if any(info[p][1] == '' for p in used):
        raise ValueError(f'{cfm_csv}: --cfm-template-rho needs the QualCode column for every fault')
    for p, (src_, _) in rate_fixes(cfm_csv).items():   # a fixed fault's triple is its source's (rate_fixes), so the links
        if p in info and src_ in rows:             # and templates see it as the source's numbers
            info[p] = (tuple(str(rows[src_][k]).strip() for k in ('SR_pref', 'SR_min', 'SR_max')), info[p][1])
    src = {} if sources is None else dict(sources)
    groups = {}
    for p in sorted(used):
        t, q = info[p]
        if q in ('2', '3', '4', '5') and p not in src:   # a rate of its own, or borrowed, is no template
            groups.setdefault(t, []).append(p)
    mates = {p: set() for p in used}                 # the faults each one is correlated with
    for ps in groups.values():
        if len(ps) > 1:
            for p in ps:
                mates[p] |= set(ps) - {p}
    m_tmpl = {p: len(mates[p]) for p in used}
    L_links = []
    if links:
        if any('Comments' not in r for r in rows.values()):
            raise ValueError(f'{cfm_csv}: --cfm-rate-links needs the Comments column')
        L_links = rate_links({p: (info[p][0], rows[p]['Comments']) for p in used}, fault_traces(rupture_dir))
        have = {frozenset((a_, b_)) for _, a_, b_, _ in L_links}
        for p, (kind, s_) in sorted(src.items()):         # --cfm-rate-sources: a borrowed rate linked to its source
            if kind == 'borrowed' and p in used and s_ in used and frozenset((p, s_)) not in have:
                L_links.append(('listed', p, s_, 'its rate borrowed from this fault (--cfm-rate-sources)'))
        par = {p: p for p in used}
        def root(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        for _, a, b, _ in L_links:
            par[root(a)] = root(b)
        clusters = {}
        for p in used:
            clusters.setdefault(root(p), set()).add(p)
        for c in clusters.values():
            for p in c:
                mates[p] |= c - {p}
    fac = {p: 1.0 / np.sqrt(1.0 + len(mates[p]) * rho) if mates[p] else 1.0 for p in used}
    per_row = np.array([fac[p] for p in sub['parent']])
    n_src = sum(1 for p in used if p in src and info[p][1] in ('2', '3', '4', '5'))
    big = sorted(((len(ps), t) for t, ps in groups.items() if len(ps) > 1), reverse=True)
    n_in = sum(n for n, _ in big)
    L = [f'== slip-rate templates (--cfm-template-rho {rho:g}): {n_in} faults of QualCode 2-5 share their SR_pref / SR_min / '
         f'SR_max with another, in {len(big)} groups; each fault\'s rows weighted 1 / sqrt(1 + (n - 1) x {rho:g}) for a group of '
         f'n, so {"each group counts as one measurement" if rho == 1 else f"a group of n counts as n / (1 + (n - 1) x {rho:g}) measurements"}; '
         'largest: ' + ', '.join(f'{"/".join(t)} ({n})' for n, t in big[:5])] + ([f'   {n_src} faults of QualCode 2-5 left out of the templates, their rates their own or borrowed (--cfm-rate-sources: '
           + ', '.join(f'{k} {sum(1 for p in used if src.get(p, ("",))[0] == k)}' for k in ('own sites', 'own measurement', 'borrowed'))
           + ')'] if src else [])
    if links:
        kinds = {k: sum(1 for l in L_links if l[0] == k) for k in ('comment', 'adjacent', 'same name', 'listed')}
        more = sorted(p for p in used if len(mates[p]) > m_tmpl[p])
        n1 = sum(1 for p in more if info[p][1] == '1')
        L.append(f'== borrowed slip rates (--cfm-rate-links): {len(L_links)} links ({kinds["comment"]} from the CFM\'s comments, '
                 f'{kinds["adjacent"]} identical triples within {LINK_KM:g} km, {kinds["same name"]} on faults of one name'
                 + (f', {kinds["listed"]} listed as borrowed (--cfm-rate-sources)' if kinds['listed'] else '') + '); '
                 f'{len(more)} faults correlated with more faults than their template\'s ({n1} of QualCode 1), each weighted '
                 f'1 / sqrt(1 + m x {rho:g}) for the m faults it shares a template or a cluster with')
    return per_row, L, L_links, (list(sub['parent']), mates)


def section_factors(sec, parents, mates, rho):
    """The correlation counted between slip-rate sections, not faults (preliminaries.py, with sections): a section
    already counts its subsections' copies once (1/sqrt(k)), whichever faults they lie on, so faults that share a section
    are not counted as correlated again. Sections s and t are correlated when a fault of t is one of a fault of s's
    correlated faults (or the same fault); each section's rows are weighted 1 / sqrt(1 + m rho), m the sections it is
    correlated with. Equal to the faults' weights wherever every section is one fault. sec: each slip row's section;
    parents: each slip row's parent fault (None for a row beyond the rupture set's subsections). Returns (the weight per
    row, the number of sections holding two or more correlated faults)."""
    sec = np.asarray(sec)
    S = int(sec.max()) + 1 if len(sec) else 0
    faults = [set() for _ in range(S)]
    for s_, p in zip(sec, parents):
        if p is not None:
            faults[s_].add(p)
    where = {}
    for s_, fs in enumerate(faults):
        for p in fs:
            where.setdefault(p, set()).add(s_)
    w = np.ones(S)
    inside = 0
    for s_, fs in enumerate(faults):
        near = set()
        for p in fs:
            near |= where.get(p, set())
            for q in mates.get(p, ()):
                near |= where.get(q, set())
        near.discard(s_)
        if near:
            w[s_] = 1.0 / np.sqrt(1.0 + len(near) * rho)
        if any(mates.get(p, set()) & fs for p in fs):
            inside += 1
    return w[sec], inside



def _norm(s):
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', s.lower()).split())


def _base(n):
    """A fault's name before a colon, a ' - ' or a number: 'Turi' of 'Turi: North', 'Hyde' of 'Hyde South - The Twins'."""
    return re.split(r':| - |\s+\d', n)[0].strip()


def fault_traces(rupture_dir):
    """Each parent fault's surface trace in the rupture set, as a list of (n, 2) lon/lat arrays, one per subsection."""
    F = json.load(open(os.path.join(rupture_dir, 'fault_sections.geojson')))['features']
    tr = {}
    for f in F:
        g = f['geometry']
        for ln in ([g['coordinates']] if g['type'] == 'LineString' else g['coordinates']):
            tr.setdefault(str(f['properties']['ParentName']).strip(), []).append(np.array([c[:2] for c in ln], float))
    return tr


def _trace_km(a, b):
    """The least distance (km) between two traces: every vertex of each against every segment of the other, on a flat
    projection at their mean latitude."""
    lat0 = np.mean(np.concatenate(a + b)[:, 1])
    k = np.array([111.32 * np.cos(np.radians(lat0)), 110.57])
    def one_way(P, S):
        P = np.concatenate(P) * k
        A_ = np.concatenate([s_[:-1] for s_ in S if len(s_) > 1]) * k
        B_ = np.concatenate([s_[1:] for s_ in S if len(s_) > 1]) * k
        D = B_ - A_
        t = np.clip(((P[:, None] - A_[None]) * D[None]).sum(-1) / np.maximum((D * D).sum(-1), 1e-12)[None], 0.0, 1.0)
        return np.sqrt(((A_[None] + t[..., None] * D[None] - P[:, None]) ** 2).sum(-1)).min()
    return min(one_way(a, b), one_way(b, a))


_COPY = r'(?:from|as|as for|same as|equal to|that for|that of|with)'
_PART = re.compile(r'\b(combined|minus|plus|budget|sharing|partition|lower|higher|less than|junction|balanc|conservative)', re.I)
_RATE = re.compile(r'\b(SR|slip[- ]rates?|rates?)\b', re.I)


def rate_links(faults, traces, km=LINK_KM):
    """--cfm-rate-links: the faults whose CFM slip rate was borrowed from another's, of any QualCode. faults: name ->
    ((SR_pref, SR_min, SR_max) as written, the CFM's comment); traces: fault_traces. Three rules:
      - comment: a sentence of the comment that speaks of a rate names another fault of the set right after 'from', 'as',
        'same as', 'equal to', 'that for', 'that of' or 'with' ('SR from Lyell', 'adopted from adjacent Old Man Fault'),
        or right before 'fault', 'source', 'SR' or 'rate' ('50% of the Hyde north rate', 'about half that of the Hororata
        source'): by its full name; within one fault system ('Alpine: ...'), by the part after the colon or, failing
        that, its first word if the two SR_pref are equal ('from George-Milford' -> Alpine: George to Jacksons); or by
        the name the faults of one family share (Turi: Central, North, South). Scaled copies count ('0.5X', '3/4 of');
        sentences of sums, differences and budgets ('combined', 'minus', 'sharing', 'lower', 'junction', ...), where an
        independent term enters, do not;
      - adjacent: an identical triple on traces within km of each other;
      - same name: an identical triple on two faults of one family name (Ariel Bank and Ariel Bank 2).
    Returns [(rule, fault, source, evidence)], each pair once per rule."""
    names = sorted(faults)
    full = {p: _norm(p) for p in names}
    system = {p: p.split(':')[0].strip() if ':' in p else None for p in names}
    bases = sorted({_base(p) for p in names}, key=len, reverse=True)
    out = []
    for p in names:
        found = {}
        for sent in re.split(r'(?<=[.;])\s+', faults[p][1]):
            if not _RATE.search(sent) or _PART.search(sent):
                continue
            ns = ' ' + _norm(sent) + ' '
            def near(nm):
                if ' ' + nm + ' ' not in ns:             # the quick test first: most names are not in the sentence
                    return False
                e = re.escape(nm)
                return bool(re.search(' ' + _COPY + ' (?:the )?(?:adjacent |nearby )?' + e + ' ', ns)
                            or re.search(' ' + e + ' (?:fault |source )?(?:sr|slip rate|rate)s? ', ns)
                            or re.search(' ' + e + ' (?:fault|source) ', ns))
            hit = []
            for q in sorted(names, key=lambda q: -len(full[q])):
                if q != p and near(full[q]) and not any(full[q] in full[h] for h in hit):
                    hit.append(q)
            if not hit and system[p]:
                sib = [q for q in names if q != p and system[q] == system[p]]
                hit = [q for q in sib if near(_norm(q.split(':', 1)[1]))]
                if not hit:
                    hit = [q for q in sib if near(_norm(q.split(':', 1)[1]).split()[0]) and faults[q][0][0] == faults[p][0][0]]
            if not hit:
                for b in bases:
                    nb = _norm(b)
                    if len(nb) >= 4 and b != _base(p) and (' ' + nb + ' ') not in (' ' + full[p] + ' ') and near(nb):
                        hit = [q for q in names if _base(q) == b and q != p]
                        break
            for q in hit:
                found.setdefault(q, sent.strip())
        out += [('comment', p, q, s_) for q, s_ in sorted(found.items())]
    by_t = {}
    for p in names:
        by_t.setdefault(faults[p][0], []).append(p)
    box = {p: (np.concatenate(traces[p]).min(0), np.concatenate(traces[p]).max(0)) for p in names}
    pad = km / 60.0                                  # degrees: over km at every New Zealand latitude
    for t, ps in by_t.items():
        for i, p in enumerate(ps):
            for q in ps[i + 1:]:
                if _base(p) == _base(q):
                    d = _trace_km(traces[p], traces[q])
                    out.append(('adjacent' if d <= km else 'same name', p, q, f'{"/".join(t)}, {d:.1f} km apart'))
                elif (box[p][0] - pad <= box[q][1]).all() and (box[q][0] - pad <= box[p][1]).all():
                    d = _trace_km(traces[p], traces[q])
                    if d <= km:
                        out.append(('adjacent', p, q, f'{"/".join(t)}, {d:.1f} km apart'))
    return out


def load_subsections(rupture_dir):
    """The rupture set's subsections in FaultID order: parent name, SlipRate and SlipRateStdDev (mm/yr)."""
    F = json.load(open(os.path.join(rupture_dir, 'fault_sections.geojson')))['features']
    pr = [f['properties'] for f in F]
    if [int(p['FaultID']) for p in pr] != list(range(len(pr))):
        raise ValueError(f'{rupture_dir}/fault_sections.geojson: FaultIDs are not 0, 1, 2, ... in order')
    return dict(parent=[str(p['ParentName']).strip() for p in pr], rate=np.array([float(p['SlipRate']) for p in pr]),
                sd=np.array([float(p['SlipRateStdDev']) for p in pr]))


def inputs_slip(A, d, rupture_dir, moment_c=None):
    """The inputs' slip-rate rows (raw rows 0 .. subsections - 1) checked against the rupture set: dict(sub, the
    subsections; ns, their number; Ar, A as CSR; sig_old, each row's sigma in m/yr, from its coefficients against
    average_slips.csv (NaN for a row with no ruptures); f, the inputs' slip-rate factor, target x sigma / SlipRate,
    checked to be one number for every row: 0.8 in NZSHM22)."""
    from plate_rate import rupture_matrix
    sub = load_subsections(rupture_dir)
    ns = len(sub['parent'])
    S = rupture_matrix(rupture_dir, ns, moment_c=moment_c)             # subsections x ruptures, average slip (m)
    if S.shape[1] != A.shape[1]:
        raise ValueError(f'the inputs have {A.shape[1]} ruptures and the rupture set {S.shape[1]}')
    Ar = sp.csr_matrix(A)
    Ar.sort_indices()
    S.sort_indices()
    sig_old = np.full(ns, np.nan)                                        # each row's sigma, m/yr
    for j in range(ns):
        ai, av = Ar.indices[Ar.indptr[j]:Ar.indptr[j + 1]], Ar.data[Ar.indptr[j]:Ar.indptr[j + 1]]
        si, sv = S.indices[S.indptr[j]:S.indptr[j + 1]], S.data[S.indptr[j]:S.indptr[j + 1]]
        if not np.array_equal(ai, si):
            raise ValueError(f'input row {j}: its ruptures are not subsection {j}\'s in the rupture set (indices.csv); '
                             'the slip-rate rows must be the subsections in FaultID order')
        if len(ai):
            q = sv / av
            if np.ptp(q) > 1e-6 * np.abs(q).max():
                raise ValueError(f'input row {j}: its coefficients are not in proportion to the average slips')
            sig_old[j] = q.mean()
    has = np.isfinite(sig_old) & (sub['rate'] > 0)
    f = np.full(ns, np.nan)
    f[has] = d[:ns][has] * sig_old[has] / (sub['rate'][has] * 1e-3)      # the inputs' factor on each row (0.8)
    f_ref = float(np.median(f[has]))
    if np.ptp(np.round(f[has], 9)) > 1e-6 * abs(f_ref):
        raise ValueError(f'the inputs\' factor on the slip rates (target x sigma / SlipRate) varies from row to row '
                         f'({np.nanmin(f):.6g} to {np.nanmax(f):.6g})')
    # the inputs' multiplier on SlipRateStdDev (2: sigma = 2 SD), checked on every row with an SD; a row with SD 0 has
    # sigma = f x SlipRate instead (the rate itself, as targeted)
    sd0 = sub['sd'] == 0
    hm = np.isfinite(sig_old) & ~sd0
    mm = sig_old[hm] * 1e3 / sub['sd'][hm]
    m_ref = float(round(float(np.median(mm)), 9))                        # 2, to rounding
    if np.ptp(mm) > 1e-6 * m_ref:
        raise ValueError(f'the inputs\' multiplier on SlipRateStdDev (sigma / SD) varies from row to row ({mm.min():.6g} to '
                         f'{mm.max():.6g})')
    return dict(sub=sub, ns=ns, Ar=Ar, sig_old=sig_old, f=f_ref, m=m_ref, sd0=sd0)


def load_timeframe(path, shape='fit', nsig=NSIG_DEFAULT):
    """--cfm-timeframe: timeframe_sliprates.py's table, by fault name -> (centre, lower end, upper end) in mm/yr, which
    rebuild takes as SR_pref, SR_min and SR_max (the ends nsig sds from the centre). shape 'fit' (--cfm-timeframe-shape,
    the default since 2026-11-09): the split normal fitted to each corrected distribution's 16%, 50% and 84% points
    (sn_centre, centre - nsig sn_sd_lo, centre + nsig sn_sd_hi; the lower end may be below 0); 'ends' (before): the
    corrected distribution's mode, 2.5% and 97.5% points."""
    if shape not in ('fit', 'ends'):
        raise ValueError(f'--cfm-timeframe-shape {shape}: use fit or ends')
    out = {}
    with open(path, encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if shape == 'ends':
                out[row['Name'].strip()] = (float(row['mode']), float(row['q025']), float(row['q975']))
            elif 'sn_centre' not in row:
                raise ValueError(f'{path} has no fitted split normals (sn_centre ...): rerun timeframe_sliprates.py, or '
                                 'give --cfm-timeframe-shape ends')
            else:
                c, lo, hi = float(row['sn_centre']), float(row['sn_sd_lo']), float(row['sn_sd_hi'])
                out[row['Name'].strip()] = (c, c - nsig * lo, c + nsig * hi)
    return _apply_fixes(out, path)                 # a fixed fault takes its source's corrected distribution too


def rebuild(A, d, rupture_dir, cfm_csv, nsig=NSIG_DEFAULT, srf=None, pref_as='mode', rounding=False,
            timeframe=None, timeframe_shape='fit', moment_c=None):
    """The inputs' slip-rate rows (raw rows 0 .. subsections - 1) rebuilt from the CFM, each split normal scaled as a whole
    by srf (default: the inputs' own factor, 0.8). timeframe (--cfm-timeframe): timeframe_sliprates.py's table, whose
    mode, 2.5% and 97.5% points of each fault's timeframe-corrected slip rate take the places of SR_pref, SR_min and SR_max
    (with factor 1, no rounding, the mode as the mode); with timeframe_shape 'fit' (the default), each fault's split
    normal fitted to the corrected distribution's 16%, 50% and 84% points instead (load_timeframe). Returns (A, d with those rows rebuilt, L2 and H2 per raw row: the
    split misfit's weights below and above each target, 1 on every other row, a per-subsection table, report lines)."""
    if not nsig > 0:
        raise ValueError('--cfm-sigmas must be positive')
    if srf is not None and not srf > 0:
        raise ValueError('--slip-rate-factor must be positive')
    I = inputs_slip(A, d, rupture_dir, moment_c)
    sub, ns, Ar, sig_old = I['sub'], I['ns'], I['Ar'], I['sig_old']
    cfm = load_cfm(cfm_csv)
    miss = sorted({p for p in sub['parent'] if p not in cfm})
    if miss:
        raise ValueError(f'{len(miss)} parent faults of the rupture set are not in {cfm_csv} by name: '
                         + ', '.join(miss[:10]) + (' ...' if len(miss) > 10 else ''))
    if timeframe is not None:
        if rounding or pref_as != 'mode':
            raise ValueError('--cfm-timeframe takes its own modes and 95% points: give it without --cfm-rounding and '
                             '--cfm-pref median')
        tf = load_timeframe(timeframe, timeframe_shape, nsig)
        miss = sorted({p for p in sub['parent'] if p not in tf})
        if miss:
            raise ValueError(f'{len(miss)} parent faults of the rupture set are not in {timeframe}: ' + ', '.join(miss[:10]))
        cfm = tf
    pref, smin, smax = (np.array([cfm[p][t] for p in sub['parent']]) for t in range(3))
    neg = (smin < 0) & (timeframe is None or timeframe_shape != 'fit')      # a fitted split normal's lower end may be < 0
    if (smin > pref).any() or (smax < pref).any() or neg.any():
        bad = sorted({sub['parent'][j] for j in np.flatnonzero((smin > pref) | (smax < pref) | neg)})
        raise ValueError(f'{cfm_csv}: SR_min <= SR_pref <= SR_max (and SR_min >= 0) fails for ' + ', '.join(bad))
    f = np.full(ns, I['f'] if srf is None else float(srf))                # the slip-rate factor, on the whole distribution
    mode = f * pref * 1e-3                                               # m/yr
    lo_w, hi_w = f * (pref - smin) * 1e-3 / nsig, f * (smax - pref) * 1e-3 / nsig   # f on everything
    both0, lo0, hi0 = (lo_w == 0) & (hi_w == 0), (lo_w == 0) & (hi_w > 0), (hi_w == 0) & (lo_w > 0)
    s_lo = np.where(lo0, hi_w, np.where(both0, mode, lo_w))
    s_hi = np.where(hi0, lo_w, np.where(both0, mode, hi_w))
    if (s_lo <= 0).any() or (s_hi <= 0).any():
        bad = sorted({sub['parent'][j] for j in np.flatnonzero((s_lo <= 0) | (s_hi <= 0))})
        raise ValueError(f'{cfm_csv}: a slip rate of 0 with no range gives no uncertainty: ' + ', '.join(bad))
    widen = np.ones(ns)
    qstep = np.zeros(ns)
    if rounding:                      # --cfm-rounding: each number known to half its fault's step q (uniform, variance
        steps = load_cfm_steps(cfm_csv)   # q^2/12): the mode's, f^2 q^2/12, on both sides; each width's, a difference of two
        qstep = np.array([steps[p] for p in sub['parent']]) * 1e-3     # rounded numbers, c^2 2 q^2/12 (c each side's sd
        cc = f / nsig                                                   # per unit of width); added in quadrature
        add = qstep ** 2 * (f ** 2 + 2.0 * cc ** 2) / 12.0
        w_lo, w_hi = np.sqrt(s_lo ** 2 + add), np.sqrt(s_hi ** 2 + add)
        widen = np.maximum(w_lo / s_lo, w_hi / s_hi)
        s_lo, s_hi = w_lo, w_hi
    s_ref = 0.5 * (s_lo + s_hi)
    fallback = np.zeros(ns, bool)
    if pref_as == 'median':           # --cfm-pref median: SR_pref the median, each side's sd as above, the mode moved
        from scipy.stats import norm
        a = s_lo / (s_lo + s_hi)      # the split normal's mass below its mode
        with np.errstate(invalid='ignore', divide='ignore'):
            up = s_hi * norm.ppf(0.5 + (0.5 - a) / (2.0 * (1.0 - a)))      # median - mode, the long side above
            dn = s_lo * norm.ppf(1.0 - 1.0 / (4.0 * a))                     # mode - median, the long side below
        shift = np.where(a < 0.5, up, np.where(a > 0.5, -dn, 0.0))         # median - mode
        mode_m = mode - shift
        fallback = mode_m <= 0        # a mode at or below 0: these faults keep SR_pref as the mode
        mode = np.where(fallback, mode, mode_m)
    elif pref_as != 'mode':
        raise ValueError(f'--cfm-pref {pref_as}: use mode or median')
    # the rows rescaled: coefficients average slip / sigma_ref, target mode / sigma_ref
    scale = np.ones(A.shape[0])
    scale[:ns] = np.where(np.isfinite(sig_old), sig_old / s_ref, 1.0)
    A2 = sp.csc_matrix(sp.diags(scale) @ Ar)
    d2 = np.array(d, np.float64)
    d2[:ns] = mode / s_ref
    L2, H2 = np.ones(A.shape[0]), np.ones(A.shape[0])
    L2[:ns], H2[:ns] = (s_ref / s_lo) ** 2, (s_ref / s_hi) ** 2
    tab = dict(parent=sub['parent'], pref=pref, smin=smin, smax=smax, mode=mode, s_lo=s_lo, s_hi=s_hi, s_ref=s_ref,
               sig_old=sig_old, rate_old=sub['rate'], f=f, f_in=I['f'], d_old=np.array(d[:ns], float), pref_as=pref_as,
               fallback=fallback, rounding=rounding, widen=widen, qstep=qstep, timeframe=timeframe,
               timeframe_shape=timeframe_shape if timeframe else None)
    fx_ = {p: v for p, v in rate_fixes(cfm_csv).items() if p in set(sub['parent'])}
    lines_ = report_lines(tab, nsig, cfm_csv) + ([f'   rate fixes ({RATE_FIXES}): ' + '; '.join(
        f'{p} takes {src_}\'s rate and range' for p, (src_, _) in sorted(fx_.items()))] if fx_ else [])
    return A2, d2, L2, H2, tab, lines_


def slip_pdfs(tab, timeframe, cfm_csv, n_rows):
    """--cfm-timeframe: each raw slip row's exact corrected density, for gibbs.py --slip-misfit exact (since 2026-11-23, the
    user's request): the fault's table from timeframe_sliprates.py (its CSV's _pdfs.npz: g = -2 ln p - min on a uniform grid
    in the unscaled slip rate, mm/yr, with slopes), a fault taking another's rate (rate_fixes) taking its density too, and
    the row's split normal as rebuild made it (mode, s_lo, s_hi in m/yr, the slip-rate factor in them), which fixes the map
    from the row's residual to the slip rate and the table's weight (cru_common.slip_pdf_tables). Returns (dict(key, mode,
    slo, shi per raw row, -1 / NaN off the slip rows; tables: names, y0, h, off, g, gp, E, V, f), a report line)."""
    path = os.path.splitext(timeframe)[0] + '_pdfs.npz'
    if not os.path.exists(path):
        raise ValueError(f'{path} is missing: rerun timeframe_sliprates.py (or with --pdfs-only)')
    z = np.load(path)
    names = [str(x) for x in z['names']]
    fx = rate_fixes(cfm_csv)
    parent = list(tab['parent'])
    want = [fx[p][0] if p in fx else p for p in parent]
    miss = sorted({w for w in want if w not in names})
    if miss:
        raise ValueError(f'{path}: no density for ' + ', '.join(miss[:10]))
    used = sorted(set(want))
    ix = {nm: k for k, nm in enumerate(used)}
    src = np.array([names.index(nm) for nm in used])
    ns = len(parent)
    key = np.full(n_rows, -1, np.int32)
    key[:ns] = [ix[w] for w in want]
    mode, slo, shi = (np.full(n_rows, np.nan) for _ in range(3))
    mode[:ns], slo[:ns], shi[:ns] = tab['mode'], tab['s_lo'], tab['s_hi']
    off = z['off']
    seg = [np.arange(off[k], off[k + 1]) for k in src]
    tables = dict(names=np.array(used), y0=z['y0'][src], h=z['h'][src], off=np.r_[0, np.cumsum([len(s_) for s_ in seg])],
                  g=np.concatenate([z['g'][s_] for s_ in seg]).astype(np.float64),
                  gp=np.concatenate([z['gp'][s_] for s_ in seg]).astype(np.float64),
                  E=z['E'][src], V=z['V'][src], f=np.asarray(tab['f'], float)[0] if len(tab['f']) else 1.0)
    return (dict(key=key, mode=mode, slo=slo, shi=shi, tables=tables),
            f'   exact densities (for --slip-misfit exact): {len(used)} faults\' from {os.path.basename(path)}, '
            f'{int(z["per"])} points per 16-84% width, from their {float(z["p_end"]):g} to {1 - float(z["p_end"]):g} quantiles')


def report_lines(tab, nsig, cfm_csv):
    par = tab['parent']
    first = np.unique(par, return_index=True)[1]                          # one line per parent fault
    pd_ = np.round(tab['pref'][first] - tab['rate_old'][first], 6)
    lo_w, hi_w = tab['pref'] - tab['smin'], tab['smax'] - tab['pref']
    z1 = int(np.sum(((lo_w == 0) ^ (hi_w == 0))[first])); z2 = int(np.sum(((lo_w == 0) & (hi_w == 0))[first]))
    ok = np.isfinite(tab['sig_old'])
    ratio = tab['s_ref'][ok] / tab['sig_old'][ok]
    skew = np.log10(tab['s_hi'] / tab['s_lo'])[first]
    tfn = tab.get('timeframe')
    L = ([f'== slip rates from the CFM corrected for their timeframe (Coffey et al.; {os.path.basename(tfn)}, from '
          f'timeframe_sliprates.py): {len(tab["parent"])} subsection rows of {len(first)} parent faults, each a split normal '
          f'in mm/yr scaled as a whole by the slip-rate factor {tab["f"][0]:g} (the inputs\' {tab["f_in"]:g}): '
          + (f'the split normal fitted to the corrected distribution\'s 16%, 50% and 84% points (its median and body '
             f'exactly; --cfm-timeframe-shape fit), times {tab["f"][0]:g}' if tab.get('timeframe_shape') == 'fit' else
             f'mode {tab["f"][0]:g} x the corrected distribution\'s mode, sd below {tab["f"][0]:g} x (mode - its 2.5% point) / '
             f'{nsig:g}, above {tab["f"][0]:g} x (its 97.5% point - mode) / {nsig:g} (--cfm-timeframe-shape ends)')
          + ' (no further multiplier); rows rescaled to the mean of the two sides',
          f'   the modes against the rupture set\'s SlipRate: {int(np.sum(pd_ == 0))} faults the same, {int(np.sum(pd_ != 0))} '
          f'different (median ratio {np.median(tab["pref"][first] / np.where(tab["rate_old"][first] > 0, tab["rate_old"][first], np.nan)):.3f}; '
          f'the paper centres each fault at the midpoint of its CFM bounds)'] if tfn else
         [f'== slip rates from the CFM ({os.path.basename(cfm_csv)}): {len(tab["parent"])} subsection rows of {len(first)} parent '
          f'faults, each a split normal in mm/yr, the CFM\'s scaled as a whole by the slip-rate factor {tab["f"][0]:g} (the '
          f'inputs\' {tab["f_in"]:g}): mode '
          f'{tab["f"][0]:g} x SR_pref, sd below {tab["f"][0]:g} x (SR_pref - SR_min) / {nsig:g}, above '
          f'{tab["f"][0]:g} x (SR_max - SR_pref) / {nsig:g} (SR_min and SR_max at {nsig:g} sigma); rows '
          f'rescaled to the mean of the two sides',
          f'   SR_pref against the rupture set\'s SlipRate: {int(np.sum(pd_ == 0))} faults the same, {int(np.sum(pd_ != 0))} '
          f'different (largest {np.abs(pd_).max():.3g} mm/yr)'])
    L += [
         f'   lopsided: sd above / below the mode, median {10 ** np.median(skew):.2f} (5-95% {10 ** np.percentile(skew, 5):.2f}-'
         f'{10 ** np.percentile(skew, 95):.2f}); {int(np.sum(np.abs(skew) > np.log10(1.5)))} faults beyond a factor 1.5 either way',
         f'   {z1} faults with one side of zero width (it takes the other side\'s), {z2} with none (sd = the mode)',
         f'   the new sigma_ref against the inputs\' sigma: median {np.median(ratio):.3f} (5-95% {np.percentile(ratio, 5):.3f}-'
         f'{np.percentile(ratio, 95):.3f})']
    if tab['rounding']:
        wf = tab['widen'][first]
        L.append(f'   rounding (--cfm-rounding): each fault\'s numbers known to half its finest step (from SR_pref, SR_min and '
                 f'SR_max as written; {int(np.sum(tab["qstep"][first] >= 1e-3))} faults at 1 mm/yr), each side\'s sd widened in '
                 f'quadrature: by a median factor {np.median(wf):.3f}, beyond 1.1 for {int(np.sum(wf > 1.1))} faults, largest '
                 f'{wf.max():.2f} ({par[first[int(np.argmax(wf))]]})')
    if tab['pref_as'] == 'median':
        tgt = tab['f'][first] * tab['pref'][first] * 1e-3
        mv = (tab['mode'][first] - tgt) / tab['s_ref'][first]
        fb = sorted({par[j] for j in np.flatnonzero(tab['fallback'])})
        L.append(f'   SR_pref as the median (--cfm-pref median): each split normal\'s mode moved so that its median is '
                 f'{tab["f"][0]:g} x SR_pref, by a median {np.median(np.abs(mv)):.3f} of its sigma_ref (5-95% '
                 f'{np.percentile(np.abs(mv), 5):.3f}-{np.percentile(np.abs(mv), 95):.3f}; {int(np.sum(np.abs(mv) > 0.25))} faults '
                 f'beyond a quarter); {len(fb)} faults, whose mode would fall at or below 0, keep SR_pref as the mode'
                 + (': ' + ', '.join(fb) if fb else ''))
    else:
        L.append('   SR_pref as the mode (--cfm-pref mode)')
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cfm', help='the CFM as CSV (NZ_CFM_v1_0.csv: Name, SR_pref, SR_min, SR_max)')
    ap.add_argument('ruptures', help='the OpenSHA rupture set (its ruptures/ folder, or a solution folder holding one)')
    ap.add_argument('--A', default='cru_A.txt')
    ap.add_argument('--d', default='cru_D.txt')
    ap.add_argument('--cfm-sigmas', type=float, default=NSIG_DEFAULT)
    ap.add_argument('--cfm-pref', default='mode', choices=['mode', 'median'])
    ap.add_argument('--cfm-rounding', action='store_true')
    ap.add_argument('--slip-rate-factor', type=float, default=None, help="default: the inputs' own (0.8)")
    a = ap.parse_args()
    from cru_common import find_rupture_set, load_colt_sparse, load_vector
    rd = find_rupture_set(a.ruptures)
    A, d = load_colt_sparse(a.A), load_vector(a.d)
    *_, L = rebuild(A, d, rd, a.cfm, a.cfm_sigmas, a.slip_rate_factor, a.cfm_pref, a.cfm_rounding)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
