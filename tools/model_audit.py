#!/usr/bin/env python3
"""The structural audit (2026-11-27, the user's request): odd characteristics of the model as it is built, and of its
solution against NZSHM22's, reported and flagged for judgment; it changes nothing. The checks the samplers' own
diagnostics (checkup.py: convergence, tension, drift) do not make: whether each piece of the problem is what it is meant
to be (the summed slip rates' strip at the SW end crossing only the tip of Caswell High 1, 2026-11-27, was in checkup's
tension list but nothing asked whether it belonged in the model).

    python tools/model_audit.py RUN_DIR [--out FILE]     # RUN_DIR: a run's folder (cru_clean.npz, workflow_config.json)

The structure (from the cleaned problem and the rupture set, before any sampling):
  S1  cleaning: the faults the CSEP region leaves out, those kept for their rupture links, those near its threshold
      (a best subsection 25-75% inside), and the faults with no rupture at or above MMIN (their rows empty);
  S2  the summed slip rates' strips (with SLIP_SUM): faults per strip, coverage in crossings, each strip's sigma
      against the median; few faults, slivers, overcounting and near-zero sigmas flagged; negative projections listed;
  S3  parallel strands: rupture-linked faults whose traces run side by side (most of the shorter one within 5 km of
      the other, strikes within 25 degrees), and the ruptures through both (doubling back across a stepover);
  S4  the rupture set's crowding: per 0.1 magnitude bin from M7.5, ruptures, distinct fault combinations and ruptures
      per combination (under spike-and-slab, a bin's rupture count acts as prior weight);
  S5  the slip-rate targets against NZSHM22's (the rupture set's SlipRate times SLIP_RATE_FACTOR), by fault.
The solution (the run's posterior mean rates, spikeslab/rates.csv, against the reference solutions the run lists):
  P1  rate concentration: ruptures above 1e-12 per year, and how many carry 50% and 90% of the rate;
  P2  connections (fault pairs adjacent in a rupture): the rate through each, how many are used, and the largest
      differences from NZSHM22 either way;
  P3  each fault's participation rate, M >= 6.8 and M >= 7.8: the largest differences;
  P4  each fault's cumulant magnitude (the magnitude below which half its moment rate is released): the largest
      differences, the side faults dragged into large ruptures and the faults whose own events were crowded out;
  P5  each fault's b-value from its participation (log10 N(>=6.8)/N(>=7.5) / 0.7): the largest differences;
  P6  where the rate sits against where the ruptures are: count share and rate share by number of faults, length and
      cumulative rake change, at M >= 7.8;
  P7  for the faults flagged in P3-P5, their co-rupture partners by rate, the run's and NZSHM22's.
The misfits' patterns (2026-11-27, the user's aim: misfits set only by the data and by what cannot be fitted, not by the
rupture set's combinatorics), from the fit tables the notebook writes (fig_slip_map.txt, fig_paleo_map.txt) and the rates:
  M1  slip rates: how far the posterior's misfit, ln(posterior / target), follows the prior's own profile (every
      rupture its equal share R_b / n_b of its bin's target: the combinatorial edge-against-middle pull, Field et al.
      2021), as a correlation (0 if the misfit owes nothing to it); how alike neighbouring subsections' misfits are
      along each fault (lag-1 correlation; the share of neighbours on the same side, 50% if random); the Alpine
      Fault's sections in order;
  M2  the MFD: each bin's posterior mean total against the curve it is scored against (the G-R through the model's own
      b and N5 under MFD_GR's summary; the targets otherwise), in log; the lag-1 correlation of those departures and
      the longest run on one side (a "snake": long runs, correlation near 1);
  M3  paleo sites: the share of site pairs within 50 km whose z have the same sign (50% if random), and the
      correlation of their z.
Last, one "patterns:" line with these numbers (also spikeslab/model_audit_patterns.json), for comparing runs.
Written to RUN_DIR/spikeslab/model_audit.txt (or --out), and printed.
"""
import argparse
import json
import os
import sys

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cru_common import load_problem, load_rates          # noqa: E402

R_E = 6371.0


def _trace(f):
    g = f['geometry']
    c = np.asarray(g['coordinates'] if g['type'] == 'LineString' else [q for l in g['coordinates'] for q in l], float)
    return c[:, :2]


def _xyz(ll):
    lo, la = np.radians(ll[:, 0]), np.radians(ll[:, 1])
    return R_E * np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def _ref_label(rates_csv):
    d = os.path.dirname(os.path.dirname(rates_csv))
    for root, _, files in os.walk(d):
        if 'regional_inversion_target_mfds.json' in files:
            try:
                j = json.load(open(os.path.join(root, 'regional_inversion_target_mfds.json')))
                return f"NZSHM22 x{float(j['sansTVZ']['uncertaintyScalar']):g}"
            except (KeyError, ValueError, TypeError):
                break
    return os.path.basename(d)[-12:]


class Audit:
    def __init__(self, run, out=None):
        self.run = os.path.abspath(run)
        self.cfg = json.load(open(os.path.join(self.run, 'workflow_config.json')))
        self.rd = self.cfg['rupture_dir']
        self.P = load_problem(os.path.join(self.run, 'cru_clean.npz'))
        self.lines = []
        self.out = out or os.path.join(self.run, 'spikeslab', 'model_audit.txt')
        F = json.load(open(os.path.join(self.rd, 'fault_sections.geojson')))['features']
        self.F = F
        self.parent = np.array([f['properties']['ParentName'] for f in F])
        self.up, self.pi = np.unique(self.parent, return_inverse=True)
        from make_solution import read_rupture_set
        _, ptr, idx = read_rupture_set(self.rd)
        self.ptr, self.idx = np.asarray(ptr), np.asarray(idx)
        self.nr = len(self.ptr) - 1
        self.rup = np.repeat(np.arange(self.nr), np.diff(self.ptr))
        pr = np.loadtxt(os.path.join(self.rd, 'properties.csv'), delimiter=',', skiprows=1)
        self.mag, self.rake_r, self.len_km = pr[:, 1], pr[:, 2], pr[:, 4] / 1e3
        self.slip = np.loadtxt(os.path.join(self.rd, 'average_slips.csv'), delimiter=',', skiprows=1)[:, 1]
        self.area = np.zeros(len(F))
        for i, f in enumerate(F):
            p = f['properties']
            L = np.linalg.norm(np.diff(_xyz(_trace(f)), axis=0), axis=1).sum()
            self.area[i] = L * (p['LowDepth'] - p['UpDepth']) / np.sin(np.radians(p['DipDeg'])) * (1 - p['AseismicSlipFactor'])
        nP = len(self.up)
        self.Mpar = sp.csr_matrix((np.ones(len(self.idx)), (self.rup, self.pi[self.idx])), shape=(self.nr, nP))
        self.Mpar.data[:] = 1.0                       # ruptures x faults: 1 where the rupture has a subsection on the fault
        self.Apar = sp.csr_matrix((self.area[self.idx], (self.rup, self.pi[self.idx])), shape=(self.nr, nP))   # its area there
        self.npar = np.diff(self.Mpar.indptr)
        # the rates: the run's posterior mean, then the references
        self.rates = {'this run': load_rates(os.path.join(self.run, 'spikeslab', 'rates.csv'))}
        for f in self.cfg.get('references') or []:
            if os.path.exists(f):
                self.rates[_ref_label(f)] = load_rates(f)
        for k, v in list(self.rates.items()):
            if len(v) != self.nr:
                self.say(f'(left out {k}: {len(v)} rates for {self.nr} ruptures)')
                del self.rates[k]
        self.refs = [k for k in self.rates if k != 'this run']
        self.flagged = []
        self.gone = np.zeros(len(self.up), bool)        # the faults cleaning left out (CSEP region): not compared in P3-P5
        if self.cfg.get('csep_region'):
            from csep_region import outside
            self.gone[np.unique(self.pi[outside(self.rd)['sec']])] = True

    def say(self, s=''):
        print(s)
        self.lines.append(s)

    # ------------------------------------------------------------------------------------------------ structure
    def s1_cleaning(self):
        self.say('S1  CLEANING: what the filters leave out, and what sits near their thresholds')
        if self.cfg.get('csep_region'):
            from csep_region import outside, INSIDE_FRAC
            o = outside(self.rd)
            self.say(f'   CSEP region: {len(o["parents"])} faults left out ({int(o["sec"].sum())} subsections, {int(o["rup"].sum()):,} '
                     'ruptures): ' + ', '.join(f'{a} ({b})' for a, b in o['parents']))
            self.say('   kept though no subsection is inside, for their rupture links: ' + ', '.join(a for a, _ in o['linked']))
            frac = self._inside_fraction()
            near = []
            for k, u in enumerate(self.up):
                best = frac[self.pi == k].max()
                if 0.25 <= best <= 0.75 and not u.startswith('Alpine'):
                    near.append((u, best))
            self.say(f'   near the threshold (a best subsection {100 * 0.25:.0f}-{100 * 0.75:.0f}% inside; {INSIDE_FRAC:.0%} decides): '
                     + (', '.join(f'{u} {b:.0%}' for u, b in sorted(near, key=lambda t: t[1])) or 'none'))
        mmin = float(self.cfg.get('mmin') or 6.8)
        big = self.mag >= mmin
        n_big = np.asarray(self.Mpar[big].sum(0)).ravel()
        empty = [u for k, u in enumerate(self.up) if n_big[k] == 0]
        self.say(f'   faults with no rupture at or above M{mmin:g} (their slip-rate rows empty): ' + (', '.join(empty) or 'none'))
        self.say()

    def _inside_fraction(self):
        from csep_region import region
        from shapely.affinity import scale
        from shapely.geometry import LineString
        reg = region()
        out = np.zeros(len(self.F))
        for i, f in enumerate(self.F):
            tr = _trace(f)
            if len(tr) < 2:
                continue
            kx = np.cos(np.radians(tr[:, 1].mean()))
            L = LineString(tr * [kx, 1.0])
            out[i] = L.intersection(scale(reg, xfact=kx, yfact=1.0, origin=(0, 0))).length / max(L.length, 1e-12)
        return out

    def s2_strips(self):
        if not self.cfg.get('slip_sum'):
            return
        from plate_rate import slip_sum_rows
        w = self.cfg.get('slip_sum_weights', 'extent')
        cs = self.cfg.get('cross_sections') or 'all'
        info = slip_sum_rows(self.rd, self.P, cs, self.cfg.get('slip_block', 'S'), l0_km=float(self.cfg.get('slip_sum_l0', 8.5)),
                             weights=w)[2]
        W, sec, k = info['W'], np.asarray(info['sec']), np.asarray(info['k'])
        par = self.parent[sec]
        nf = np.array([len(set(par[W[q] > 0])) for q in range(W.shape[0])])
        cov = W.sum(1)
        sg = np.asarray(info['sigma'])
        med = np.median(sg)
        self.say(f'S2  SUMMED SLIP RATES\' STRIPS ({cs}, weights {w}): {len(k)} strips; faults per strip median {np.median(nf):.0f} '
                 f'(min {nf.min()}); coverage in crossings median {np.median(cov):.2f}; sigma median {med:.2f} mm/yr')
        flags = [(q, why) for q in range(len(k)) for why in (
            ['1 fault'] * int(nf[q] < 2) + ['under half a crossing'] * int(cov[q] < 0.5)
            + ['sigma under a tenth of the median'] * int(sg[q] < 0.1 * med))]
        for q, why in flags:
            mem = sorted(set(par[W[q] > 0]))
            self.say(f'   strip {k[q]:+4d}: {why}; {nf[q]} faults, {cov[q]:.2f} crossings, target {info["target"][q]:.2f} +- {sg[q]:.3f}: '
                     + ', '.join(mem[:6]) + (' ...' if len(mem) > 6 else ''))
        if not flags:
            self.say('   no strip with one fault, under half a crossing or a tiny sigma')
        two = [q for q in range(len(k)) if nf[q] == 2]
        if two:
            self.say(f'   {len(two)} strips with two faults (the sum mostly the larger one\'s rate again): '
                     + ', '.join(f'{k[q]:+d} ({" + ".join(sorted(set(par[W[q] > 0])))})' for q in two[:6]) + (' ...' if len(two) > 6 else ''))
        uq, inv = np.unique(par, return_inverse=True)       # each fault's crossings per strip: above 1.25, it crosses twice
        Fc = np.zeros((W.shape[0], len(uq)))
        np.add.at(Fc.T, inv, W.T)
        over = [(uq[j], float(Fc[:, j].max()), int(k[np.argmax(Fc[:, j])])) for j in range(len(uq)) if Fc[:, j].max() > 1.25]
        self.say(f'   faults crossing a strip more than 1.25 times (bending back along it, or counted twice): '
                 + (', '.join(f'{u} {c:.2f} (strip {q:+d})' for u, c, q in sorted(over, key=lambda t: -t[1])[:12]) or 'none'))
        neg = sorted(set(par[np.asarray(info['proj']) < 0]))
        self.say(f'   faults slipping against the plate motion in the strips (c < 0, counted negatively): {len(neg)}: '
                 + ', '.join(neg[:15]) + (' ...' if len(neg) > 15 else ''))
        self.say()

    def s3_parallel(self):
        from scipy.spatial import cKDTree
        pairs = self._connections()[0]
        pts, az = {}, {}
        for k in range(len(self.up)):
            subs = np.flatnonzero(self.pi == k)
            if not len(subs):
                continue
            P_ = _xyz(np.vstack([_trace(self.F[i]) for i in subs]))
            seg = [P_[j] + np.linspace(0, 1, max(2, int(np.ceil(np.linalg.norm(P_[j + 1] - P_[j]))) + 1))[:, None] * (P_[j + 1] - P_[j])
                   for j in range(len(P_) - 1)] or [P_]
            pts[k] = np.vstack(seg)
            ll = np.vstack([_trace(self.F[i]) for i in subs])
            d = (ll[-1] - ll[0]) * [np.cos(np.radians(ll[:, 1].mean())), 1.0]
            az[k] = np.degrees(np.arctan2(d[0], d[1])) % 180.0
        rows = []
        for a, b in pairs:
            if a not in pts or b not in pts:
                continue
            s, l_ = (a, b) if len(pts[a]) <= len(pts[b]) else (b, a)
            Ps = pts[s]
            cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Ps, axis=0), axis=1))]
            if cum[-1] < 10.0:                           # the shorter at least 10 km (not a junction's short connector)
                continue
            inner = Ps[(cum > 2.5) & (cum < cum[-1] - 2.5)]   # its interior: away from the ends where faults join
            dd = cKDTree(pts[l_]).query(inner)[0]
            frac = float(np.mean(dd < 5.0))
            off = float(np.median(dd[dd < 5.0])) if (dd < 5.0).any() else np.nan
            dz = abs(az[a] - az[b]) % 180.0
            dz = min(dz, 180.0 - dz)
            if frac >= 0.5 and dz <= 25.0:
                both = np.flatnonzero((np.asarray(self.Mpar[:, a].todense()).ravel() > 0) & (np.asarray(self.Mpar[:, b].todense()).ravel() > 0))
                rows.append((self.up[a], self.up[b], frac, dz, off, len(both), {n: float(v[both].sum()) for n, v in self.rates.items()}))
        self.say(f'S3  PARALLEL STRANDS: rupture-linked faults side by side ({len(rows)} pairs: the shorter at least 10 km, its interior '
                 'at least half within 5 km of the other, strikes within 25 deg); ruptures through both put their slip on both strands '
                 '(doubling back across a stepover; an offset under 0.5 km: overlapping traces)')
        for a, b, frac, dz, off, n, r in sorted(rows, key=lambda t: -t[6]['this run'])[:15]:
            self.say(f'   {a} | {b}: {frac:.0%} within 5 km, offset {off:.1f} km, strikes {dz:.0f} deg apart; {n:,} ruptures through both, '
                     'rate ' + ', '.join(f'{k} {v:.1e}' for k, v in r.items()))
        self.say()

    def s4_crowding(self):
        self.say('S4  THE RUPTURE SET\'S CROWDING (from M7.5; under spike-and-slab a bin\'s rupture count acts as prior weight)')
        keys = {}
        for lo in np.arange(7.5, 8.65, 0.1):
            sel = np.flatnonzero((self.mag >= lo) & (self.mag < lo + 0.1))
            if not len(sel):
                continue
            combos = {tuple(self.Mpar.indices[self.Mpar.indptr[r]:self.Mpar.indptr[r + 1]]) for r in sel}
            keys[round(lo, 1)] = (len(sel), len(combos))
        top = max(v[0] for v in keys.values())
        for lo, (n, c) in keys.items():
            self.say(f'   M{lo:.1f}-{lo + 0.1:.1f}: {n:8,d} ruptures, {c:6,d} fault combinations, {n / max(c, 1):5.1f} per combination'
                     + ('   <- the most crowded bin' if n == top else ''))
        self.say()

    def s5_targets(self):
        import pandas as pd
        f = os.path.join(self.run, 'spikeslab', 'fig_slip_map.txt')
        if not os.path.exists(f):
            return
        t = pd.read_csv(f, skiprows=1)
        fac = float(self.cfg.get('slip_rate_factor') or 1.0)
        nz = np.array([self.F[i]['properties']['SlipRate'] for i in t.subsection]) * fac
        t['nz'] = nz
        g = t.groupby('parent').agg(ours=('target', 'mean'), nz=('nz', 'mean'))
        g = g[(g.ours > 0.5) | (g.nz > 0.5)]
        g['r'] = np.log10(np.maximum(g.ours, 1e-3) / np.maximum(g.nz, 1e-3))
        self.say(f'S5  SLIP-RATE TARGETS against NZSHM22\'s (the rupture set\'s SlipRate x {fac:g}), faults above 0.5 mm/yr: '
                 f'ratio median {10 ** g.r.median():.2f}, 5-95% {10 ** g.r.quantile(.05):.2f}-{10 ** g.r.quantile(.95):.2f}; the largest:')
        for p, r in g.reindex(g.r.abs().sort_values(ascending=False).index)[:10].iterrows():
            self.say(f'   {p[:38]:38s} ours {r.ours:6.2f}  NZSHM22 {r.nz:6.2f} mm/yr  (x{10 ** r.r:.2f})')
        self.say()

    # ------------------------------------------------------------------------------------------------ solution
    def _connections(self):
        if not hasattr(self, '_conn'):
            c0, c1 = self.idx[:-1], self.idx[1:]
            J = (self.rup[:-1] == self.rup[1:]) & (self.pi[c0] != self.pi[c1])
            a, b = np.minimum(self.pi[c0[J]], self.pi[c1[J]]), np.maximum(self.pi[c0[J]], self.pi[c1[J]])
            key = a.astype(np.int64) * len(self.up) + b
            uk, inv = np.unique(key, return_inverse=True)
            C = sp.csr_matrix((np.ones(len(inv)), (self.rup[:-1][J], inv)), shape=(self.nr, len(uk)))
            C.data[:] = 1.0
            self._conn = ([(int(k // len(self.up)), int(k % len(self.up))) for k in uk], C)
        return self._conn

    def p1_concentration(self):
        self.say('P1  RATE CONCENTRATION')
        for n, v in self.rates.items():
            s = np.sort(v)[::-1]
            c = np.cumsum(s) / s.sum()
            self.say(f'   {n:14s} total {v.sum():.4f}/yr; ruptures above 0 {int(np.sum(v > 0)):7,d}, above 1e-12 {int(np.sum(v > 1e-12)):7,d}, '
                     f'above 1e-7 {int(np.sum(v > 1e-7)):6,d}; 50% of the rate on '
                     f'{int(np.searchsorted(c, 0.5)) + 1:6,d}, 90% on {int(np.searchsorted(c, 0.9)) + 1:7,d}')
        f = os.path.join(self.run, 'spikeslab', 'main_rep0.npz')
        if os.path.exists(f):
            with np.load(f) as z:
                if 'n_on' in z.files:
                    nb = int(z['burn']) // int(z['thin'])
                    self.say(f'   this run, per draw: {z["n_on"][:, nb:].mean():,.0f} ruptures on (its mean above spreads over every draw)')
        self.say()

    def p2_connections(self):
        pairs, C = self._connections()
        R = {n: C.T @ v for n, v in self.rates.items()}
        self.say(f'P2  CONNECTIONS: {len(pairs)} fault pairs adjacent in some rupture; used (rate above 1e-6/yr): '
                 + ', '.join(f'{n} {int(np.sum(r > 1e-6))}' for n, r in R.items()) + '; nearly off (below 1e-10): '
                 + ', '.join(f'{n} {int(np.sum(r < 1e-10))}' for n, r in R.items()))
        if not self.refs:
            self.say()
            return
        ours = R['this run']
        lr = self._vs_both(R)
        nm = lambda q: f'{self.up[pairs[q][0]]} - {self.up[pairs[q][1]]}'
        self.say('   used more by this run than by both NZSHM22 solutions (ratio to the closer, rates floored at 1e-7):')
        for q in [q for q in np.argsort(-lr) if lr[q] > 0][:8]:
            self.say(f'      {nm(q)[:70]:70s} {ours[q]:.1e} vs ' + ', '.join(f'{R[k][q]:.1e}' for k in self.refs) + f'  (x{10 ** lr[q]:.0f})')
        self.say('   used less by this run than by both:')
        for q in [q for q in np.argsort(lr) if lr[q] < 0][:8]:
            self.say(f'      {nm(q)[:70]:70s} {ours[q]:.1e} vs ' + ', '.join(f'{R[k][q]:.1e}' for k in self.refs))
        self.say()

    def _vs_both(self, X, floor=1e-7, log=True):
        """Each entry's difference from every reference (log10 ratio above the floor, or plain), and the one it is ranked by:
        the smallest in size, where all have the same sign (0 otherwise): different from NZSHM22 whichever solution."""
        if log:
            d = np.array([np.log10(np.maximum(X['this run'], floor) / np.maximum(X[r], floor)) for r in self.refs])
        else:
            d = np.array([X['this run'] - X[r] for r in self.refs])
        d = np.nan_to_num(d)
        same = (np.sign(d) == np.sign(d[0])).all(0)
        out = np.where(same, np.abs(d).min(0) * np.sign(d[0]), 0.0)
        if len(out) == len(self.up):                    # a fault-level comparison: the faults cleaning left out not ranked
            out = np.where(self.gone, 0.0, out)
        return out

    def _participation(self, v, m0):
        return self.Mpar.T @ (v * (self.mag >= m0))

    def p3_participation(self):
        if not self.refs:
            return
        for m0 in (6.8, 7.8):
            P = {n: self._participation(v, m0) for n, v in self.rates.items()}
            ours = P['this run']
            lr = self._vs_both(P)
            self.say(f'P3  FAULT PARTICIPATION, M >= {m0:g} (per year): the largest differences from both NZSHM22 solutions '
                     '(the ratio to the closer; rates floored at 1e-7)')
            for k in np.argsort(-np.abs(lr))[:10]:
                self.say(f'   {self.up[k][:38]:38s} {ours[k]:.2e} vs ' + ', '.join(f'{P[r][k]:.2e}' for r in self.refs) + f'  (x{10 ** lr[k]:.2f})')
                self.flagged.append(k)
        self.say()

    def p4_cumulant(self):
        if not self.refs:
            return
        Mc = {}
        for n, v in self.rates.items():
            Mo = sp.csc_matrix(sp.diags(v * self.slip) @ self.Apar)
            out = np.full(len(self.up), np.nan)
            for k in range(len(self.up)):
                r = Mo.indices[Mo.indptr[k]:Mo.indptr[k + 1]]
                w = Mo.data[Mo.indptr[k]:Mo.indptr[k + 1]]
                if w.sum() <= 0:
                    continue
                o = np.argsort(self.mag[r])
                c = np.cumsum(w[o]) / w.sum()
                out[k] = self.mag[r][o][np.searchsorted(c, 0.5)]
            Mc[n] = out
        d = self._vs_both(Mc, log=False)
        self.say('P4  CUMULANT MAGNITUDE (half the fault\'s moment rate released below it): differences from both NZSHM22 solutions '
                 f'of 0.4 or more: {int(np.sum(np.abs(d) >= 0.4))} faults; the largest:')
        for k in np.argsort(-np.nan_to_num(np.abs(d)))[:12]:
            self.say(f'   {self.up[k][:38]:38s} M{Mc["this run"][k]:.2f} vs ' + ', '.join(f'M{Mc[r][k]:.2f}' for r in self.refs))
            self.flagged.append(k)
        self.say()

    def p5_bvalues(self):
        if not self.refs:
            return
        B = {}
        for n, v in self.rates.items():
            a, b = self._participation(v, 6.8), self._participation(v, 7.5)
            with np.errstate(divide='ignore', invalid='ignore'):
                B[n] = np.where((a > 1e-6) & (b > 1e-7), np.log10(a / b) / 0.7, np.nan)
        d = self._vs_both({n: np.nan_to_num(v, nan=np.nan) for n, v in B.items()}, log=False)
        d = np.where(np.isfinite(np.array([B[n] for n in B])).all(0), d, 0.0)
        self.say(f'P5  FAULT b-VALUES from participation (log10 N(>=6.8)/N(>=7.5) / 0.7, where N(>=6.8) > 1e-6 and N(>=7.5) > 1e-7): '
                 f'this run median {np.nanmedian(B["this run"]):.2f}, ' + ', '.join(f'{r} {np.nanmedian(B[r]):.2f}' for r in self.refs)
                 + '; the largest differences from both:')
        for k in np.argsort(-np.nan_to_num(np.abs(d)))[:10]:
            self.say(f'   {self.up[k][:38]:38s} b {B["this run"][k]:.2f} vs ' + ', '.join(f'{B[r][k]:.2f}' for r in self.refs))
            self.flagged.append(k)
        self.say()

    def p6_shares(self):
        big = self.mag >= 7.8
        first = self.Mpar.indptr[:-1]
        rk = np.array([self.F[i]['properties']['Rake'] for i in range(len(self.F))], float)
        c0, c1 = self.idx[:-1], self.idx[1:]
        J = (self.rup[:-1] == self.rup[1:]) & (self.pi[c0] != self.pi[c1])
        dr = np.abs((rk[c1[J]] - rk[c0[J]] + 180.0) % 360.0 - 180.0)
        crake = np.bincount(self.rup[:-1][J], weights=dr, minlength=self.nr)
        feats = {'faults': (self.npar, [1, 2, 3, 5, 9, 17, 10 ** 6], ['1', '2', '3-4', '5-8', '9-16', '17+']),
                 'length km': (self.len_km, [0, 100, 200, 400, 600, 800, 10 ** 6], ['<100', '100-200', '200-400', '400-600', '600-800', '800+']),
                 'rake change': (crake, [0, 30, 90, 180, 360, 10 ** 6], ['<30', '30-90', '90-180', '180-360', '360+'])}
        self.say('P6  WHERE THE RATE SITS against where the ruptures are, M >= 7.8: share of ruptures (count) and of rate')
        for nm, (x, edges, labs) in feats.items():
            h_c = np.histogram(x[big], edges)[0] / big.sum()
            row = f'   {nm:12s} ' + '  '.join(f'{l_}: {c:4.0%}' for l_, c in zip(labs, h_c)) + '   (count)'
            self.say(row)
            for n, v in self.rates.items():
                h_r = np.histogram(x[big], edges, weights=v[big])[0] / max(v[big].sum(), 1e-300)
                self.say(f'   {"":12s} ' + '  '.join(f'{l_}: {c:4.0%}' for l_, c in zip(labs, h_r)) + f'   ({n})')
        self.say()

    def p7_partners(self):
        if not self.flagged:
            return
        seen, ks = set(), []
        for k in self.flagged:
            if k not in seen:
                seen.add(k)
                ks.append(k)
        ks = ks[:8]
        self.say('P7  CO-RUPTURE PARTNERS of the faults flagged above (rate of the ruptures shared, per year)')
        for k in ks:
            col = np.asarray(self.Mpar[:, k].todense()).ravel() > 0
            parts = {n: (self.Mpar[col].T @ v[col]) for n, v in self.rates.items()}
            own = {n: float(v[col & (self.npar == 1)].sum()) for n, v in self.rates.items()}
            top = [j for j in np.argsort(-parts['this run']) if j != k and parts['this run'][j] > 0][:5]
            self.say(f'   {self.up[k]}: alone ' + ', '.join(f'{n} {v_:.1e}' for n, v_ in own.items()))
            for j in top:
                self.say(f'      with {self.up[j][:36]:36s} ' + ', '.join(f'{n} {parts[n][j]:.1e}' for n in self.rates))
        self.say()

    # ------------------------------------------------------------------------------------------- misfit patterns
    def _prior_profile(self, sub):
        """The prior's slip-rate profile at subsections sub: every kept rupture its equal share of its bin's target."""
        from cru_common import magnitude_bins
        rows, Rb, orig, lo = magnitude_bins(self.P)
        kc = np.asarray(self.P['keep_cols'])
        jb = np.floor((self.mag[kc] - lo[0]) / 0.1 + 1e-9).astype(int)
        ok = (jb >= 0) & (jb < len(Rb))
        nb = np.bincount(jb[ok], minlength=len(Rb)).astype(float)
        rate = np.zeros(self.nr)
        rate[kc[ok]] = np.asarray(Rb)[jb[ok]] / np.maximum(nb[jb[ok]], 1.0)
        imp = np.bincount(self.idx, weights=(rate * self.slip * 1e3)[self.rup], minlength=len(self.F))
        return imp[sub]

    @staticmethod
    def _lag1(groups, v):
        """Lag-1 correlation of v between consecutive entries sharing a group, and the share of those pairs on the
        same side of 0."""
        a_, b_ = [], []
        for g_ in np.unique(groups):
            x = v[groups == g_]
            a_.extend(x[:-1])
            b_.extend(x[1:])
        a_, b_ = np.array(a_), np.array(b_)
        if len(a_) < 3:
            return np.nan, np.nan, len(a_)
        return float(np.corrcoef(a_, b_)[0, 1]), float(np.mean(np.sign(a_) == np.sign(b_))), len(a_)

    def m1_slip(self):
        import pandas as pd
        self.say('M1  slip-rate misfit patterns (fig_slip_map.txt: posterior mean against target, mm/yr)')
        t = pd.read_csv(os.path.join(self.run, 'spikeslab', 'fig_slip_map.txt'), skiprows=1).sort_values('subsection')
        sub, tg, pm = t.subsection.values.astype(int), t.target.values, t.posterior_mean.values
        ok = tg > 0.3
        lr = np.log(np.maximum(pm, 1e-9) / np.maximum(tg, 1e-9))
        imp = self._prior_profile(sub)
        imp = imp * tg[ok].sum() / max(imp[ok].sum(), 1e-300)
        lp = np.log(np.maximum(imp, 1e-9) / np.maximum(tg, 1e-9))
        r_pb = float(np.corrcoef(lp[ok], lr[ok])[0, 1])
        self.say(f'   the prior\'s own profile (each rupture its equal share of its bin) against the targets, ln ratio: rms '
                 f'{np.sqrt(np.mean(lp[ok] ** 2)):.2f}; its correlation with the posterior\'s ln(mean / target): {r_pb:+.2f} '
                 f'over the {ok.sum()} subsections with targets above 0.3 mm/yr (0 if the misfit owes nothing to the '
                 'combinatorics)' + ('   <-- FLAG' if r_pb > 0.3 else ''))
        if r_pb > 0.3:
            self.flagged.append('M1 prior-profile correlation')
        r1, same, npair = self._lag1(t.parent.values[ok], lr[ok])
        self.say(f'   along each fault: neighbouring subsections\' ln(mean / target), lag-1 correlation {r1:+.2f}, on the same '
                 f'side {100 * same:.0f}% ({npair} pairs; 50% if random); rms {np.sqrt(np.mean(lr[ok] ** 2)):.2f}')
        alp = [p_ for p_ in pd.unique(t.parent) if str(p_).startswith('Alpine')]
        if alp:
            lon_ = np.array([_trace(self.F[int(i_)])[:, 0].mean() for i_ in t.subsection.values])
            g_ = t.assign(lon=lon_)[t.parent.isin(alp)].groupby('parent', sort=False).agg(
                tg=('target', 'mean'), pm=('posterior_mean', 'mean'), lon=('lon', 'mean')).sort_values('lon')
            self.say('   the Alpine Fault, posterior over target by section, SW to NE: '
                     + ', '.join(f'{n_.replace("Alpine: ", "")} {r_.pm / r_.tg:.2f}' for n_, r_ in g_.iterrows()))
        self.patterns = dict(getattr(self, 'patterns', {}), slip_prior_r=r_pb, slip_lag1=r1, slip_same=same,
                             slip_rms=float(np.sqrt(np.mean(lr[ok] ** 2))))
        self.say()

    def m2_mfd(self):
        from cru_common import magnitude_bins
        self.say('M2  MFD misfit pattern (posterior mean totals by bin)')
        rows, Rb, orig, lo = magnitude_bins(self.P)
        Rb, lo = np.asarray(Rb, float), np.asarray(lo, float)
        r = np.asarray(self.rates['this run'])
        jb = np.floor((self.mag - lo[0]) / 0.1 + 1e-9).astype(int)
        okb = (jb >= 0) & (jb < len(Rb))
        y = np.bincount(jb[okb], weights=r[okb], minlength=len(Rb))
        if self.cfg.get('mfd_gr') and self.cfg.get('mfd_gr_tau') == 'summary':   # the G-R through the model's own b, level
            from cru_common import mfd_summary, mfd_summary_bn
            S = mfd_summary(self.P)
            T = S['C'] @ y
            b_, n5_ = mfd_summary_bn(S, T)
            sh = np.nan_to_num(np.asarray(self.P['mfd_gr_shape'], float)[S['rows']], nan=-np.inf)
            curve = Rb * np.exp(np.array([np.interp(b_, S['bgrid'], r_) for r_ in sh]))
            curve *= T[0] / curve.sum()
            what = f'the G-R through the model\'s own b {b_:.3f} and N(M>=5) {n5_:.2f} (MFD_GR\'s summary)'
        else:
            curve, what = Rb, 'the bins\' targets'
        d = np.log(np.maximum(y, 1e-300) / curve)
        sg = np.sign(d)
        run_, best_ = 1, 1
        for i in range(1, len(sg)):
            run_ = run_ + 1 if sg[i] == sg[i - 1] else 1
            best_ = max(best_, run_)
        r1 = float(np.corrcoef(d[:-1], d[1:])[0, 1]) if len(d) > 3 else np.nan
        snake = r1 > 0.6 and best_ >= len(d) // 3
        self.say(f'   against {what}: ln(total / curve) by bin from M{lo[0]:.1f}: ' + ' '.join(f'{v:+.2f}' for v in d))
        self.say(f'   lag-1 correlation {r1:+.2f}; longest run on one side {best_} of {len(d)} bins; rms '
                 f'{np.sqrt(np.mean(d ** 2)):.2f}' + ('   <-- FLAG (a snake)' if snake else ''))
        if snake:
            self.flagged.append('M2 MFD snake')
        self.patterns = dict(getattr(self, 'patterns', {}), mfd_lag1=r1, mfd_run=best_, mfd_rms=float(np.sqrt(np.mean(d ** 2))))
        self.say()

    def m3_paleo(self):
        import pandas as pd
        self.say('M3  paleo misfit pattern (fig_paleo_map.txt: z where the rate sits in each site\'s density)')
        t = pd.read_csv(os.path.join(self.run, 'spikeslab', 'fig_paleo_map.txt'), skiprows=1)
        xyz = _xyz(np.c_[t.lon.values, t.lat.values])
        D = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
        i, j = np.nonzero(np.triu(D < 50.0, 1))
        z = t.z.values
        same = float(np.mean(np.sign(z[i]) == np.sign(z[j]))) if len(i) else np.nan
        rz = float(np.corrcoef(z[i], z[j])[0, 1]) if len(i) > 3 else np.nan
        self.say(f'   {len(i)} site pairs within 50 km: same sign {100 * same:.0f}% (50% if random), correlation of z {rz:+.2f}; '
                 f'rms z {np.sqrt(np.mean(z ** 2)):.2f} over {len(z)} sites')
        self.patterns = dict(getattr(self, 'patterns', {}), paleo_same=same, paleo_r=rz)
        self.say()

    def run_all(self):
        self.say(f'model audit of {self.run}')
        self.say(f'rupture set {self.rd}: {self.nr:,} ruptures, {len(self.F):,} subsections, {len(self.up)} faults; rates: '
                 + ', '.join(self.rates))
        self.say()
        for f in (self.s1_cleaning, self.s2_strips, self.s3_parallel, self.s4_crowding, self.s5_targets,
                  self.p1_concentration, self.p2_connections, self.p3_participation, self.p4_cumulant, self.p5_bvalues,
                  self.p6_shares, self.p7_partners, self.m1_slip, self.m2_mfd, self.m3_paleo):
            try:
                f()
            except Exception as e:                       # one check failing does not stop the others
                self.say(f'   ({f.__name__} failed: {type(e).__name__}: {e})')
                self.say()
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        if getattr(self, 'patterns', None):            # one line for comparing runs, and model_audit_patterns.json
            pt = self.patterns
            self.say('patterns: ' + ', '.join(f'{k} {v:+.3f}' if isinstance(v, float) else f'{k} {v}' for k, v in pt.items()))
            json.dump(pt, open(os.path.join(os.path.dirname(self.out), 'model_audit_patterns.json'), 'w'), indent=1)
        open(self.out, 'w').write('\n'.join(self.lines) + '\n')
        print(f'wrote {self.out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    Audit(a.run, a.out).run_all()
