"""Choose ranks by measurement. The PVLDB entry points are decide and replay.

Run paper_eval.py to reproduce the manuscript, including held-out tests.
The optional standalone CLI also runs older interpolation and bracket checks.
For these stress tests only, some arms use a cross-corpus residual adjustment.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sb_acceptance import EPS                                          # noqa: E402
from sb_common import OUT                                              # noqa: E402
from sb_lodo_true import curve, load_cells, rank_for                   # noqa: E402

PRIOR = (0.04, 0.12)
B_S = (0.1, 20.0)
B_R0 = (1e-4, 1e6)


def log(m):
    print(m, flush=True)


def coefficients(rho, delta):
    """Slope and intercept of logit(loss) against log(deleted energy)."""
    y = np.clip(np.asarray(delta, float), 1e-4, 1 - 1e-4)
    x = np.log(np.maximum(rho, 1e-9))
    z = np.log(y / (1 - y))
    if x[0] == x[1]:
        raise ValueError('two distinct probe coordinates required')
    slope = (z[1] - z[0]) / (x[1] - x[0])
    return float(slope), float(z[0] - slope * x[0])


def fit_line(rho, delta, clipped=True):
    """Convert a fitted line to the bounded location and slope."""
    slope, intercept = coefficients(rho, delta)
    if clipped:
        slope = float(np.clip(slope, *B_S))
    if slope == 0:
        raise ValueError('a constant unbounded line has no finite location')
    log_r0 = -intercept / slope
    if clipped:
        log_r0 = float(np.clip(log_r0, np.log(B_R0[0]), np.log(B_R0[1])))
    return float(np.exp(np.clip(log_r0, -700., 700.))), slope


def line_curve(rho, delta, x, clipped):
    """Evaluate an unbounded straight line directly, including flat fits."""
    if clipped:
        return curve(x, *fit_line(rho, delta))
    slope, intercept = coefficients(rho, delta)
    z = slope * np.log(np.maximum(x, 1e-9)) + intercept
    return np.exp(-np.logaddexp(0., -z))


def idx_for(c, ta, tb):
    if min(ta, tb) <= 0 or not np.isfinite([ta, tb]).all():
        raise ValueError('probe targets must be finite and positive')
    ia = int(np.argmin(np.abs(np.log(np.maximum(c['rho'], 1e-9)) - np.log(ta))))
    ib = int(np.argmin(np.abs(np.log(np.maximum(c['rho'], 1e-9)) - np.log(tb))))
    return (ia, ib) if ia != ib and c['rho'][ia] != c['rho'][ib] else None


def score(c, r_issued, eps=EPS):
    j = int(np.argmin(np.abs(c['grid'] - r_issued)))
    r = int(c['grid'][j])
    ok = np.flatnonzero(c['delta'] <= eps)
    if not len(ok):
        raise ValueError('no measured crossing for ' + c['id'])
    return int(c['delta'][j] <= eps), float(r / c['grid'][ok[0]]), r


def run(C, clipped, probe, eps=EPS):
    rows = []
    for g in sorted({c['ds'] for c in C}):
        tr = [c for c in C if c['ds'] != g]
        te = [c for c in C if c['ds'] == g]
        resid = []
        for c in tr:
            ij = idx_for(c, *PRIOR)
            if ij is None:
                continue
            i, j = ij
            x, y = c['rho'][[i, j]], c['delta'][[i, j]]
            resid.extend((y - line_curve(x, y, x, clipped)).tolist())
        bias = max(0.0, float(np.quantile(resid, 0.90))) if resid else 0.0
        for c in te:
            ij = idx_for(c, *PRIOR)
            if ij is None:
                rows.append({'id': c['id'], 'meet': 0, 'overhead': 1e3, 'issued': -1,
                             'fire': 0, 'd_probe': 1.0, 'r_hat': -1})
                continue
            i, j = ij
            x, y = c['rho'][[i, j]], c['delta'][[i, j]]
            du = np.clip(line_curve(x, y, c['rho'], clipped) + bias, 0, 1)
            r_hat = rank_for(c['rho'], du, c['grid'], eps)
            fire = 0
            d_probe = float(c['delta'][int(np.argmin(np.abs(c['grid'] - r_hat)))])
            if probe and d_probe > eps:
                fire = 1
                r_hat = int(c['grid'][-1])
            meet, ov, issued = score(c, r_hat, eps)
            rows.append({'id': c['id'], 'meet': meet, 'overhead': ov, 'issued': issued,
                         'fire': fire, 'd_probe': d_probe,
                         'r_hat': int(r_hat)})
    meet = np.array([r['meet'] for r in rows], float)
    ov = np.array([r['overhead'] for r in rows], float)
    return {'n': len(rows),
            'evals': 3 if probe else 2,
            'coverage': float(meet.mean()),
            'median_overhead': float(np.median(ov)),
            'p95_overhead': float(np.quantile(ov, .95)),
            'max_overhead': float(np.max(ov)),
            'n_fire': int(sum(r['fire'] for r in rows)),
            'fire_cells': [r['id'] for r in rows if r['fire']],
            'miss_cells': [r['id'] for r in rows if not r['meet']],
            'max_loss_at_issued': float(max(
                c['delta'][int(np.argmin(np.abs(c['grid'] - r['issued'])))]
                for c in C for r in rows if c['id'] == r['id'] and r['issued'] > 0))}, rows


def run_guard(C, eps=EPS):
    """Two points plus the free check: if BOTH anchors are already under
    tolerance the crossing lies below both, the shape is unconstrained, and the
    honest budget is the smaller measured rank -- not an extrapolation to the
    full dimension.  Costs no extra evaluation: the two measurements decide it.
    """
    rows = []
    for g in sorted({c['ds'] for c in C}):
        tr = [c for c in C if c['ds'] != g]
        te = [c for c in C if c['ds'] == g]
        resid, anchors = [], {}
        for c in tr:
            ij = idx_for(c, *PRIOR)
            if ij is None:
                continue
            i, j = ij
            r0, s = fit_line(c['rho'][[i, j]], c['delta'][[i, j]], True)
            resid.extend((c['delta'][[i, j]] - curve(c['rho'][[i, j]], r0, s)).tolist())
        bias = max(0.0, float(np.quantile(resid, 0.90))) if resid else 0.0
        for c in te:
            ij = idx_for(c, *PRIOR)
            if ij is None:
                rows.append({'id': c['id'], 'meet': 0, 'overhead': 1e3,
                             'issued': -1, 'guarded': 0})
                continue
            i, j = ij
            da, db = float(c['delta'][i]), float(c['delta'][j])
            if max(da, db) <= eps:                       # both converged
                r_hat, guard = int(min(c['grid'][i], c['grid'][j])), 1
            else:
                r0, s = fit_line(c['rho'][[i, j]], c['delta'][[i, j]], True)
                du = np.clip(curve(c['rho'], r0, s) + bias, 0, 1)
                r_hat, guard = rank_for(c['rho'], du, c['grid'], eps), 0
            meet, ov, issued = score(c, r_hat, eps)
            rows.append({'id': c['id'], 'meet': meet, 'overhead': ov,
                         'issued': issued, 'guarded': guard})
    meet = np.array([r['meet'] for r in rows], float)
    ov = np.array([r['overhead'] for r in rows], float)
    return {'n': len(rows), 'evals': 2, 'coverage': float(meet.mean()),
            'median_overhead': float(np.median(ov)),
            'p95_overhead': float(np.quantile(ov, .95)),
            'max_overhead': float(np.max(ov)),
            'n_guard': int(sum(r['guarded'] for r in rows)),
            'guard_cells': [r['id'] for r in rows if r['guarded']],
            'miss_cells': [r['id'] for r in rows if not r['meet']]}, rows


def run_guard_bisect(C, eps=EPS):
    """Guard, then spend probes only where the guard fires.

    When both anchors are under tolerance we know the crossing is below the
    smaller one, so bisect inside [smallest rank, smaller anchor] instead of
    issuing the anchor itself.  Cells whose anchors straddle the crossing pay
    nothing extra.  This is the arm that prices "no tail at all".
    """
    rows = []
    for g in sorted({c['ds'] for c in C}):
        tr = [c for c in C if c['ds'] != g]
        te = [c for c in C if c['ds'] == g]
        resid = []
        for c in tr:
            ij = idx_for(c, *PRIOR)
            if ij is None:
                continue
            i, j = ij
            r0, s = fit_line(c['rho'][[i, j]], c['delta'][[i, j]], True)
            resid.extend((c['delta'][[i, j]] - curve(c['rho'][[i, j]], r0, s)).tolist())
        bias = max(0.0, float(np.quantile(resid, 0.90))) if resid else 0.0
        for c in te:
            ij = idx_for(c, *PRIOR)
            if ij is None:
                rows.append({'id': c['id'], 'meet': 0, 'overhead': 1e3,
                             'issued': -1, 'probes': 0})
                continue
            i, j = ij
            da, db = float(c['delta'][i]), float(c['delta'][j])
            if max(da, db) <= eps:
                hi = int(np.argmin(np.abs(c['grid'] - min(c['grid'][i], c['grid'][j]))))
                k, probes, _ok = bisect_from(c['delta'], eps, 0, hi)
                r_hat = int(c['grid'][k])
                used = 2 + probes
            else:
                r0, s = fit_line(c['rho'][[i, j]], c['delta'][[i, j]], True)
                du = np.clip(curve(c['rho'], r0, s) + bias, 0, 1)
                r_hat, used = rank_for(c['rho'], du, c['grid'], eps), 2
            meet, ov, issued = score(c, r_hat, eps)
            rows.append({'id': c['id'], 'meet': meet, 'overhead': ov,
                         'issued': issued, 'probes': used})
    meet = np.array([r['meet'] for r in rows], float)
    ov = np.array([r['overhead'] for r in rows], float)
    ev = np.array([r['probes'] for r in rows], float)
    return {'n': len(rows), 'coverage': float(meet.mean()),
            'median_overhead': float(np.median(ov)),
            'p95_overhead': float(np.quantile(ov, .95)),
            'max_overhead': float(np.max(ov)),
            'median_evals': float(np.median(ev)), 'mean_evals': float(ev.mean()),
            'max_evals': int(ev.max()),
            'miss_cells': [r['id'] for r in rows if not r['meet']]}, rows


def classify_branches(C, eps=EPS):
    """Which of the three branches each cell reaches at the prescribed targets.

    The paper quotes the counts (8 under / 8 straddle / 3 over) and the rule's
    three branches are defined by them, so they are recorded here rather than
    left implicit in the per-cell CSV.
    """
    out = {'under': [], 'straddle': [], 'over': []}
    for c in C:
        ij = idx_for(c, *PRIOR)
        if ij is None:
            out.setdefault('none', []).append(c['id'])
            continue
        i, j = ij
        da, db = float(c['delta'][i]), float(c['delta'][j])
        if max(da, db) <= eps:
            out['under'].append(c['id'])
        elif min(da, db) > eps:
            out['over'].append(c['id'])
        else:
            out['straddle'].append(c['id'])
    return {k: v for k, v in out.items()}


def decide(grid, rho, loss_at, anchors, eps=EPS, *, bias=0.0, sharp=False,
           probe_c=False, branches=True, verify=False, interpolate='task'):
    """Choose a grid index using only the probes requested from loss_at(index).

    All input ranks are integers, strictly increasing. rho is known before
    retrieval. Verification, if requested, confirms an interpolated rank and
    walks to the next grid points only when needed. The oracle never enters.
    """
    if interpolate not in ('task', 'linear', 'pass'):
        raise ValueError('unknown interpolation method')
    if not 0 < eps < 1 or not np.isfinite(bias) or bias < 0:
        raise ValueError('invalid tolerance or additive margin')
    if len(grid) != len(rho) or len(grid) < 2 or grid[0] <= 0 or np.any(np.diff(grid) <= 0):
        raise ValueError('expected matching coordinates and increasing positive ranks')
    if not np.isfinite(rho).all() or np.any(np.diff(rho) > 1e-7):
        raise ValueError('expected finite nonincreasing coordinates')
    if anchors is None:
        return None, 'none', ()
    i, j = sorted(map(int, anchors))
    if not 0 <= i < j < len(grid):
        raise ValueError('anchors must be two different in-grid indices')
    if max(rho[i], 1e-9) == max(rho[j], 1e-9):
        return None, 'none', ()
    seen = {}

    def read(k):
        k = int(k)
        if k not in seen:
            v = float(loss_at(k))
            if not np.isfinite(v):
                raise ValueError('non-finite loss at rank %s' % grid[k])
            seen[k] = v
        return seen[k]

    a, b = read(i), read(j)

    def fitted():
        r0, s = fit_line(np.asarray(rho)[[i, j]], [a, b], True)
        upper = np.clip(curve(np.asarray(rho), r0, s) + bias, 0, 1)
        ok = np.flatnonzero(upper <= eps)
        return int(ok[0]) if len(ok) else len(grid) - 1

    if branches and max(a, b) <= eps:
        k, branch = i, 'B'
        if sharp:
            lo, hi = 0, i
            while lo < hi:
                m = (lo + hi) // 2
                if read(m) <= eps:
                    hi = m
                else:
                    lo = m + 1
            k = lo
    elif branches and min(a, b) > eps:
        k, branch = j, 'C'
        if probe_c:
            candidate = fitted()
            if read(candidate) <= eps:
                k = candidate
        while read(k) > eps and k < len(grid) - 1:
            k = min(int(np.searchsorted(grid, 2 * grid[k])), len(grid) - 1)
    else:
        branch = 'A' if branches else 'fit'
        if branch == 'A' and interpolate == 'pass':
            k = i if a <= eps else j
        elif branch == 'A' and interpolate == 'linear':
            raw = grid[i] + (grid[j] - grid[i]) * ((eps - a) / (b - a))
            k = min(int(np.searchsorted(grid, raw)), j)
        else:
            k = fitted()
        if verify:
            while read(k) > eps and k < len(grid) - 1:
                k += 1
    return int(k), branch, tuple(seen)


def replay(c, eps=EPS, *, targets=PRIOR, ranks=None, bias=0.0, sharp=False,
           probe_c=False, branches=True, verify=False, interpolate='task'):
    """Evaluate after issuing a rank. The reported overhead uses this eps."""
    grid = c['grid']
    if ranks is not None:
        anchors = tuple(int(np.searchsorted(grid, r)) for r in ranks)
        if any(i >= len(grid) or int(grid[i]) != r for i, r in zip(anchors, ranks)):
            raise ValueError('fixed ranks must belong to the measured grid')
    else:
        anchors = idx_for(c, *targets)
    k, branch, used = decide(grid, c['rho'], c['delta'].__getitem__, anchors, eps,
                             bias=bias, sharp=sharp, probe_c=probe_c,
                             branches=branches, verify=verify, interpolate=interpolate)
    if k is None:
        return {'id': c['id'], 'meet': 0, 'overhead': None, 'issued': None,
                'branch': branch, 'probes': 0, 'measured': [], 'loss': None}
    # Kept out of the decision path, including during placement selection.
    ok = np.flatnonzero(np.asarray(c['delta']) <= eps)
    r_true = int(grid[ok[0]]) if len(ok) else None
    rank = int(grid[k])
    return {'id': c['id'], 'meet': int(c['delta'][k] <= eps),
            'overhead': rank / r_true if r_true else None,
            'issued': rank, 'branch': branch, 'probes': sum(int(grid[x]) != c.get('dim') for x in used),
            'measured': [int(grid[x]) for x in used], 'loss': float(c['delta'][k])}


def run_three_branch(C, eps=EPS, sharp=False, probe_c=False, *, verify=False,
                     targets=PRIOR, ranks=None, reference_margin=False):
    """Use the same decision for every cell, including out-of-sample tests.

    The earlier additive 90th-percentile margin used anchor residuals of
    two-point fits. It was below 1e-12 on each reference fold. Keep it as a
    sensitivity switch. The default has no dependence on other cells.
    """
    if not C:
        raise ValueError('no measured cells')
    rows = []
    for g in sorted({c['ds'] for c in C}):
        bias = 0.0
        if reference_margin:
            if ranks is not None:
                raise ValueError('reference margins only apply to coordinate probes')
            resid = []
            for c in C:
                if c['ds'] == g:
                    continue
                ij = idx_for(c, *targets)
                if ij is not None:
                    x, y = c['rho'][list(ij)], c['delta'][list(ij)]
                    resid.extend((y - curve(x, *fit_line(x, y, True))).tolist())
            bias = max(0.0, float(np.quantile(resid, 0.90))) if resid else 0.0
        for c in C:
            if c['ds'] == g:
                rows.append(replay(c, eps, targets=targets, ranks=ranks, bias=bias,
                                   sharp=sharp, probe_c=probe_c, verify=verify))
    ov = [r['overhead'] for r in rows if r['overhead'] is not None]
    ev = [r['probes'] for r in rows]
    by = {}
    for b in ('A', 'B', 'C', 'none'):
        group = [r for r in rows if r['branch'] == b]
        costs = [r['overhead'] for r in group if r['overhead'] is not None]
        by[b] = {'n': len(group), 'median': float(np.median(costs)) if costs else None}
    return {'n': len(rows), 'coverage': float(np.mean([r['meet'] for r in rows])),
            'median_overhead': float(np.median(ov)) if ov else None,
            'p95_overhead': float(np.quantile(ov, .95)) if ov else None,
            'max_overhead': float(max(ov)) if ov else None,
            'median_evals': float(np.median(ev)), 'mean_evals': float(np.mean(ev)),
            'max_evals': int(max(ev)), 'by_branch': by,
            'miss_cells': [r['id'] for r in rows if not r['meet']]}, rows


def run_branch_c(C, eps=EPS, factor=2.0):
    """Third branch: BOTH anchors above tolerance, so the crossing is above both
    and every model answer is an extrapolation.

    This is a stress test with deliberately bad anchors. The main deployment
    enters C on three cells at the prescribed targets.  They answer one question: when the fit has to
    extrapolate, is it better than measuring upward?

      fit+margin   bounded two-point fit, extrapolated, plus the reference margin
      ladder       probe 2r, 4r, ... from the larger anchor until the loss is
                   measured under tolerance, then issue that rank
      full dim     ship d
    """
    rows = []
    for g in sorted({c['ds'] for c in C}):
        tr = [c for c in C if c['ds'] != g]
        te = [c for c in C if c['ds'] == g]
        resid = []
        for c in tr:
            ij = idx_for(c, *PRIOR)
            if ij is None:
                continue
            i, j = ij
            r0, s = fit_line(c['rho'][[i, j]], c['delta'][[i, j]], True)
            resid.extend((c['delta'][[i, j]] - curve(c['rho'][[i, j]], r0, s)).tolist())
        bias = max(0.0, float(np.quantile(resid, 0.90))) if resid else 0.0
        for c in te:
            above = np.where(c['delta'] > eps)[0]
            if len(above) < 2:
                continue
            i = int(above[0])
            # the second anchor is the first measured rank at least `factor` times
            # the first that is still above tolerance; factor=None uses the widest
            # admissible pair, which puts one anchor adjacent to the crossing and
            # therefore lets the fit interpolate -- see the README trap.
            if factor is None:
                j = int(above[-1])
            else:
                cand = [k for k in above if c['grid'][k] >= factor * c['grid'][i]]
                j = int(cand[0]) if cand else int(above[-1])
            n = len(c['grid'])
            r0, s = fit_line(c['rho'][[i, j]], c['delta'][[i, j]], True)
            du = np.clip(curve(c['rho'], r0, s) + bias, 0, 1)
            r_fit = rank_for(c['rho'], du, c['grid'], eps)
            k, probes = j, 0
            while c['delta'][k] > eps and k < n - 1:
                tgt = 2 * c['grid'][k]
                k = int(np.searchsorted(c['grid'], tgt, side='left'))
                k = min(k, n - 1)
                probes += 1
            r_lad = int(c['grid'][k])
            rec = {'id': c['id'], 'anchor_a': int(c['grid'][i]),
                   'anchor_b': int(c['grid'][j]), 'probes': probes, 'r_true': c['r_true']}
            # fit as hypothesis, one probe as arbiter, ladder as continuation
            jf = int(np.argmin(np.abs(c['grid'] - r_fit)))
            if c['delta'][jf] <= eps:
                r_probe, pr_probe = int(c['grid'][jf]), 0
            else:
                k2, pr_probe = max(i, j), 1
                while c['delta'][k2] > eps and k2 < n - 1:
                    tgt = 2 * c['grid'][k2]
                    k2 = min(int(np.searchsorted(c['grid'], tgt)), n - 1)
                    pr_probe += 1
                r_probe = int(c['grid'][k2])
            rec['probes_probe'] = 1 + pr_probe
            for tag, r in (('fit', r_fit), ('ladder', r_lad), ('full', int(c['grid'][-1])),
                           ('fitprobe', r_probe)):
                m, ov, issued = score(c, r, eps)
                rec[tag + '_meet'] = m
                rec[tag + '_ov'] = ov
                rec[tag + '_rank'] = issued
            rows.append(rec)

    def agg(tag):
        meet = np.array([r[tag + '_meet'] for r in rows], float)
        ov = np.array([r[tag + '_ov'] for r in rows], float)
        return {'coverage': float(meet.mean()),
                'median_overhead': float(np.median(ov)),
                'p95_overhead': float(np.quantile(ov, .95)),
                'max_overhead': float(np.max(ov)),
                'miss_cells': [r['id'] for r in rows if not r[tag + '_meet']]}

    pr = np.array([r['probes'] for r in rows], float)
    return {'n': len(rows), 'factor': factor,
            'anchor_spread_median': float(np.median(
                [np.log(r['anchor_b'] / r['anchor_a']) for r in rows])),
            'evals': {'fit': 2, 'ladder': 2 + float(np.median(pr)),
                      'ladder_max': 2 + int(pr.max())},
            'median_probes_ladder': float(np.median(pr)),
            'median_probes_fitprobe': float(np.median(
                [r['probes_probe'] for r in rows])),
            'arms': {'fit': agg('fit'), 'ladder': agg('ladder'),
                     'fitprobe': agg('fitprobe'), 'full': agg('full')}}, rows


def bisect_from(delta, eps, lo_idx=0, hi_idx=None):
    """Bisect on the grid restricted to [lo_idx, end]; bracket must contain the crossing."""
    n = len(delta)
    hi_idx = (n - 1) if hi_idx is None else int(hi_idx)
    sub = delta[lo_idx:hi_idx + 1]
    if len(sub) == 0 or sub[-1] > eps:
        return lo_idx + max(len(sub) - 1, 0), int(np.ceil(np.log2(max(len(sub), 1)))), False
    lo, hi, probes = 0, len(sub) - 1, 0
    while lo < hi:
        mid = (lo + hi) // 2
        probes += 1
        if sub[mid] <= eps:
            hi = mid
        else:
            lo = mid + 1
    return lo_idx + lo, probes, True


def bracket_scan(C, eps):
    out = {}
    for frac, name in ((0.0, 'full grid (rank 8..d)'), (0.5, 'd/2..d'),
                       (0.25, 'd/4..d'), (0.125, 'd/8..d')):
        rows = []
        for c in C:
            d = float(c['grid'][-1])
            lo_idx = int(np.sum(c['grid'] < frac * d)) if frac > 0 else 0
            i_hat, probes, _ok = bisect_from(c['delta'], eps, lo_idx)
            r = int(c['grid'][i_hat])
            rows.append({'id': c['id'], 'rank': r, 'probes': int(probes),
                         'meet': int(c['delta'][i_hat] <= eps),
                         'overhead': float(r / max(c['r_true'], 1))})
        meet = np.array([x['meet'] for x in rows], float)
        ov = np.array([x['overhead'] for x in rows], float)
        pr = np.array([x['probes'] for x in rows], float)
        out[name] = {'coverage': float(meet.mean()),
                     'median_overhead': float(np.median(ov)),
                     'p95_overhead': float(np.quantile(ov, .95)),
                     'max_overhead': float(np.max(ov)),
                     'median_probes': float(np.median(pr)),
                     'max_probes': int(pr.max())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='probe.json')
    ap.add_argument('--csv', default='probe_cells.csv')
    ap.add_argument('--eps', type=float, default=EPS)
    args = ap.parse_args()

    if os.path.isdir(os.path.join(OUT, 'metric_std_parts')):
        C = load_cells()
    else:
        from sb_review_checks import load_cells as load_released
        C = load_released()
    for c in C:
        hits = np.flatnonzero(c['delta'] <= args.eps)
        if not len(hits):
            raise ValueError('no crossing for ' + c['id'])
        c['r_true'] = int(c['grid'][hits[0]])
    os.makedirs(OUT, exist_ok=True)
    log('cells=%d  r_true=%s' % (len(C), sorted({c['r_true'] for c in C})))

    res = {'eps': args.eps, 'n_cells': len(C), 'targets': list(PRIOR), 'arms': {}}
    per_cell = {}
    for name, clipped, probe in (('m2', True, False), ('m2p', True, True),
                                 ('u2', False, False), ('u2p', False, True)):
        s, rows = run(C, clipped, probe, args.eps)
        res['arms'][name] = s
        per_cell[name] = {r['id']: r for r in rows}
        log('%-4s evals=%d cov=%3.0f%% med=%.2fx p95=%.2fx max=%.2fx fire=%d %s'
            % (name, s['evals'], 100 * s['coverage'], s['median_overhead'],
               s['p95_overhead'], s['max_overhead'], s['n_fire'],
               s['miss_cells'] or ''))

    res['arms']['m2g'], g_rows = run_guard(C, args.eps)
    s = res['arms']['m2g']
    per_cell['m2g'] = {r['id']: r for r in g_rows}
    log('%-4s evals=%d cov=%3.0f%% med=%.2fx p95=%.2fx max=%.2fx guard=%d %s'
        % ('m2g', s['evals'], 100 * s['coverage'], s['median_overhead'],
           s['p95_overhead'], s['max_overhead'], s['n_guard'],
           s['guard_cells']))

    res['arms']['m2gb'], gb_rows = run_guard_bisect(C, args.eps)
    s = res['arms']['m2gb']
    log('%-4s evals=med%.0f/mean%.1f cov=%3.0f%% med=%.2fx p95=%.2fx max=%.2fx %s'
        % ('m2gb', s['median_evals'], s['mean_evals'], 100 * s['coverage'],
           s['median_overhead'], s['p95_overhead'], s['max_overhead'],
           s['miss_cells'] or ''))

    res['arms']['m3'], m3_rows = run_three_branch(C, args.eps, sharp=False)
    res['arms']['m3b'], _ = run_three_branch(C, args.eps, sharp=True)
    res['arms']['m3p'], _ = run_three_branch(C, args.eps, probe_c=True)
    sp = res['arms']['m3p']
    log('%-4s evals=med%.0f/mean%.2f cov=%3.0f%% med=%.2fx p95=%.2fx max=%.2fx'
        % ('m3p', sp['median_evals'], sp['mean_evals'], 100 * sp['coverage'],
           sp['median_overhead'], sp['p95_overhead'], sp['max_overhead']))
    sb_ = res['arms']['m3b']
    log('%-4s evals=med%.0f/mean%.1f cov=%3.0f%% med=%.2fx p95=%.2fx max=%.2fx'
        % ('m3b', sb_['median_evals'], sb_['mean_evals'], 100 * sb_['coverage'],
           sb_['median_overhead'], sb_['p95_overhead'], sb_['max_overhead']))
    s = res['arms']['m3']
    log('%-4s evals=med%.0f/mean%.1f cov=%3.0f%% med=%.2fx p95=%.2fx max=%.2fx %s'
        % ('m3', s['median_evals'], s['mean_evals'], 100 * s['coverage'],
           s['median_overhead'], s['p95_overhead'], s['max_overhead'],
           {k: (v['n'], v['median']) for k, v in s['by_branch'].items() if v['n']}))

    res['branches'] = classify_branches(C, args.eps)
    log('\nbranches at the prescribed targets: ' + ', '.join(
        '%s=%d' % (k, len(v)) for k, v in res['branches'].items()))

    res['branch_c'] = {}
    for tag, fac in (('2x', 2.0), ('widest', None)):
        bc, _rows = run_branch_c(C, args.eps, fac)
        res['branch_c'][tag] = bc
        log('\nbranch C [%s] both anchors above tolerance, n=%d, spread %.2f nats'
            % (tag, bc['n'], bc['anchor_spread_median']))
        for k in ('fit', 'ladder', 'fitprobe', 'full'):
            a = bc['arms'][k]
            log('  %-7s cov=%3.0f%% med=%.2fx p95=%.2fx max=%.2fx %s'
                % (k, 100 * a['coverage'], a['median_overhead'], a['p95_overhead'],
                   a['max_overhead'], a['miss_cells'] or ''))
        log('  ladder probes: median %.0f, max %d'
            % (bc['median_probes_ladder'], bc['evals']['ladder_max'] - 2))

    res['brackets'] = bracket_scan(C, args.eps)
    log('\nbisection bracket sensitivity (probes are lookups on the measured grid)')
    for k, v in res['brackets'].items():
        log('  %-22s cov=%3.0f%% med=%.2fx p95=%.1fx med_probes=%.0f'
            % (k, 100 * v['coverage'], v['median_overhead'],
               v['p95_overhead'], v['median_probes']))

    ids = sorted(per_cell['m2'])
    with open(os.path.join(OUT, args.csv), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['cell', 'r_true', 'm2_rank', 'm2_ov', 'm2_meet',
                    'm2p_rank', 'm2p_ov', 'm2p_fire',
                    'u2_rank', 'u2_ov', 'u2_meet', 'u2p_rank', 'u2p_ov', 'd_probe',
                    'm2g_rank', 'm2g_ov', 'm2g_guard'])
        for i in ids:
            c = next(x for x in C if x['id'] == i)
            a, b, u, v = (per_cell[k][i] for k in ('m2', 'm2p', 'u2', 'u2p'))
            q = per_cell['m2g'][i]
            w.writerow([i, c['r_true'], a['issued'], round(a['overhead'], 2), a['meet'],
                        b['issued'], round(b['overhead'], 2), b['fire'],
                        u['issued'], round(u['overhead'], 2), u['meet'],
                        v['issued'], round(v['overhead'], 2), round(v['d_probe'], 3),
                        q['issued'], round(q['overhead'], 2), q['guarded']])

    json.dump(res, open(os.path.join(OUT, args.out), 'w'), indent=1)
    log('\nwrote %s and %s' % (args.out, args.csv))


if __name__ == '__main__':
    main()
