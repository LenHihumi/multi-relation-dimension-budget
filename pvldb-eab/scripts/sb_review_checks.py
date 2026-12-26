"""Offline placement and tolerance tests on the released, centred mAP@10 grids.

Examples from the package root:
  python scripts/sb_review_checks.py placement --three-branch --axis both
  python scripts/sb_review_checks.py tolerance
Each candidate's decisions use only its own two probes and any subsequent
measurements requested by sb_probe.decide. Selection sees training rows only.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from sb_probe import EPS, replay

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
if not DATA.is_dir() and HERE.name == 'spectral_budget':
    DATA = HERE.parents[2] / 'archive' / 'paper_icde' / 'artifact' / 'data'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_cells(data=DATA, parts='metric_std_parts'):
    records = []
    for path in sorted((Path(data) / parts).glob('*.json')):
        obj = read_json(path)
        if obj['mode'] != 'cen' or obj['cut'] != 10:
            raise ValueError('expected centred AP@10 in ' + str(path))
        for rel, cell in sorted(obj['cells'].items()):
            grid = np.asarray(obj['grid'], int)
            rho = np.asarray(cell['rho'], float)
            scores = np.asarray(cell['metrics']['map10']['curve'], float)
            full = float(cell['full']['map10'])
            if (len(grid) != len(scores) or len(grid) != len(rho) or full <= 0 or
                    np.any(np.diff(grid) <= 0) or not np.isfinite(scores).all() or
                    not np.isfinite(rho).all() or np.any(np.diff(rho) > 1e-7)):
                raise ValueError('invalid grid or reference in ' + str(path))
            records.append({'id': '/'.join((obj['encoder'], obj['dataset'], rel)),
                            'enc': obj['encoder'], 'ds': obj['dataset'], 'rel': rel,
                            'dim': int(obj['dim']), 'grid': grid, 'rho': rho,
                            'delta': 1 - scores / full, 'full': full, 'n': cell['n_query']})
    if not records or len({c['id'] for c in records}) != len(records):
        raise ValueError('no cells or duplicate cell ids in ' + str(Path(data) / parts))
    return records


def text_cells(obj):
    rows = obj['curves']['rows']
    grid = np.array([r['r'] for r in rows], int)
    for rel in ('parent', 'cat'):
        loss = 1 - np.asarray([r['map_' + rel] for r in rows]) / obj['full'][rel]
        yield dict(id='qwen_8b_text/text/' + rel, ds='text', rel=rel,
                   dim=obj['dim'], grid=grid, delta=loss,
                   rho=np.array([r['rho_t_' + rel] for r in rows]))


def summary(rows):
    costs = [r['overhead'] for r in rows if r['overhead'] is not None]
    return dict(n=len(rows), hits=sum(r['meet'] for r in rows),
                coverage=float(np.mean([r['meet'] for r in rows])),
                median_overhead=float(np.median(costs)) if costs else None,
                p95_overhead=float(np.quantile(costs, .95)) if costs else None,
                max_overhead=float(max(costs)) if costs else None,
                mean_evals=float(np.mean([r['probes'] for r in rows])),
                unresolved=sum(r['issued'] is None for r in rows),
                misses=[r['id'] for r in rows if not r['meet']])


def candidates(cells, axis):
    if axis == 'rank':
        common = sorted(set.intersection(*(set(map(int, c['grid'])) for c in cells)))
        return list(itertools.combinations(common, 2))
    if axis == 'rho':
        return list(itertools.combinations([i / 100 for i in range(1, 31)], 2))
    raise ValueError(axis)


def select(hit, cost, train):
    """Maximise training coverage, then minimise p95, median and pair index."""
    wins = hit[:, train].sum(axis=1)
    use = np.flatnonzero(wins == wins.max())
    p95, med = np.quantile(cost[use][:, train], [.95, .50], axis=1)
    return int(use[np.lexsort((use, med, p95))[0]])


def placement(eps=EPS, verbose=True, three_branch=True, axis='rank', data=DATA, cells=None):
    cells = load_cells(data) if cells is None else cells
    pairs = candidates(cells, axis)
    if len(cells) < 2 or not pairs:
        raise ValueError('not enough cells or common ranks')
    # These two matrices cache independent replays, without a fitted reference
    # margin. A held-out cell cannot affect any of the other cells' decisions.
    def evaluate(c, pair):
        arg = {'ranks': pair} if axis == 'rank' else {'targets': pair}
        return replay(c, eps, branches=three_branch, **arg)

    true = []
    for c in cells:
        ok = np.flatnonzero(c['delta'] <= eps)
        if not len(ok):
            raise ValueError('no crossing at this tolerance for ' + c['id'])
        true.append(int(c['grid'][ok[0]]))
    hit = np.zeros((len(pairs), len(cells)), dtype=int)
    cost = np.empty_like(hit, dtype=float)
    for i, pair in enumerate(pairs):
        for j, c in enumerate(cells):
            r = evaluate(c, pair)
            hit[i, j] = r['meet']
            # A collapsed pair is a miss, with the full width as tie-break cost.
            cost[i, j] = r['overhead'] if r['issued'] is not None else c['dim'] / true[j]
    indices = np.arange(len(cells))
    fixed = [replay(c, eps, branches=three_branch) for c in cells]
    best = select(hit, cost, indices)
    result = dict(eps=eps, n_cells=len(cells), n_pairs=len(pairs), axis=axis,
                  decision='three_branch' if three_branch else 'bounded_fit',
                  prescribed_pair_coverage=summary(fixed)['coverage'],
                  prescribed=summary(fixed),
                  in_sample_best=dict(pair=list(pairs[best]),
                                      **summary([evaluate(c, pairs[best]) for c in cells])))
    for hold, field in (('loo', 'id'), ('corpus', 'ds'), ('encoder', 'enc')):
        labels = np.array([c[field] for c in cells])
        rows = []
        for key in sorted(set(labels)):
            train = indices[labels != key]
            if not len(train):
                raise ValueError('empty training split for ' + field)
            ix = select(hit, cost, train)
            for j in indices[labels == key]:
                row = evaluate(cells[j], pairs[ix])
                rows.append(dict(pair=list(pairs[ix]), oracle=true[j], **row))
        result[hold] = dict(**summary(rows), rows=rows)
        if verbose:
            a = result[hold]
            print('%s %s: %d/%d, median %.3fx, p95 %.3fx, mean %.3f evaluations' %
                  (axis, hold, a['hits'], a['n'], a['median_overhead'],
                   a['p95_overhead'], a['mean_evals']))
    for k in ('coverage', 'median_overhead', 'p95_overhead'):
        result['loo_' + k] = result['loo'][k]
    result['pair_chosen_per_fold'] = {r['id']: r['pair'] for r in result['loo']['rows']}
    return result


def tolerance(eps_grid=None, data=DATA):
    cells = load_cells(data)
    theory = {}
    for p in (Path(data) / 'theory').glob('theory__*.json'):
        t = read_json(p)
        theory[t['encoder'], t['dataset']] = np.asarray(t['lambda'], float)
    out = []
    for eps in (eps_grid if eps_grid is not None else [i / 100 for i in range(1, 16)]):
        strategies = {'energy90': [], 'ff25': [], 'measured': []}
        for c in cells:
            grid = c['grid']
            ok = np.flatnonzero(c['delta'] <= eps)
            if not len(ok):
                continue
            oracle = int(grid[ok[0]])
            lam = theory[c['enc'], c['ds']]
            r90 = int(np.searchsorted(np.cumsum(lam) / lam.sum(), .9) + 1)
            for name, rank in [('energy90', r90), ('ff25', int(round(.25 * c['dim'])))]:
                i = min(int(np.searchsorted(grid, rank)), len(grid) - 1)
                strategies[name].append((int(c['delta'][i] <= eps), int(grid[i]) / oracle))
            r = replay(c, eps)
            strategies['measured'].append((r['meet'], r['overhead']))
        row = {'eps': eps, 'n_cells_with_oracle': len(strategies['measured'])}
        for name, results in strategies.items():
            row['coverage_' + name] = float(np.mean([x for x, _ in results])) if results else None
            costs = [v for _, v in results if v is not None]
            row['median_overhead_' + name] = float(np.median(costs)) if costs else None
        out.append(row)
    return {'eps_grid': [r['eps'] for r in out], 'rows': out}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['placement', 'tolerance'])
    p.add_argument('--eps', type=float, default=EPS)
    p.add_argument('--axis', choices=['rank', 'rho', 'both'], default='rank')
    p.add_argument('--three-branch', dest='branches', action='store_true', default=True)
    p.add_argument('--fit-only', dest='branches', action='store_false')
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if a.what == 'placement':
        def test(axis):
            return placement(a.eps, three_branch=a.branches, axis=axis, data=a.data)
        result = {k: test(k) for k in ('rank', 'rho')} if a.axis == 'both' else test(a.axis)
    else:
        result = tolerance(data=a.data)
        print(json.dumps(result['rows'], indent=1))
    if a.out:
        a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n',
                         encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
