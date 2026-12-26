"""Filter tuning records without using test scores. The optional Table 10 view is retrospective."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from protocol import (FAMILIES, PAPER_CELLS, QUANTILES, candidates, check, depths, dump,
                      ratio, read, tune_schedule)
from floor_protocol import quantile_ticks
import prefix_protocol as prefix
from results import verify_timing

QUALITY = ('ret0', 'ret1', 'ann0', 'ann1')
COST = ('bytes', 'p50_us', 'p95_us')
METRICS = QUALITY + COST
FIELDS = ('id', 'layout', 'width0', 'width1', 'effort0', 'effort1', 'full0', 'full1',
          'exact0', 'exact1') + METRICS


def add_limits(parser):
    parser.add_argument('--retain', nargs=2, type=float, help='min(exact, ANN) / full for each key')
    parser.add_argument('--min-ann', nargs=2, type=float, help='absolute ANN mAP@10 floors')
    parser.add_argument('--max-bytes', type=int, help='inclusive deployed index byte limit')
    for q in QUANTILES:
        parser.add_argument(f'--max-p{q}-us', type=float, help='median round percentile in microseconds')


def limits(args):
    values = [*(args.retain or [None]*2), *(args.min_ann or [None]*2),
              args.max_bytes, args.max_p50_us, args.max_p95_us]
    result = {k: v for k, v in zip(METRICS, values, strict=True) if v is not None}
    validate(result)
    return result


def validate(bounds):
    check(isinstance(bounds, dict), 'limits must be an object')
    for name, v in bounds.items():
        check(name in METRICS and type(v) in (int, float) and 0 <= v <= 2**53-1
              and math.isfinite(v), f'invalid limit for {name}')
        if name in QUALITY:
            check(v <= 1, 'use fractions between 0 and 1 for quality floors')
        if name == 'bytes':
            check(type(v) is int, 'bytes must be an integer')


def option(arm, size, full, exact, ann, times):
    """Compute both percentiles from the same mixed requests, retaining unrounded quality."""
    layout, w0, w1, e0, e1 = arm
    check(layout in prefix.CLASSES and (layout == 'fixed') == (w0 == w1)
          and all(type(n) is int and n > 0 for n in (w0, w1, e0, e1, size)), 'invalid configuration')
    scores = ratio([exact, ann], full)
    check(scores.shape == (2, 2) and np.isfinite(scores).all(), 'expected two valid quality pairs')
    check(len(times) > 0 and all(len(row) > 0 for row in times), 'no mixed requests')
    us = [median(quantile_ticks(row, q) for row in times)/100000 for q in QUANTILES]
    ident = '-'.join(map(str, arm))
    return dict(zip(FIELDS, [ident, *arm, *full, *exact, *scores.min(axis=0).tolist(),
                             *ann, size, *us], strict=True))


def screen(rows, bounds):
    """Positive slack satisfies a limit. A zero margin also passes. Never auto-relax."""
    validate(bounds)
    result = []
    for row in rows:
        margins = {k: (row[k]-v if k in QUALITY else v-row[k]) for k, v in bounds.items()}
        reasons = [k for k in METRICS if margins.get(k, 0) < 0]
        result.append(dict(row, meets=not reasons, missed=' '.join(reasons),
                           **{'margin_'+k: margins.get(k, '') for k in METRICS}))
    return result


def load_build(run, family, build, native=None):
    """Recreate the measured tuning bank. Test files, finalists and test times are unnecessary."""
    plan = read(run/'plan.json')
    conf = plan['conf']
    check(family in FAMILIES and family in plan['families'], 'unmeasured family')
    check(0 <= build < conf['builds'], 'unmeasured build')
    stem = (native if native is not None else run)/f'{family}_{build}'
    block = read(stem.with_suffix('.json'))
    check((block['family'], block['build']) == (family, build), 'build mismatch')
    profiles = block['profiles']
    curve = plan['tuning']
    n = plan['sample']['indexed']
    if native is None:
        for p in profiles.values():
            check(depths(conf, family, p['tune'], curve[-1]) == p['choice'], 'effort mismatch')
        options = candidates(conf, plan['calibration'], curve, profiles)
        check(options == block['options'], 'candidate mismatch')
        budget = options['budget']
        schedule = list(tune_schedule(conf, build, options['layouts']))
    else:
        _, budget, arms = prefix.catalog(plan, family, profiles, block['traces'])
        check(budget == block['budget'], 'prefix budget mismatch')
        schedule = prefix.tune_jobs(conf, build, arms)
    check(schedule == block['tune_schedule'], 'tuning schedule mismatch')
    with np.load(stem.with_suffix('.npz'), allow_pickle=False) as z:
        times = z['tune']
    size = plan['sample']['sizes']['tuning']
    verify_timing(times, schedule, size, block['tune_sha256'])
    groups = defaultdict(list)
    for (_, share, arm), ticks in zip(schedule, times, strict=True):
        if native is None:
            efforts = [profiles[str(w)]['choice']['effort'][j] for j, w in enumerate(arm)]
            arm = ['fixed' if arm[0] == arm[1] else 'split', *arm, *efforts]
        groups[share, tuple(arm)].append(ticks)
    menus = {share: dict(phase='tuning', family=family, build=build, share=share, queries=size,
                         rounds=conf['tune_rounds'], native=native is not None, indexed=n,
                         original_targets=conf['targets'], original_cap=budget, rows=[])
             for share in conf['shares']}
    for (share, arm), rounds in sorted(groups.items()):
        check(len(rounds) == conf['tune_rounds'], 'incomplete rounds')
        exact, ann = [], []
        for key in (0, 1):
            w, r, e = prefix.mode(arm, key)
            trace = block['traces'][f'{w}/{r}'] if native is not None else profiles[str(w)]
            exact.append(curve[conf['grid'].index(r)][key])
            ann.append(trace['tune'][conf['efforts'][family].index(e)][key])
        row = option(arm, prefix.cost_bytes(arm, profiles, n), curve[-1], exact, ann, rounds)
        check(row['bytes'] <= budget and all(row[f'ret{j}'] >= conf['targets'][j] for j in (0, 1)),
              'recorded candidate did not meet original requirements')
        menus[share]['rows'].append(row)
    return menus


def select_mix(menus, share):
    check(share in menus, f'unmeasured traffic share, choose one of {sorted(menus)} or remeasure')
    return menus[share]


def paper_menus(data):
    """All three layouts, within the common C++ experiment. Build and traffic stay separate."""
    menus = []
    for cell, family, build in product(PAPER_CELLS, FAMILIES, range(3)):
        batch = load_build(data/'design'/cell, family, build, data/'prefix'/cell)
        menus.extend(dict(entry, cell=cell) for entry in batch.values())
    return menus


def render(path, menus, bounds, lang, examples=()):
    template = Path(__file__).with_name('menu.html.in').read_text(encoding='utf8')
    state = json.dumps(dict(menus=menus, examples=examples, bounds=bounds, lang=lang), allow_nan=False,
                       ensure_ascii=True, separators=(',', ':')).replace('<', r'\u003c')
    check(template.count('/*MEASUREMENTS*/') == 1, 'invalid browser template')
    path.write_text(template.replace('/*MEASUREMENTS*/', state), encoding='utf8', newline='\n')


def report(dest, menu, bounds, lang='en'):
    rows = screen(menu['rows'], bounds)
    dump(dest/'menu.json', dict(menu, bounds=bounds))
    columns = (*FIELDS, 'meets', 'missed', *('margin_'+k for k in METRICS))
    with (dest/'options.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    render(dest/'index.html', [menu], bounds, lang)
    status = f"{sum(r['meets'] for r in rows)} of {len(rows)} meet the limits" if bounds else (
        f"{len(rows)} measured configurations, no limits supplied")
    print(menu['phase'], status, dest/'index.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path, help='primary run containing plan.json')
    source.add_argument('--paper', type=Path, help='data directory for the full three-layout browser')
    parser.add_argument('--with-table10', action='store_true',
                        help='include a separate retrospective example in the paper browser')
    parser.add_argument('--prefix', type=Path, help='corresponding three-layout records for --run')
    parser.add_argument('--family', choices=FAMILIES)
    parser.add_argument('--share', type=int, help='percent of requests for key 0')
    parser.add_argument('--build', type=int, help='zero-based build number')
    parser.add_argument('--lang', choices=['en', 'zh'], default='en')
    parser.add_argument('--out', required=True, type=Path, help='new report directory')
    add_limits(parser)
    args = parser.parse_args()
    bounds = limits(args)
    check(not args.out.exists(), 'choose a new report directory')
    check(not args.with_table10 or args.paper, '--with-table10 requires --paper')
    if args.paper:
        check(all(v is None for v in (args.prefix, args.family, args.build, args.share)),
              '--paper displays all workloads, families, builds and mixes')
        menus = paper_menus(args.paper)
        extra = []
        if args.with_table10:
            from paper_example import examples
            extra = examples(args.paper)
            print(len(extra), 'separate Table 10 examples.')
        args.out.mkdir(parents=True)
        render(args.out/'index.html', menus, bounds, args.lang, extra)
        print(len(menus), 'tuning menus,', sum(len(m['rows']) for m in menus), 'rows.', args.out/'index.html')
    else:
        check(None not in (args.family, args.share, args.build), 'specify --family, --share and --build')
        menu = select_mix(load_build(args.run, args.family, args.build, args.prefix), args.share)
        args.out.mkdir(parents=True)
        report(args.out, menu, bounds, args.lang)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc))
