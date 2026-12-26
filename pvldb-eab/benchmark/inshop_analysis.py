"""Replay and audit the four-layout In-shop holdout from anonymous observations."""
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from results import export
from run_inshop import (CAPS, EFFORTS, FIXED, LAYOUTS, PAIRS, POLICIES, ROUNDS,
                        SHARES, WIDTHS, check, layout_passes, load_arrays, read,
                        replay, timing_stats)


FILES = ('inshop_frontier', 'inshop_choices', 'inshop_effects', 'inshop_counts')


def validate_schedule(recorded, rounds):
    request, orders = recorded['request'], recorded['orders']
    check(np.array_equal(np.sort(request[:, :, 0], axis=1),
                         np.broadcast_to(np.arange(request.shape[1]), request.shape[:2])),
          'In-shop request slots must be permutations')
    for share, rep in product(SHARES, range(0, rounds, 2)):
        first, second = [orders[(orders[:, 1] == share) & (orders[:, 0] == r)]
                         for r in (rep, rep+1)]
        check(np.array_equal(first[:, 2], second[::-1, 2]), 'In-shop order not reversed')
        if len(first):
            a, b = np.unique(first[:, 3]), np.unique(second[:, 3])
            check(len(a) == len(b) == 1 and np.array_equal(request[a], request[b]) and
                  np.sum(request[a, :, 1] == 0) == request.shape[1]*share//100,
                  'In-shop paired request streams changed')
    counts = Counter(tuple(job[:3]) for job in orders.tolist())
    check(set(counts.values()) <= {1} and
          all(sum((rep, share, arm) in counts for rep in range(rounds)) == rounds
              for _, share, arm in counts), 'In-shop missing or repeated timing rounds')


def arm_fields(arm):
    return dict(layout=arm['layout'], wide=arm['widths'][0], short=arm['widths'][1],
                effort_fine=arm['effort'][0], effort_category=arm['effort'][1],
                bytes=arm['bytes'])


def validate_costs(plan, n):
    params = [(LAYOUTS[0], (w, w)) for w in FIXED] + list(product(LAYOUTS[1:], PAIRS))
    sizes = {int(w): p['bytes'] for w, p in plan['profiles'].items()}
    check(sorted(sizes) == WIDTHS, 'In-shop missing index costs')
    expected = []
    for (layout, (wide, short)), (ef0, ef1) in product(params, product(EFFORTS, repeat=2)):
        extra = {'fixed': 0, 'prefix': 4*n, 'packed': 4*n*short, 'split': sizes[short]}
        expected.append(dict(layout=layout, widths=[wide, short], effort=[ef0, ef1],
                             bytes=sizes[wide]+extra[layout]))
    check(expected == plan['arms'], 'In-shop arm footprint or grid changed')


def frontier(build, arms, recorded, floors):
    means = recorded['ap'].mean(axis=-1)
    passing = layout_passes(recorded['ap'], np.asarray(floors))
    for share in SHARES:
        stats = timing_stats(recorded, share)
        candidates = list(stats)
        vectors = np.array([[arms[i]['bytes'], *(-means[i]), *np.median(stats[i][0], axis=-1)]
                            for i in candidates])
        for ix, i in enumerate(candidates):
            dominators = np.all(vectors <= vectors[ix], axis=1) & np.any(vectors < vectors[ix], axis=1)
            yield dict(build=build, fine_share=share, candidate=i, **arm_fields(arms[i]),
                       ap_fine=means[i, 0], ap_category=means[i, 1],
                       p50_ns=vectors[ix, -2], p95_ns=vectors[ix, -1],
                       pass_relative=int(passing[i, 0]), pass_absolute=int(passing[i, 1]),
                       nondominated=int(not dominators.any()))


def comparison(scope, obs, recorded):
    one, split = (obs['test'][k] for k in ('one', 'split'))
    result = dict(**scope, single=one.get('arm', {}).get('layout', ''),
                  one_status=one['status'], split_status=split['status'])
    if one['status'] == split['status'] == 'pass':
        def paired(arm):
            jobs = recorded['orders']
            ix = np.flatnonzero((jobs[:, 1] == scope['fine_share']) &
                                (jobs[:, 2] == arm['candidate']))
            return jobs[ix], ix, np.quantile(recorded['times'][ix], scope['percentile']/100, axis=1)

        a, a_order, single_ns = paired(one)
        b, b_order, split_ns = paired(split)
        check(np.array_equal(a[:, [0, 3]], b[:, [0, 3]]), 'In-shop finalists not paired')
        delta = split_ns - single_ns
        check(np.median(delta) == obs['split_minus_one_ns'][0], 'In-shop paired effect changed')
        earlier = a_order < b_order
        before, after = np.median(delta[earlier]), np.median(delta[~earlier])
        percent = 100*delta/np.maximum(single_ns, split_ns)
        m = np.median(delta)
        result.update(delta_split_minus_one_ns=m, gain_single_pct=np.median(percent),
                      delta_one_first_ns=before, delta_split_first_ns=after,
                      winner='one' if m > 0 else 'split' if m < 0 else 'tie',
                      both_orders=int(m*before > 0 and m*after > 0),
                      practical_5pct=int(abs(np.median(percent)) >= 5),
                      one_round_wins=int((delta>0).sum()), split_round_wins=int((delta<0).sum()))
    else:
        result.update(delta_split_minus_one_ns='', gain_single_pct='', delta_one_first_ns='',
                      delta_split_first_ns='', winner='ineligible', both_orders='', practical_5pct='',
                      one_round_wins='', split_round_wins='')
    return result


def analyze(root, rebuilt):
    """Regenerate the choices, margins, frontier and paired effects."""
    root = Path(root)
    context = read(root/'context.json')
    n = context['sample']['indexed_rows']
    check(context['pilot'] is False and context['builds'] == [0, 1, 2] and n == 50091 and
          context['caps'] == list(CAPS) and context['label_order'] == ['fine', 'category'],
          'In-shop context changed')
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'replay.json'
        replay(root, path)
        summary = read(path)
    floors = summary['floors_test']
    check(floors[1] == read(root/'calibrated_floors.json')['absolute_map10'] and
          read(root/'all_builds_frozen.json') == dict(builds=[0, 1, 2], absolute_map10=floors[1]),
          'In-shop frozen absolute floors changed')
    front, choices, effects = [], [], []
    counts = dict(gallery=n, **{p+'_queries': context['sample']['parts'][p]['rows']
                                for p in ('calibration', 'tuning', 'test')},
                  absolute_fine=floors[1][0], absolute_category=floors[1][1],
                  tuned_searches=0, test_searches=0)
    for build in summary['builds']:
        b = build['build']
        folder = root/f'build_{b}'
        plan = read(folder/'frozen_selection.json')
        validate_costs(plan, n)
        tune, test = [load_arrays(folder/f'{name}.npz') for name in ('tune', 'test')]
        validate_schedule(tune, ROUNDS['tuning'])
        validate_schedule(test, ROUNDS['test'])
        counts['tuned_searches'] += tune['times'].size
        counts['test_searches'] += test['times'].size
        front.extend(frontier(b, plan['arms'], tune, summary['floors_tuning']))
        for obs in build['observations']:
            scope = dict(build=b, policy=obs['policy'], cap=obs['cap'],
                         fine_share=obs['share'], percentile=obs['percentile'])
            effects.append(comparison(scope, obs, test))
            floor = floors[POLICIES.index(obs['policy'])]
            for group, option in obs['test'].items():
                arm = option.get('arm')
                names = ('layout', 'wide', 'short', 'effort_fine', 'effort_category', 'bytes')
                estimate = option.get('map10', ['', ''])
                latency = option.get('test_latency_ns', [['', '']]*3)
                choices.append(dict(**scope, group=group, status=option['status'],
                                    candidate=option.get('candidate', ''),
                                    **(arm_fields(arm) if arm else dict.fromkeys(names, '')),
                                    floor_fine=floor[0], floor_category=floor[1],
                                    ap_fine=estimate[0], ap_category=estimate[1],
                                    margin_fine=estimate[0]-floor[0] if arm else '',
                                    margin_category=estimate[1]-floor[1] if arm else '',
                                    **{f'{kind}_{q}_ns': value for kind, pair in zip(summary['strata'], latency)
                                       for q, value in zip(('p50', 'p95'), pair)}))
    check(len(effects) == 72 and len(choices) == 360, 'In-shop missing policy conditions')
    export(rebuilt/'tables/eab', dict(zip(FILES, (front, choices, effects, [counts]), strict=True)))
    print(f"Replayed {counts['tuned_searches']:,} tuning and {counts['test_searches']:,} acceptance "
          "searches on four In-shop layouts.")
