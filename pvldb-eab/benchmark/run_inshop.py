"""Measure or replay the frozen In-shop four-layout holdout protocol."""

import argparse
from itertools import product
import os
from pathlib import Path
import platform
from time import perf_counter_ns, thread_time_ns

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

from protocol import check, dump, fingerprint, read


PARTS = ('calibration', 'tuning', 'test')
LAYOUTS = ('fixed', 'prefix', 'packed', 'split')
FIXED = (128, 160, 192, 224, 258, 320)
PAIRS = tuple((w, s) for w, s in product((192, 224, 258), (64, 80, 112)) if s < w)
WIDTHS = sorted(set(FIXED) | {r for pair in PAIRS for r in pair})
EFFORTS = (16, 32, 64)
CAPS = (70_000_000, 80_000_000, 100_000_000)
SHARES = (10, 50)
PERCENTILES = (50, 95)
RATIOS = np.array([[.95, .95], [.95, .97]])
POLICIES = ('relative', 'absolute')
ROUNDS = {'tuning': 4, 'test': 6}
BUILD_SEED, SCHEDULE_SEED, REQUEST_SEED = 20261237, 20261240, 20261243
CONF = dict(M=32, ef_construction=200, threads=6, seed=BUILD_SEED)


def save(path, **arrays):
    with path.with_suffix('.pending').open('wb') as f:
        np.savez_compressed(f, **arrays)
    path.with_suffix('.pending').replace(path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def floor(exact_ap, calibration_ap):
    return RATIOS * np.stack((exact_ap[-1].mean(axis=-1), calibration_ap[-1].mean(axis=-1)))


def arm_catalog(profiles, n):
    from run_fresh import weights

    choices = [('fixed', (w, w)) for w in FIXED]
    choices += [(layout, pair) for layout, pair in product(LAYOUTS[1:], PAIRS)]
    return [dict(layout=layout, widths=list(pair), effort=list(ef),
                 bytes=weights(pair, layout, profiles, n))
            for (layout, pair), ef in product(choices, product(EFFORTS, repeat=2))]


def layout_passes(ap, floors):
    means = ap.mean(axis=-1)
    return np.all(means[:, None, :] >= floors[None, :, :], axis=-1)


def timing_stats(observed, share):
    orders = observed['orders']
    request = observed['request']
    stats = {}
    mask = orders[:, 1] == share
    for ci in np.unique(orders[mask, 2]):
        jobs = orders[mask & (orders[:, 2] == ci)]
        elapsed = observed['times'][mask & (orders[:, 2] == ci)]
        check(len(np.unique(jobs[:, 0])) == len(jobs), 'repeated arm in a timing round')
        keys = request[jobs[:, 3], :, 1]
        scopes = (elapsed, elapsed[keys == 0].reshape(len(jobs), -1),
                  elapsed[keys == 1].reshape(len(jobs), -1))
        stats[int(ci)] = np.stack([np.quantile(v, [.5, .95], axis=1) for v in scopes])
    return stats


def selections(arms, observed, floors):
    check(np.array_equal(observed['candidate'], np.arange(len(arms))), 'missing tuning AP arm')
    passes = layout_passes(observed['ap'], floors)
    out = []
    for share in SHARES:
        stats = timing_stats(observed, share)
        expected = {i for i, arm in enumerate(arms) if arm['bytes'] <= max(CAPS) and passes[i].any()}
        check(set(stats) == expected, 'not every eligible tuning arm was timed')
        for cap, pi, qi in product(CAPS, range(len(POLICIES)), range(len(PERCENTILES))):
            def rank(i):
                a = arms[i]
                return np.median(stats[i][0, qi]), a['bytes'], a['widths'], a['effort'], i

            eligible = sorted((i for i in stats if arms[i]['bytes'] <= cap and passes[i, pi]), key=rank)
            winners = {layout: next((i for i in eligible if arms[i]['layout'] == layout), None)
                       for layout in LAYOUTS}
            winners['one'] = next((i for i in eligible if arms[i]['layout'] != 'split'), None)
            out.append(dict(share=share, cap=cap, policy=POLICIES[pi], percentile=PERCENTILES[qi],
                            winners=winners, eligible=len(eligible)))
    return out


def shortlist(chosen):
    return {share: sorted({i for row in chosen if row['share'] == share
                           for i in row['winners'].values() if i is not None}) for share in SHARES}


def measure(work, order, bank, scales, projected, arms, part, build, cpu, floors=None, selected=None):
    from run import Pin, sequence
    from run_fresh import mixed, query_paths, score_paths

    q = work.queries[part]
    queries = {w: projected[w][q] for w in WIDTHS}
    candidate = list(range(len(arms))) if selected is None else sorted(set().union(*selected.values()))
    scores, models, answers, cache = [], {}, {}, {}
    for i in candidate:
        c = arms[i]
        paths = query_paths(bank, scales, queries, tuple(c['widths']), c['layout'], c['effort'])
        rr, aa = score_paths(work, order, paths, part, cache)
        scores.append(aa)
        models[i], answers[i] = paths, rr
    ap = np.asarray(scores, dtype='<f8').reshape(len(candidate), 2, len(q))
    if selected is None:
        passes = layout_passes(ap, floors)
        eligible = [i for i in candidate if arms[i]['bytes'] <= max(CAPS) and passes[i].any()]
        selected = {s: eligible for s in SHARES}

    schedules, jobs = [], []
    phase = 100_000 * (part == 'test')
    for rep in range(ROUNDS[part]):
        pair = 100 * build + rep // 2 + phase
        rng = np.random.default_rng(SCHEDULE_SEED + pair)
        for share in rng.permutation(SHARES):
            req = np.asarray(sequence(len(q), REQUEST_SEED + pair + 1_000 * int(share), int(share)),
                             dtype='<i4')
            check(np.array_equal(np.sort(req[:, 0]), np.arange(len(q))) and
                  (req[:, 1] == 0).sum() == round(len(q) * int(share) / 100), 'invalid request stream')
            stream = len(schedules)
            schedules.append(req)
            ordered = rng.permutation(selected[share]).tolist()
            if rep % 2:
                ordered.reverse()
            jobs.extend((rep, share, i, stream) for i in ordered)
    times = np.empty((len(jobs), len(q)), dtype='<i8')
    with Pin(cpu):
        wall, thread = perf_counter_ns(), thread_time_ns()
        for row, (_, _, ci, stream) in enumerate(jobs):
            times[row] = mixed(models[ci], schedules[stream], work.k, answers[ci])
        elapsed = perf_counter_ns() - wall, thread_time_ns() - thread
    return dict(candidate=np.asarray(candidate, dtype='<i4'), ap=ap, times=times,
                orders=np.asarray(jobs, dtype='<i4').reshape(-1, 4), request=np.stack(schedules),
                phase_wall_cpu_ns=np.asarray(elapsed, dtype='<i8'))


def local_work(args, pilot):
    from workload import Workload

    if pilot:
        rng = np.random.default_rng(SEED_PILOT)
        n = 1800
        fine = np.arange(n) % 60
        cat = fine % 6
        x = rng.normal(size=(n, 768)) * .005
        x[:, :32] += rng.normal(size=(60, 32))[fine] + rng.normal(size=(6, 32))[cat]
        ids = rng.permutation(n)
        sample = dict(pilot=True)
        work = Workload(dict(x=x.astype(np.float32), labels=np.c_[fine, cat], gallery=ids[384:],
                             calibration=ids[:128], tuning=ids[128:256], test=ids[256:384]))
    else:
        sample = read(args.sample)
        rng = np.random.default_rng()
        with np.load(args.source, allow_pickle=False) as source, np.load(args.split, allow_pickle=False) as s:
            parts = {part: rng.permutation(s[part]) for part in PARTS}
            work = Workload(dict(x=source['x'], labels=source['labels'], gallery=s['gallery'], **parts))
        check(work.d == 768 and work.k == 10 and len(work.gallery) == sample['indexed_rows'] == 50091 and
              sample['seed'] == 20261281 and sample['previous_query_rows_reused'] == 0 and
              sample['query_groups_shared_across_parts'] == 0 and
              [len(work.queries[p]) for p in PARTS] == [1000, 500, 1000], 'unexpected private split')
    return work, sample


def make_bank(work, projected, lib, build):
    from prefix_native import Index, reciprocals
    from run import build_index

    order = np.random.default_rng(BUILD_SEED + build).permutation(work.gallery)
    bank, profiles, scales = {}, {}, {}
    for width in WIDTHS:
        rows = projected[width][order]
        ix, profiles[width] = build_index('hnsw', CONF, rows, build)
        bank[width] = Index(lib, ix)
        for pair in PAIRS:
            if width == pair[0]:
                scales[pair] = reciprocals(rows, pair[1])
        print(f'Built {build}, width {width}', flush=True)
    return order, bank, profiles, scales


def replay(source, output):
    context = read(source / 'context.json')
    cal, tune, test = [load_arrays(source / f'exact_{p}.npz')['ap'] for p in PARTS]
    tune_floors, test_floors = floor(tune, cal), floor(test, cal)
    summary = dict(policy_order=POLICIES, labels=context['label_order'], exact_widths=context['exact_widths'],
                   exact_map10={p: data.mean(axis=-1).tolist() for p, data in zip(PARTS, (cal, tune, test))},
                   floors_tuning=tune_floors.tolist(), floors_test=test_floors.tolist(),
                   strata=['mixed', 'fine', 'category'], quantiles=PERCENTILES, builds=[])
    for b in context['builds']:
        where = source / f'build_{b}'
        plan = read(where / 'frozen_selection.json')
        recorded_tune, recorded_test = [load_arrays(where / f'{part}.npz') for part in ('tune', 'test')]
        for phase, rec in (('tune', recorded_tune), ('test', recorded_test)):
            for key in ('ap', 'times', 'orders', 'request'):
                check(fingerprint(rec[key]) == read(where / f'{phase}_digests.json')[key], 'observation changed')
        picked = selections(plan['arms'], recorded_tune, tune_floors)
        check(picked == plan['selection'], 'frozen selection does not replay')
        stats = {share: timing_stats(recorded_test, share) for share in SHARES}
        check(all(set(stats[s]) == set(ids) for s, ids in shortlist(picked).items()),
              'held-out timing differs from shortlist')
        ap = dict(zip(recorded_test['candidate'], recorded_test['ap'].mean(axis=-1), strict=True))
        observed = []
        for row in picked:
            policy, q = POLICIES.index(row['policy']), PERCENTILES.index(row['percentile'])
            share = stats[row['share']]
            res = {}
            for layout, ci in row['winners'].items():
                res[layout] = (dict(status='infeasible_tuning') if ci is None else
                               dict(status='pass' if (ap[ci] >= test_floors[policy]).all() else 'failed_test',
                                    candidate=ci, arm=plan['arms'][ci], map10=ap[ci].tolist(),
                                    test_latency_ns=np.median(share[ci], axis=-1).tolist()))
            delta = None
            if res['one']['status'] == res['split']['status'] == 'pass':
                one, split = (row['winners'][k] for k in ('one', 'split'))
                delta = np.median(share[split][:, q] - share[one][:, q], axis=-1).tolist()
            observed.append(dict(row, test=res, split_minus_one_ns=delta))
        summary['builds'].append(dict(build=b, observations=observed))
    dump(output, summary)


def write_observations(where, phase, observed):
    save(where / f'{phase}.npz', **observed)
    dump(where / f'{phase}_digests.json',
         {key: fingerprint(observed[key]) for key in ('ap', 'times', 'orders', 'request')})


def run(args, pilot):
    from run import Pin, faiss
    from remeasure_prefix import digest
    from remeasure_transfer import library
    from run_fresh import exact_scores

    lib = library(args.lib)
    faiss.omp_set_num_threads(1)
    cpu = 8 if args.cpu is None else args.cpu
    if args.cpu is not None and hasattr(os, 'sched_getaffinity'):
        check(cpu in os.sched_getaffinity(0), 'requested CPU is outside the launch affinity')
    try:
        with Pin(cpu):
            pass
    except (ValueError, OSError):
        if args.cpu is not None:
            raise
        cpu = None
    work, sample = local_work(args, pilot)
    builds = [0] if pilot else list(range(3))
    args.out.mkdir(parents=True, exist_ok=False)
    context = dict(pilot=pilot, host=platform.processor(), platform=platform.platform(),
                   python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                   faiss_options=faiss.get_compile_options(), cpu=cpu, build=CONF, builds=builds,
                   schedule_seed=SCHEDULE_SEED, request_seed=REQUEST_SEED, rounds=ROUNDS, sample=sample,
                   exact_widths=WIDTHS + [work.d], fixed_widths=FIXED, width_pairs=PAIRS,
                   efforts=EFFORTS, caps=CAPS, shares=SHARES, quantiles=PERCENTILES,
                   ratio_by_policy=RATIOS.tolist(), label_order=['fine', 'category'],
                   native_sha256=digest(args.lib), runner_sha256=digest(Path(__file__)),
                   protocol_sha256=digest(Path(__file__).with_name('INSHOP_PROTOCOL.md')))
    dump(args.out / 'context.json', context)
    work.project()
    projected = {w: work.prefix(w) for w in context['exact_widths']}
    cal = exact_scores(work, projected, 'calibration')
    save(args.out / 'exact_calibration.npz', ap=cal)
    absolute = floor(cal, cal)[1].tolist()
    dump(args.out / 'calibrated_floors.json', dict(absolute_map10=absolute))
    print('Calibration frozen', flush=True)
    tune = exact_scores(work, projected, 'tuning')
    save(args.out / 'exact_tuning.npz', ap=tune)
    tune_floors = floor(tune, cal)
    frozen = {}
    for b in builds:
        dest = args.out / f'build_{b}'
        dest.mkdir()
        order, bank, profiles, scales = make_bank(work, projected, lib, b)
        arms = arm_catalog(profiles, len(order))
        measured = measure(work, order, bank, scales, projected, arms, 'tuning', b, cpu, floors=tune_floors)
        chosen = selections(arms, measured, tune_floors)
        write_observations(dest, 'tune', measured)
        dump(dest / 'frozen_selection.json', dict(build=b, arms=arms, profiles=profiles, selection=chosen))
        frozen[b] = (order, bank, scales, arms, chosen)
        print(f'Tuning frozen for build {b}, {measured["times"].size:,} timed calls', flush=True)
    dump(args.out / 'all_builds_frozen.json', dict(builds=builds, absolute_map10=absolute))
    save(args.out / 'exact_test.npz', ap=exact_scores(work, projected, 'test'))
    for b in builds:
        order, bank, scales, arms, chosen = frozen.pop(b)
        measured = measure(work, order, bank, scales, projected, arms, 'test', b, cpu,
                           selected=shortlist(chosen))
        write_observations(args.out / f'build_{b}', 'test', measured)
        for index in bank.values():
            index.close()
        print(f'Acceptance completed for build {b}, {measured["times"].size:,} timed calls', flush=True)
    replay(args.out, args.out / 'summary.json')


SEED_PILOT = 4401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('pilot', 'measure'):
        p = modes.add_parser(mode)
        p.add_argument('--cpu', type=int, help='logical CPU for single-thread timing; default 8 when available')
        for name in ('lib', 'out') if mode == 'pilot' else ('lib', 'out', 'source', 'split', 'sample'):
            p.add_argument('--' + name, type=Path, required=True)
    p = modes.add_parser('replay')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'replay':
        replay(args.source, args.out)
    else:
        run(args, args.mode == 'pilot')


if __name__ == '__main__':
    main()
