"""Measure a declared grid, then check only user-selected configurations on held-out queries."""
from __future__ import annotations

import argparse
from hashlib import file_digest
from itertools import product
import os
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4

if __name__ == '__main__':
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
import numpy as np
from menu import add_limits, limits, option, report, screen
from prefix_protocol import cost_bytes, mode
from protocol import FAMILIES, check, dump, fingerprint, read


def grid(widths, efforts, native):
    """Explicit ordered pairs. No quality floor, storage budget or speed preference is implicit."""
    check(widths and min(widths) > 0 and len(set(widths)) == len(widths), 'use distinct positive widths')
    check(efforts and len(set(map(tuple, efforts))) == len(efforts), 'use distinct effort pairs')
    arms = []
    for u, v in product(sorted(widths), repeat=2):
        layouts = ('fixed',) if u == v else ('prefix', 'split') if native else ('split',)
        for layout, (a, b) in product(layouts, sorted(efforts)):
            check(0 < a < 2**31 and 0 < b < 2**31, 'use positive search efforts')
            arms.append((layout, u, v, a, b))
    return arms


def identity(arm):
    return '-'.join(map(str, arm))


def freeze(menu, plan, ids, bounds):
    """Check IDs against the declared grid and current requirements before any test search."""
    check(menu['phase'] == 'tuning' and menu['trial'] == plan['trial'], 'different tuning run')
    check(isinstance(ids, list) and ids and all(isinstance(i, str) for i in ids) and len(set(ids)) == len(ids),
          'choose distinct IDs from one tuning run')
    bank = grid(plan['widths'], plan['efforts'], plan['native'])
    check([identity(a) for a in bank] == [r['id'] for r in menu['rows']], 'grid changed')
    good = {r['id'] for r in screen(menu['rows'], bounds) if r['meets']}
    selected = set(ids)
    check(selected <= good, 'unknown ID or selected option outside tuning limits')
    return [a for a in bank if identity(a) in selected]


def orderings(n, rounds, seed):
    """Each random traversal is followed by its reverse, balancing precedence in even runs."""
    rng = np.random.default_rng(seed)
    for rep in range(rounds):
        if rep % 2 == 0:
            order = rng.permutation(n).tolist()
        yield order if rep % 2 == 0 else order[::-1]


def timed_python(arms, schedule, k):
    requests = [(arms[j][0], arms[j][1][i:i+1], arms[j][2]) for i, j in schedule]
    for ix, q, p in requests[:50]:
        ix.search(q, k, params=p)
    elapsed = np.empty(len(schedule), dtype='<i8')
    found = np.empty((len(schedule), k), dtype=np.int64)
    for i, (ix, q, p) in enumerate(requests):
        start = perf_counter_ns()
        ids = ix.search(q, k, params=p)[1]
        elapsed[i] = perf_counter_ns()-start
        found[i] = ids[0]
    return found, elapsed


def evaluate(work, plan, arms, phase, rounds, library, cpu, expected):
    from run import Pin, build_index, curve, faiss, params, sequence
    if library:
        from prefix_native import Index, native, reciprocals, search
        lib = native(library)
    family, seed = plan['family'], plan['seed']
    conf = dict(M=32, ef_construction=200, nlist=plan['nlist'], niter=15, threads=1, seed=seed,
                grid=sorted({w for a in arms for w in a[1:3]} | {work.d}))
    work.project()
    exact = curve(work, conf, phase)
    q = work.queries[phase]
    order = np.random.default_rng(seed).permutation(work.gallery)
    indexes, profiles, fingerprints, views, results, scores = {}, {}, {}, {}, {}, {}
    queries = {r: work.prefix(r)[q] for r in conf['grid'] if any(r in a[1:3] for a in arms)}
    modes = sorted({mode(a, j) for a in arms for j in (0, 1)})
    for width in sorted({m[0] for m in modes}):
        rows = np.ascontiguousarray(work.prefix(width)[order])
        ix, profiles[str(width)] = build_index(family, conf, rows, 0)
        fingerprints[str(width)] = fingerprint(faiss.serialize_index(ix))
        if expected is not None:
            check(fingerprints[str(width)] == expected[str(width)], 'rebuild changed, start a fresh trial')
        store = indexes[width] = Index(lib, ix) if library else ix
        inverses = {}
        for w, r, effort in modes:
            if w != width:
                continue
            if library:
                if w != r and r not in inverses:
                    inverses[r] = reciprocals(rows, r)
                view = (store, queries[r], inverses.get(r), effort)
                found = search([view], work.k)[0]
            else:
                check(w == r, 'prefix scoring requires the native library')
                view = (store, queries[r], params(family, effort))
                # Match the timed path even if a batch call changes rounding at an IVF boundary.
                found = np.vstack([ix.search(x[None, :], work.k, params=view[2])[1] for x in queries[r]])
            views[w, r, effort] = view
            results[w, r, effort] = found
            scores[w, r, effort] = work.score(found, q, order)
    times = np.empty((len(arms), rounds, len(q)), dtype='<i8')
    base = seed+(30000 if phase == 'tuning' else 60000)
    orders = list(orderings(len(arms), rounds, base+10000))
    with Pin(cpu):
        for rep, permutation in enumerate(orders):
            seq = sequence(len(q), base+rep, plan['share'])
            ids, types = np.asarray(seq).T
            for i in permutation:
                both = [mode(arms[i], j) for j in (0, 1)]
                pair = [views[m] for m in both]
                if library:
                    found, _, ns = search(pair, work.k, seq)
                else:
                    found, ns = timed_python(pair, seq, work.k)
                for j, m in enumerate(both):
                    check(np.array_equal(found[types == j], results[m][ids[types == j]]),
                          'timed and scored rankings differ')
                check(ns.min() > 0, 'insufficient timer resolution')
                times[i, rep] = np.sort(ns)
    if library:
        for store in indexes.values():
            store.close()
    rows = []
    for i, arm in enumerate(arms):
        ann = [scores[mode(arm, j)][j] for j in (0, 1)]
        values = [exact[conf['grid'].index(arm[1+j])][j] for j in (0, 1)]
        rows.append(option(arm, cost_bytes(arm, profiles, len(order)), exact[-1], values, ann, times[i]))
    result = dict(phase=phase, family=family, build=0, share=plan['share'], queries=len(q),
                  rounds=rounds, native=bool(library), indexed=len(order), rows=rows, trial=plan['trial'],
                  order=orders, cpu=cpu, timing_sha256=fingerprint(times))
    return result, times, fingerprints


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_subparsers(dest='phase', required=True)
    tune = action.add_parser('tune', help='measure all declared combinations on tuning queries')
    test = action.add_parser('check', help='freeze and check user-selected options')
    for cmd in (tune, test):
        src = cmd.add_mutually_exclusive_group(required=True)
        src.add_argument('--input', type=Path, help='same NPZ schema as run.py')
        src.add_argument('--demo', action='store_true')
        cmd.add_argument('--lib', type=Path, help='optional locally built prefix library')
        cmd.add_argument('--rounds', type=int, default=3 if cmd is tune else 6)
        cmd.add_argument('--cpu', type=int)
        cmd.add_argument('--lang', choices=('en', 'zh'), default='en')
        cmd.add_argument('--out', type=Path, required=True, help='unused directory')
    tune.add_argument('--widths', type=int, nargs='+', required=True, help='all ordered pairs are measured')
    tune.add_argument('--effort', type=int, nargs=2, action='append', required=True,
                      help='efforts for keys 0 and 1, repeat for more pairs')
    tune.add_argument('--family', choices=FAMILIES, required=True)
    tune.add_argument('--share', type=int, required=True, help='percentage of key 0 requests')
    tune.add_argument('--seed', type=int, default=20261253)
    add_limits(tune)
    test.add_argument('--from-run', required=True, type=Path)
    choice = test.add_mutually_exclusive_group(required=True)
    choice.add_argument('--pick', nargs='+', help='IDs with the original command-line limits')
    choice.add_argument('--selection', type=Path, help='JSON exported from the tuning page, including limits')
    args = p.parse_args()
    from run import faiss, load
    testing = args.phase == 'check'
    check(not args.out.exists(), 'choose an unused output directory')
    check(args.rounds > 0 and (not testing or args.rounds % 2 == 0), 'positive rounds, even for checking')
    check(args.cpu is None or args.cpu >= 0, 'invalid CPU')
    faiss.omp_set_num_threads(1)
    state = dict(origin=digest(args.input) if args.input else 'generated-v2',
                 lib=digest(args.lib) if args.lib else None, numpy=np.__version__, faiss=faiss.__version__)
    work = load(args.input)
    if testing:
        plan = read(args.from_run/'.private-plan')
        check(plan['state'] == state and plan['native'] == bool(args.lib), 'different data, library or stack')
        check(digest(args.from_run/'menu.json') == plan['menu_sha256'], 'tuning menu changed')
        menu = read(args.from_run/'menu.json')
        if args.selection:
            picked = read(args.selection)
            check(picked['trial'] == plan['trial'], 'selection belongs to another run')
            ids, bounds = picked['ids'], picked['bounds']
        else:
            ids, bounds = args.pick, menu['bounds']
        arms = freeze(menu, plan, ids, bounds)
        expected = plan['fingerprints']
    else:
        check(0 <= args.share <= 100 and 0 <= args.seed < 2**30, 'invalid traffic share or seed')
        check(max(args.widths) <= work.d, 'width exceeds input dimension')
        arms = grid(args.widths, args.effort, bool(args.lib))
        nlist = min(256, max(1, len(work.gallery)//40))
        check(args.family != 'ivf' or max(max(e) for e in args.effort) <= nlist, f'IVF has only {nlist} lists')
        plan = dict(trial=uuid4().hex, state=state, family=args.family, widths=args.widths, seed=args.seed,
                    efforts=args.effort, share=args.share, native=bool(args.lib), nlist=nlist)
        bounds = limits(args)
        expected = None
    args.out.mkdir(parents=True)
    phase = 'test' if testing else 'tuning'
    dump(args.out/'frozen.json', dict(trial=plan['trial'], phase=phase, arms=arms, bounds=bounds,
                                      share=plan['share'], rounds=args.rounds, family=plan['family']))
    result, times, fingerprints = evaluate(work, plan, arms, phase, args.rounds, args.lib, args.cpu, expected)
    np.savez_compressed(args.out/'rounds.npz', ns=times)
    report(args.out, result, bounds, args.lang)
    if not testing:
        dump(args.out/'.private-plan', dict(plan, fingerprints=fingerprints,
                                            menu_sha256=digest(args.out/'menu.json')))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(str(exc))
