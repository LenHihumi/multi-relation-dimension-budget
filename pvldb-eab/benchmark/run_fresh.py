"""Rebuild HNSW and time a frozen menu on a fresh Zappos split."""
import argparse
from pathlib import Path
import json
import platform
from time import perf_counter_ns, thread_time_ns

from run import Pin, build_index, faiss, np, sequence
from prefix_native import Index, View, reciprocals
from remeasure_prefix import digest
from remeasure_topology import invoke
from remeasure_transfer import library
from workload import PARTS, Workload

from fresh_protocol import (CAPS, CONFIG, CONFIGS, EFFORTS, LAYOUTS, ORDERS, PAIRS,
                            SHARES, TARGET, WIDTHS, check, dump, fingerprint,
                            read, selections)

def load_workload(source, split):
    with np.load(source, allow_pickle=False) as x, np.load(split, allow_pickle=False) as s:
        work = Workload(dict(x=x['x'], labels=x['labels'], **dict(s)))
    check(work.k == 10 and work.d == 512, 'wrong Zappos input')
    check([len(work.queries[p]) for p in PARTS] == [1000, 500, 1000], 'wrong query split')
    work.project()
    return work


def build_bank(work, projected, lib, build):
    order = np.random.default_rng(CONFIG['seed'] + build).permutation(work.gallery)
    rows = {w: projected[w][order] for w in WIDTHS}
    bank, profiles = {}, {}
    for w in sorted(WIDTHS):
        index, profile = build_index('hnsw', CONFIG, rows[w], build)
        bank[w] = Index(lib, index)
        profiles[w] = profile
    scales = {(big, short): reciprocals(rows[big], short) for big, short in PAIRS}
    return order, bank, profiles, scales


def exact_scores(work, projections, part):
    q = work.queries[part]
    ap = []
    for w, z in projections.items():
        ix = faiss.IndexFlatL2(w)
        ix.add(z[work.gallery])
        ids = ix.search(z[q], work.k)[1]
        ap.append(work.score(ids, q, work.gallery, per_query=True))
    result = np.stack(ap)
    check((result[-1].mean(axis=-1) > 0).all(), 'zero reference mAP')
    return result


def get_path(bank, scales, queries, pair, layout, key, effort):
    big, short = pair
    if key == 0 or layout == 'fixed':
        return bank[big], (bank[big], queries[big], None, effort)
    if layout == 'prefix':
        return bank[big], (bank[big], queries[short], scales[pair], effort)
    if layout == 'packed':
        return bank[big], (bank[short], queries[short], None, effort)
    return bank[short], (bank[short], queries[short], None, effort)


def weights(pair, layout, profiles, n):
    big, short = pair
    extra = dict(fixed=0, prefix=4*n, packed=4*n*short, split=profiles[short]['bytes'])
    return profiles[big]['bytes'] + extra[layout]


def query_paths(bank, scales, queries, pair, layout, efforts):
    return [get_path(bank, scales, queries, pair, layout, j, e) for j, e in enumerate(efforts)]


def score_paths(work, order, paths, part, cache):
    q = work.queries[part]
    ranked, scores = [], []
    for key, (graph, (rows, vec, scale, effort)) in enumerate(paths):
        ident = (id(graph), id(rows), id(vec), id(scale), effort)
        if ident not in cache:
            ids, _, _ = invoke(graph, rows, vec, scale, effort, work.k)
            cache[ident] = (ids, work.score(ids, q, order, per_query=True))
        ids, per_key = cache[ident]
        ranked.append(ids)
        scores.append(per_key[key])
    return ranked, np.stack(scores)


def layout_grid(work, bank, profiles, scales, order, queries, cal, tune):
    widths = list(WIDTHS) + [work.d]
    cache = {}
    candidates, all_scores = [], []
    ref_cal = cal[-1].mean(axis=-1)
    ref_tune = tune[-1].mean(axis=-1)
    for i, layout in CONFIGS:
        pair = PAIRS[i]
        score_widths = (pair[0], pair[0] if layout == 'fixed' else pair[1])
        j = [widths.index(w) for w in score_widths]
        cal_ok = all(cal[j[k], k].mean() >= TARGET*ref_cal[k] for k in range(2))
        exact_ok = all(tune[j[k], k].mean() >= TARGET*ref_tune[k] for k in range(2))
        scores = []
        for e in EFFORTS:
            paths = query_paths(bank, scales, queries, pair, layout, (e, e))
            _, ap = score_paths(work, order, paths, 'tuning', cache)
            scores.append(ap)
        all_scores.append(scores)
        meets = np.stack(scores).mean(axis=-1) >= TARGET*ref_tune
        efforts = [next((effort for pos, effort in enumerate(EFFORTS) if meets[pos, key]),
                        EFFORTS[-1]) for key in range(2)]
        candidates.append(dict(pair=i, layout=layout, widths=score_widths,
                               effort=efforts, bytes=weights(pair, layout, profiles, len(order)),
                               calibration_pass=cal_ok, tuning_exact_pass=exact_ok,
                               tuning_ann_pass=bool(meets.any(axis=0).all()),
                               tune_pass=bool(cal_ok and exact_ok and meets.any(axis=0).all())))
    return candidates, np.asarray(all_scores)


def mixed(paths, seq, k, ranked):
    views = (View * 2)(*(rows.view(q, s, e) for _, (rows, q, s, e) in paths))
    edges = paths[1][0]
    n = len(seq)
    ids = np.empty((n, k), np.int64)
    values = np.empty((n, k), np.float32)
    times = np.empty(n, np.int64)
    status = edges.lib.prefix_mixed(
        views, edges.pointer, n, k, seq.ctypes.data, values.ctypes.data,
        ids.ctypes.data, times.ctypes.data)
    check(status == 0 and (times > 0).all(), f'bad native timing status {status}')
    for key, expected in enumerate(ranked):
        mask = seq[:, 1] == key
        check(np.array_equal(ids[mask], expected[seq[mask, 0]]), 'timing changed matched ranks')
    return times


def measure(work, bank, scales, order, projected, candidates, part, build):
    q = work.queries[part]
    queries = {w: z[q] for w, z in projected.items() if w in WIDTHS}
    cache = {}
    model, ids, ap = [], [], []
    for c in candidates:
        path = query_paths(bank, scales, queries, PAIRS[c['pair']], c['layout'], c['effort'])
        rr, aa = score_paths(work, order, path, part, cache)
        model.append(path)
        ids.append(rr)
        ap.append(aa)
    index = {(PAIRS[c['pair']][0], 24 if c['layout'] == 'fixed' else PAIRS[c['pair']][1],
              c['layout']): i for i, c in enumerate(candidates)}
    schedules, jobs = [], []
    rounds = 4 if part == 'tuning' else 12
    for rep in range(rounds):
        rng = np.random.default_rng(202613000 + 100*build + rep + (1000 if part == 'test' else 0))
        for share_i in rng.permutation(len(SHARES)):
            share = SHARES[share_i]
            ix = len(schedules)
            seq = np.asarray(sequence(len(q), 202615000 + 100*build + rep
                                      + 1000*share + (10000 if part == 'test' else 0),
                                      share), dtype=np.int32)
            check(sorted(seq[:, 0]) == list(range(len(q)))
                  and (seq[:, 1] == 0).sum() == round(len(q)*share/100),
                  'wrong query permutation or type mix')
            schedules.append(seq)
            for pair_i in rng.permutation(len(PAIRS)):
                big, short = PAIRS[pair_i]
                for pos in ORDERS[(rep + pair_i + share_i + build) % 4]:
                    layout = LAYOUTS[pos]
                    ci = index[big, 24 if layout == 'fixed' else short, layout]
                    jobs.append([rep, share, int(pair_i), pos, ci, ix])
    progress = []
    times = np.empty((len(jobs), len(q)), np.int64)
    with Pin(CONFIG['cpu']):
        wall, cpu = perf_counter_ns(), thread_time_ns()
        for i, (_, _, _, _, ci, ix) in enumerate(jobs):
            times[i] = mixed(model[ci], schedules[ix], work.k, ids[ci])
        progress = [perf_counter_ns()-wall, thread_time_ns()-cpu]
    return dict(ap=np.stack(ap), times=times, orders=np.asarray(jobs),
                request=np.stack(schedules), phase_wall_cpu_ns=np.asarray(progress))


def write_npz(path, **arrays):
    with path.with_suffix('.pending').open('wb') as f:
        np.savez_compressed(f, **arrays)
    path.with_suffix('.pending').replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--builds', type=int, nargs='+', default=[0, 1, 2], choices=[0, 1, 2])
    for name in ('source', 'split', 'sample', 'lib', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lib = library(args.lib)
    faiss.omp_set_num_threads(1)
    work = load_workload(args.source, args.split)
    projected = {w: work.prefix(w) for w in (*WIDTHS, work.d)}
    cal = exact_scores(work, projected, 'calibration')
    qt = exact_scores(work, projected, 'tuning')
    context = dict(faiss=faiss.__version__, numpy=np.__version__, platform=platform.platform(),
                   conf=CONFIG, target=TARGET, caps=CAPS, shares=SHARES, layouts=LAYOUTS,
                   widths=(*WIDTHS, work.d), pairs=PAIRS, workload=work.meta,
                   sample=read(args.sample), native_sha256=digest(args.lib),
                   split_sha256=digest(args.split),
                   run_sha256=digest(Path(__file__)))
    prior_context = args.out/'context.json'
    if prior_context.exists():
        check(prior_context.read_text(encoding='utf-8') == json.dumps(
            context, indent=1, allow_nan=False)+'\n', 'resume requires identical context')
    else:
        dump(prior_context, context)
    write_npz(args.out/'cal_tune_exact.npz', calibration=cal, tuning=qt)
    for b in args.builds:
        dest = args.out / f'build_{b}'
        if (dest/'test.npz').exists() and (dest/'complete.json').exists():
            print(f'Build {b} already complete', flush=True)
            continue
        dest.mkdir(exist_ok=True)
        print(f'Building {b}', flush=True)
        order, bank, profiles, scales = build_bank(work, projected, lib, b)
        print(f'Tuning {b}', flush=True)
        queries = {w: projected[w][work.queries['tuning']] for w in WIDTHS}
        candidates, effort_ap = layout_grid(work, bank, profiles, scales, order, queries, cal, qt)
        tune = measure(work, bank, scales, order, projected, candidates, 'tuning', b)
        write_npz(dest/'tune.npz', **tune, effort_ap=effort_ap)
        dump(dest/'frozen_selection.json', dict(build=b, profiles=profiles, candidates=candidates,
             selected=selections(candidates, tune), tune_timing_sha256=fingerprint(tune['times'])))
        print(f'Testing {b}', flush=True)
        test = measure(work, bank, scales, order, projected, candidates, 'test', b)
        exact = exact_scores(work, projected, 'test')
        write_npz(dest/'test.npz', **test, exact=exact)
        dump(dest/'complete.json', dict(test_timing_sha256=fingerprint(test['times']),
                                      test_ap_sha256=fingerprint(test['ap'])))
        for store in bank.values():
            store.close()
        print(f'Build {b} completed, {tune["times"].size:,} tune and {test["times"].size:,} test calls',
              flush=True)


if __name__ == '__main__':
    main()
