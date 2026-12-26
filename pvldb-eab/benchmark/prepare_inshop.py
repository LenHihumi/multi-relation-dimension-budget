"""Derive an In-shop query-image holdout from the original private CLIP cache."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


CELL = 'clip_vitl14__inshop'
PARTS = ('calibration', 'tuning', 'test')
SIZES = (1000, 500, 1000)
SEED = 20261281


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def codes(values):
    seen = {}
    return np.fromiter((seen.setdefault(v, len(seen)) for v in values), dtype=np.int64)


def rows(values, size):
    a = np.asarray(values)
    check(a.ndim == 1 and a.dtype.kind in 'iu' and np.all((0 <= a) & (a < size)),
          'expected valid private row offsets')
    return a.astype(np.int64, copy=False)


def mask(sample, size):
    selected = np.zeros(size, dtype=bool)
    selected[sample] = True
    return selected


def buckets(catalog, candidate):
    by_group = defaultdict(list)
    for i in np.flatnonzero(candidate):
        by_group[int(catalog[i])].append(i)
    return by_group


def group_sample(by_group, count, seed):
    rng = np.random.default_rng(seed)
    check(len(by_group) >= count, 'too few eligible catalog groups')
    chosen = rng.permutation(sorted(by_group))[:count]
    return np.asarray([rng.choice(by_group[key]) for key in chosen], dtype=np.int64)


def projection_queries(values):
    """Follow the group split recorded by the archived projection runner."""
    _, code = np.unique(values, return_inverse=True)
    rng = np.random.default_rng(0)
    n = int(code.max()) + 1
    order = rng.permutation(n)
    test_ids = order[int(.7 * n) + int(.15 * n):]
    eligible = np.flatnonzero(np.isin(code, test_ids) & (np.bincount(code)[code] > 1))
    return rng.choice(eligible, min(100, len(eligible)), replace=False)


def history(cache, original, gallery_meta, labels, catalog, x, earlier, extra_history):
    size = len(labels)
    positive = np.bincount(labels[:, 0])[labels[:, 0]] > 1
    coarse_positive = np.bincount(labels[:, 1])[labels[:, 1]] > 1
    archived = rows(original['inst'], size)
    check(len(np.unique(archived)) == 1000, 'unexpected original query list')
    sources = {'original': archived}

    x_digest = sha256(x).hexdigest()
    label_digests = [sha256(np.ascontiguousarray(col)).hexdigest() for col in labels.T]
    for mode in ('fresh', 'outside', 'repeat', 'within'):
        doc = read(cache / f'{mode}_{CELL}/protocol.json')
        check(doc['embedding_sha256'] == x_digest and doc['group_order_sha256'] == label_digests,
              f'{mode} protocol differs from the private CLIP cache')
        split = doc['query_indices_private']
        if mode == 'fresh':
            check(np.array_equal(archived, earlier['calibration']) and
                  all(np.array_equal(earlier[p], split[p]) for p in PARTS),
                  'earlier workload differs from the original fresh protocol')
        sources[f'hnsw_{mode}'] = np.concatenate([rows(split[p], size) for p in PARTS])

    fresh = mask(sources['hnsw_fresh'], size)
    sources['adjacent'] = np.random.default_rng(20261236).permutation(
        np.flatnonzero(positive & coarse_positive & ~fresh))[:1000]

    old_candidates = buckets(catalog, positive & ~mask(archived, size))
    sources['external_exact'] = np.unique(np.concatenate([
        group_sample(old_candidates, 2000, seed) for seed in range(20261223, 20261233)]))

    # Also avoid known older In-shop experiments, including source views of
    # synthetic copy queries regenerated from the verified builder seed.
    rng = np.random.default_rng(original['seed'])
    check(np.array_equal(np.sort(rng.choice(np.flatnonzero(positive), 1000, replace=False)),
                         archived), 'cannot reconstruct original builder query sample')
    sources['copy_source_views'] = rng.choice(size, 1000, replace=False)
    sources['legacy_scale'] = np.random.default_rng(20261106).permutation(size)[:1000]
    for n in (300, 500):
        sources[f'legacy_system_{n}'] = np.random.default_rng(0).choice(
            np.flatnonzero(positive), n, replace=False)
    sources['legacy_projection'] = np.unique(np.concatenate([
        projection_queries([r[key] for r in gallery_meta]) for key in ('ent', 'cat')]))

    for i, path in enumerate(extra_history):
        sources[f'additional_private_history_{i + 1}'] = rows(read(path)['rows'], size)
    previous = np.unique(np.concatenate(list(sources.values())))
    return previous, {k: len(np.unique(v)) for k, v in sources.items()}


def prepare(cache, source, out, extra_history):
    metadata = cache / 'cache/sb/inshop'
    with (metadata / 'gallery.jsonl').open(encoding='utf-8') as f:
        gallery_meta = [json.loads(line) for line in f]
    check(all(r['i'] == i for i, r in enumerate(gallery_meta)), 'manifest row order changed')
    labels = np.column_stack([codes(r[key] for r in gallery_meta) for key in ('ent', 'cat')])
    catalog = codes(r['catalog'] for r in gallery_meta)
    size = len(labels)
    check((size, len(np.unique(labels[:, 0])), len(np.unique(labels[:, 1]))) == (52591, 12995, 23),
          'expected the validated In-shop manifest')
    check(len(np.unique(np.column_stack((labels[:, 0], catalog)), axis=0)) == 12995,
          'fine group spans multiple catalog IDs')
    cache_file = cache / 'outputs/diag/spectral_budget/emb' / f'{CELL}.npy'
    with np.load(source, allow_pickle=False) as earlier:
        x = np.load(cache_file, allow_pickle=False, mmap_mode='r')
        check(x.shape == (size, 768) and x.dtype == np.float32 and np.isfinite(x).all(),
              'expected finite cached CLIP vectors')
        check(np.array_equal(earlier['gallery'], np.arange(size)) and
              np.array_equal(earlier['labels'], labels) and
              sha256(earlier['x']).digest() == sha256(x).digest(), 'earlier workload does not match cache')
        previous, source_counts = history(cache, read(metadata / 'queries.json'), gallery_meta,
                                          labels, catalog, x, earlier, extra_history)

    distinct_vectors = len({sha256(vector).digest() for vector in x})
    check(distinct_vectors == size, 'byte-identical cached vectors require a duplicate policy')
    positive = np.bincount(labels[:, 0])[labels[:, 0]] > 1
    candidates = positive & ~mask(previous, size)
    by_group = buckets(catalog, candidates)
    query = group_sample(by_group, sum(SIZES), SEED)
    kept = np.flatnonzero(~mask(query, size))
    query_groups = catalog[query]
    check(len(np.unique(query_groups)) == len(query) == sum(SIZES), 'query groups overlap')
    check(not np.intersect1d(query, previous).size and not np.intersect1d(kept, query).size,
          'query rows overlap history or gallery')
    check(len(kept) + len(query) == size, 'gallery and queries do not partition the original rows')
    positives = np.column_stack([np.bincount(col[kept], minlength=col.max() + 1)[col[query]]
                                 for col in labels.T])
    check((positives > 0).all(), 'a query has no enrolled match')

    cut = np.cumsum(SIZES)[:-1]
    split = dict(zip(PARTS, np.split(query, cut), strict=True))
    counts = {}
    for part, q, p in zip(PARTS, split.values(), np.split(positives, cut), strict=True):
        counts[part] = dict(rows=len(q), numeric_catalog_groups=len(np.unique(catalog[q])),
                            categories=len(np.unique(labels[q, 1])),
                            min_gallery_positives=p.min(axis=0).tolist(),
                            median_gallery_positives=np.median(p, axis=0).tolist())
    report = dict(seed=SEED, source_rows=size, feature_dimension=x.shape[1], indexed_rows=len(kept),
                  distinct_cached_vectors=distinct_vectors, previous_query_rows=len(previous),
                  history_rows_by_source=source_counts, candidate_rows=int(candidates.sum()),
                  candidate_numeric_catalog_groups=len(by_group),
                  query_groups_shared_across_parts=0, previous_query_rows_reused=0,
                  query_rows_in_gallery=0, label_order=['fine', 'category'], parts=counts)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'split.private.npz').open('xb') as f:
        np.savez(f, gallery=kept, **split)
    (out / 'sample.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path, help='original private measurement root')
    parser.add_argument('--source', required=True, type=Path, help='earlier private In-shop workload')
    parser.add_argument('--out', required=True, type=Path, help='new directory for the split and audit')
    parser.add_argument('--extra-history', action='append', type=Path, default=[],
                        help='optional private JSON file containing a rows array')
    args = parser.parse_args()
    prepare(args.cache, args.source, args.out, args.extra_history)
