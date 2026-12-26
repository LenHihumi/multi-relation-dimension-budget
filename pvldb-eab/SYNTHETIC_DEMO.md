# Synthetic vector-index benchmark

This example compares a fixed-width index with two task-specific indexes using generated vectors and two crossing relevance partitions. Use a fresh 64-bit Python 3.12 environment and run these commands from this directory. The workload is generated in memory with a fixed seed. No dataset, model, compiler or GPU is needed.

```sh
python -m pip install -r requirements-benchmark.txt
python -B benchmark/test_benchmark.py
python -B benchmark/run.py --demo --threads 2 --builds 2 --rounds 4 --out trial
python -B scripts/audit_selection.py --run trial
python -B benchmark/results.py trial --out regenerated
```

The workload has 1,680 rows, including 1,296 index rows and three disjoint samples of 128 queries. Timings and the winning layout can vary across machines. Use a fresh output directory per run.

Read `trial/tables/outcomes.csv` by index family, percentage of requests for key 0, and latency percentile. A `single` or `split` result requires both layouts to meet both quality floors and a consistent latency advantage across builds. `mixed` includes ties and reversals. `failed` means a finalist missed a quality floor. `absent` means a layout had no eligible candidate. `trial/tables/finalists.csv` records widths, serialized bytes, tuning choices and quality gates. The search timings start from projected vectors.

## Measure a grid and check selected configurations

```sh
python -B benchmark/test_menu.py
python -B benchmark/measure_menu.py tune --demo --family hnsw --share 10 \
  --widths 12 24 32 --effort 16 16 --out screen
python -B benchmark/measure_menu.py check --demo --from-run screen \
  --pick fixed-24-24-16-16 split-12-24-16-16 --out checked
```

Open `screen/index.html` to inspect the tuning measurements. The page lets you specify separate quality limits for both tasks, a storage cap and latency limits. The `--pick` command uses the original tuning limits. To carry edited limits through to the check, export the selection from the page and replace `--pick` and its IDs with `--selection selection.json`. Inspect `checked/index.html` for the held-out measurements and any missed limits.

## Use your own authorized vectors

Pass `--input my.npz` instead of `--demo`. The input must load with `allow_pickle=False`. It contains an N-by-D float matrix `x` and four nonempty one-dimensional integer arrays of zero-based row numbers named `gallery`, `calibration`, `tuning`, and `test`. The three query sets must be disjoint. A query in the gallery excludes itself from its results. Include either `labels`, an N-by-2 matrix of complete integer or string group IDs, or `qrels`, unique integer triples `(key, query row, positive gallery row)` with key 0 or 1. Omitted judgments count as negatives. Each query needs at least one positive per key after self-removal, and the gallery needs at least 11 rows. The runner fits PCA on the gallery and normalizes each prefix.

```sh
python -B benchmark/run.py --input my.npz --widths 8 16 32 64 128 256 \
  --targets .95 .99 --shares 10 50 90 --cap 2 --out trial2
```

The target is relative to each key’s exact full-width mAP@10. Both layouts compete within `--cap` times the smallest eligible shared index file in their family and build. That cap describes deployed serialized index bytes. Trial indexes coexist in memory.

The standalone `benchmark/width_fallback.py` helper is available for callers that supply a width proposal, an ordered list of widths within budget and a callback that measures all applicable quality floors. Use a separate final acceptance set after this helper returns a choice.
