# Four-layout HNSW remeasurement

The four layouts are Fixed, Prefix, Packed and Split. Fixed uses one width for both tasks. Prefix uses a wider graph and scores a shorter normalized prefix for one task. Packed stores an extra short vector array and reuses the graph. Split stores a separate graph and vector array for each width. All four use the same native search implementation.

## Build the native runner

The Python benchmark requirements pin NumPy and Faiss. For native measurements use a C++20 compiler, the Faiss 1.15.1 source headers and a matching shared library with C++ symbols. Use the same Faiss build for Python and the native library. On Linux, substitute the actual Faiss paths in the second command.

```sh
python -m pip install -r requirements-benchmark.txt
python -B benchmark/build_prefix.py --headers /path/to/faiss-1.15.1 \
  --library /path/to/libfaiss.so --mixed --out native
```

Faiss is an MIT-licensed dependency and its source and binaries are distributed by its maintainers. [Faiss 1.15.1 source](https://github.com/facebookresearch/faiss/tree/v1.15.1) · [Faiss license](https://github.com/facebookresearch/faiss/blob/v1.15.1/LICENSE)

To exercise the four-layout code with generated vectors, run the one-build pilot on the measurement host. Use a logical CPU within the launch affinity for `--cpu`.

```sh
python -B benchmark/run_inshop.py pilot --cpu 0 --lib native/mixed.so --out inshop-pilot
```

## Remeasure the original protocol with authorized inputs

The historical run requires an authorized row-aligned 768-dimensional CLIP ViT-L/14 feature workload with fine and category labels. Recreating the original split also requires the matching gallery manifest, CLIP cache, original study query list, and earlier HNSW protocol files. Those inputs and the private split offsets require separate access. See the dataset provider’s terms for use of the images and derived material. [DeepFashion In-shop retrieval](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html) · [DeepFashion release agreement](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/DeepFashionAgreement.pdf)

```sh
python -B benchmark/prepare_inshop.py --cache PRIVATE_MEASUREMENT_ROOT \
  --source CLIP_INSHOP.npz --out PRIVATE_SPLIT_DIR
python -B benchmark/run_inshop.py measure --cpu 55 --lib native/mixed.so \
  --source CLIP_INSHOP.npz --split PRIVATE_SPLIT_DIR/split.private.npz \
  --sample PRIVATE_SPLIT_DIR/sample.json --out inshop-observations
python -B benchmark/run_inshop.py replay --source inshop-observations \
  --out inshop-replay.json
```

For the reported Linux measurement, the build process was restricted to logical CPUs 50–55 on one Intel Xeon Platinum 8358P socket and the single timed search thread was pinned to logical CPU 55. The frozen protocol records CPU 8 as the default. Adapt the affinity to the measurement host and record the actual CPU, build of Faiss and launch settings. Search timings cover projected queries, graph traversal and the returned index positions. They exclude encoding, PCA, routing, I/O and network time. [Frozen In-shop protocol](benchmark/INSHOP_PROTOCOL.md)

The measurement uses 50,091 gallery images and calibration, tuning and acceptance samples of 1,000, 500 and 1,000 views. Query products are disjoint across those three samples. Each layout is tuned under serialized footprint caps of 70, 80 and 100 MB. The absolute quality policy sets one mAP@10 floor per task using calibration. The relative policy requires 95% of each task’s exact full-width score on the same sample. The runner freezes choices before acceptance, where it measures each finalist under the two quality policies at 10% and 50% fine-task traffic. Test requests follow paired rounds with reversed execution order.

To regenerate the four aggregate tables from an authorized full observation directory, use the included analysis module.

```sh
python -B -c "import sys; from pathlib import Path; sys.path.insert(0, 'benchmark'); from inshop_analysis import analyze; analyze(Path('inshop-observations'), Path('inshop-tables'))"
```
