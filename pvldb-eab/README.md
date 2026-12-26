# PVLDB EA&B artifact preview

**When Does a Second Vector Index Pay Off? A Benchmark with Per-Task Quality Floors**

This preview provides benchmark code and a synthetic workload for testing a physical design decision in a vector database. Given one vector column and two relevance criteria, tune a shared index and two task-specific indexes under the same serialized-byte budget. Freeze the choices on tuning queries, then check held-out quality and mixed-request latency.

- [Run the synthetic benchmark](SYNTHETIC_DEMO.md) or bring your own authorized vectors and relevance judgments.
- [Inspect the measured fallback helper](benchmark/width_fallback.py) and the [width selection protocol](WIDTH_FALLBACK_PROTOCOL.md) for checking a proposed width before final acceptance.
- [Build the four-layout HNSW runner](INSHOP_REMEASUREMENT.md) to exercise the In-shop measurement workflow with synthetic or authorized inputs.
- [See coverage and study protocols](REPRODUCIBILITY.md) for the distinction between this software preview and the full paper artifact.

The historical ICDE materials remain at the repository root. This preview contains software, usage instructions and study protocols. The empirical inputs and observations for the PVLDB manuscript are pending release. A run on the synthetic example demonstrates the workflow and does not reproduce the manuscript's empirical results.
