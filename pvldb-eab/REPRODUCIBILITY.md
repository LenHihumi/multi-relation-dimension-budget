# Reproducibility coverage

The [synthetic benchmark](SYNTHETIC_DEMO.md) exercises calibration, tuning, layout selection and held-out acceptance. It builds both HNSW and IVF-Flat with Faiss. Its exact reference scores and measured latencies come from generated vectors. Readers with authorized inputs can use the same runner for the fixed-width versus split comparison.

## Manuscript studies

| Study | Protocol |
| --- | --- |
| Exact width and response-curve analysis | Score the same exact rankings at each PCA width under each relevance criterion. Reference each task to its own exact full-width mAP@10. Record whether the first predicted crossing meets the target on the measured grid. |
| Width proposal and fallback | Use disjoint proposal, fallback and final-acceptance sets of 400, 300 and 300 queries. Test the proposal on the fallback set, followed by permitted wider widths and then any remaining smaller widths. Freeze the first width to pass and score it on the final set. |
| Fixed-width HNSW comparisons | In paired rounds, replay matched mixed requests and compare a shared graph with separate graphs. Require both choices to meet the relevant quality floors and record serialized bytes with the latency results. |
| Four-layout In-shop investigation | Tune fixed-width, prefix, packed-row and split HNSW layouts under common byte caps. Use relative or fixed absolute per-task quality requirements, freeze winners and check held-out views with paired timing. |

The complete empirical package requires versioned source and input instructions, query split definitions, measurement records, and replay steps for every retained study. This preview excludes empirical inputs and observations. Obtain image datasets and model files through their original providers under the applicable terms. The licenses in this directory cover the authors' original contributions.
