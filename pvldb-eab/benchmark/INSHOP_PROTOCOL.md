# In-shop four-layout holdout protocol

Use the private CLIP ViT-L/14 cache with split seed `20261281`. The 1,000 calibration, 500 tuning and 1,000 acceptance views use mutually disjoint numeric catalog groups. The gallery contains 50,091 other views and supplies all rows for PCA fitting and HNSW construction. The two tasks score fine-label and category relevance with mAP@10. Queries start as normalized projected vectors. Native timings cover HNSW traversal and returning the ten index positions. They exclude encoding, PCA, routing, network and loading time. The native kernel performs 50 untimed warm-up calls before each timed stream.

The four layouts are Fixed (one width, one graph), Prefix (wide graph and vectors with one float32 inverse norm per gallery row for the short route), Packed (wide graph and vectors with a second float32 vector array for the short route), and Split (one graph and vector array at each width). Use these widths and search settings.

| Parameter | Values |
|---|---|
| Fixed widths | 128, 160, 192, 224, 258, 320 |
| Wide widths for the other layouts | 192, 224, 258 |
| Short widths for the other layouts | 64, 80, 112, each below the paired wide width |
| `efSearch` | 16, 32, 64, independently for both tasks |
| Serialized footprint caps | 70,000,000; 80,000,000; 100,000,000 bytes |
| Fine requests | 10%, 50% |
| Latency quantiles | p50, p95 |

Track the serialized bytes of each HNSW graph including its wide vectors. Add the implied short-route bytes for Prefix or Packed and the serialized short graph plus vectors for Split. Account for only the deployed layout, even though the experiment stores multiple candidate indexes in memory. Measure exact projected and full-width quality in each phase. Exact projected quality is a control. Threshold policies apply to the delivered ANN quality.

Policy A requires 95% of the same-phase full-width exact mAP on each task. Policy B uses the absolute floors set to 95% of fine-label and 97% of category full-width exact calibration mAP, fixed for tuning and acceptance. The policies illustrate sensitivity to requirements. Both floors must pass for a candidate to be eligible. Time every arm passing the tuning floor under at least one policy and fitting at least one cap. An arm means one choice of layout, widths and both search efforts.

Run three HNSW builds with `M=32`, `efConstruction=200` and six build threads. The historical In-shop insertion-order seed is `20261237` plus the build slot. Use a single search thread and pin it to logical CPU 8 when available. Use the historical schedule and request seeds `20261240` and `20261243` plus documented build, phase and round-pair offsets. Each adjacent round pair replays the same request stream and reverses the arm order. Every arm in a round receives the same chronological sequence of query slots and task types. Use four tuning rounds and six acceptance rounds per mix. Choose each build's winners on the median of the four per-round tuning quantiles. Ties resolve by serialized bytes, both widths, both efforts and then the candidate slot. Select separately by layout, cap, policy, traffic mix and quantile. Mark a missing qualifying layout as infeasible. Identify the best single graph from Fixed, Prefix and Packed by the same rule.

Freeze all three builds' choices before scoring the acceptance holdout. Evaluate the frozen finalists under both quality policies and time their union separately for each traffic mix. Report individual builds and the two request strata. Report mixed latency, per-stratum latency, and Split's paired latency difference versus the selected single graph when both pass acceptance. Eligible test arms need both acceptance floors. Keep all failed gate results visible. An empty feasible set contributes no winner. Select no substitute after acceptance.

The runner independently renumbers views within each partition. Observations contain per-query AP by these anonymous slots, along with candidate slots, sample timings and chronological request schedules. It checks timed neighbor ranks against the untimed scores. Raw source identifiers, original row offsets, the query permutation map and retrieved neighbor IDs remain outside the saved observations.
