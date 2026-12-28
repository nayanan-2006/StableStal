# UNISAL development baseline · protocol v1

[Metric definitions](./EVALUATION_PROTOCOL.md) · [upstream provenance](./UNISAL_BASELINE.md) · [machine-readable results](../outputs/metrics/baseline/summary.json)

| Validation population | Frames | Aggregation | CC | NSS | SIM | AUC-Judd |
|---|---:|---|---:|---:|---:|---:|
| Five original videos | 2887 | video macro | .52105 | 3.18931 | .38925 | .92404 |
| Same originals | 2887 | frame-weighted | .50857 | 3.14193 | .37514 | .92772 |
| Ten stitched videos | 1800 | macro = weighted (equal lengths) | .52972 | 3.42436 | .38778 | .92377 |

No frame exclusions for these four metrics. [Original rows](../outputs/metrics/baseline/original_validation/) and [stitched rows, recovery and trajectories](../outputs/metrics/baseline/stitched_validation/). The latter frames.csv uses SIM for current-reference similarity and old_sim for prior-reference similarity. Cut flags, source mapping and stimulus generation are in the [construction guide](./CUT_BLEED_DATASET.md).

All 1,800 [native probability maps](../outputs/heatmaps/unisal/stitched_validation/) were present. The resumable generator revalidated every map and verified source-video and checkpoint fingerprints instead of regenerating. The generating code passes each entire video once through the official wrapper, maintaining five stride-five states across 90→91 and resetting between videos. Summed saved CPU generation profiles: 258.53 s model, 12.39 s preprocessing, 286.06 s wall (excludes model construction). Upstream clean at 7f8ca1a7ecb3dbc1bf7fca837cb6186a85ac27d9; checkpoint hash matched the baseline record.

| Edit | First crossing (frames / ms) | Five-frame onset (frames / ms) |
|---|---:|---:|
| 01 | 10 / 333 | 10 / 333 |
| 02 | 0 / 0 | 0 / 0 |
| 03 | censored | censored |
| 04 | 13 / 433 | 13 / 433 |
| 05 | 5 / 167 | 9 / 300 |
| 06 | 17 / 567 | censored |
| 07 | censored | censored |
| 08 | 10 / 333 | 10 / 333 |
| 09 | 2 / 67 | censored |
| 10 | 2 / 67 | 2 / 67 |

First: 8 observed, 2 censored. Conditional median/P90 7.5/14.2 frames (250/473 ms). Sustained: 6 observed, 4 censored; conditional median/P90 9.5/11.5 frames (317/383 ms). By 5/15/30 elapsed frames: first 40/70/80%; sustained 20/60/60% of all edits. No edit crossed the prespecified weak-reference overlap threshold. Small conditional quantiles describe observed events only, not population recovery times.

| Method | Predicted / human mass (%) | Mean / max step* | Whole / within-segment jitter |
|---|---|---|---|
| Fixed | 74.13 / 77.66 | 0 / 0 | 0 / 0 |
| Raw | 83.97 / 84.00 | 6.39 / 113.9 | 11.15 / 10.86 |
| EMA .3 | 83.37 / 83.68 | 2.38 / 33.2 | 2.54 / 2.50 |

*Video macro means, including the mean of per-video maxima; step in native px/frame, jitter in px/frame². No reset at the cut. These are density measures, not subject coverage. [Plots](../outputs/plots/evaluation/) include every recovery curve and the first numbered example regardless of outcome.

## Reproduce

From repository root (PowerShell; run in order):

~~~powershell
.\.venv-unisal\Scripts\python.exe -m scripts.predict_stitches
.\.venv\Scripts\python.exe -m scripts.evaluate_baseline original_validation
.\.venv\Scripts\python.exe -m scripts.evaluate_baseline stitched_validation
.\.venv\Scripts\python.exe -m scripts.plot_evaluation
.\.venv\Scripts\python.exe -m pytest -q
~~~

Complete core suite: 58 passed, one isolated baseline-environment module skipped. No changes to the inference wrapper. These are development subsets with shared sources, not independent benchmarks. Stitched gaze labels describe original viewing, not measured responses to new edits. Boundary F1 and 95%-subject retention await independent masks; genuine flow error awaits aligned validated backward flow and occlusion/validity masks. Synthetic tests only for these interfaces. No training, significance, recovery mechanism or mobile-speed claim.
