# Phase 11B — expanded temporal supervision

## Protocol and cache

Scope: the twenty existing DHF1K development sources, not the entire official dataset. All eligible adjacent original-frame pairs are cached, including unreviewed detector candidates. Labels, event exclusions and reliability are policies applied **on read**; no flow is estimated between distinct sources across a stitch. No assumed original single-shot ground truth. Source-specific candidate JSONs distinguish fixed Phase 7 ContentDetector and AdaptiveDetector settings; only adaptive candidates exclude pairs in the detector comparison. Training originals are screened separately with those same defaults. For stitched inputs, consult the stored candidates on the actual edited sequence. Inserted-only excludes the known construction cut; if an adaptive event were missed, the non-corresponding source pair would be unavailable, not a zero-error pair.

[Manifest inventory](../outputs/metrics/temporal_consistency/expanded/inventory.json): 8,737 train + 2,882 validation original adjacent pairs. Stitched train: 3,560 within-segment occurrences from 3,009 distinct pairs plus 20 structural exclusions. Stitched validation: 1,780 occurrences from 1,157 distinct pairs plus 10 structural exclusions. The source split is checked before resolving original indices. Repeated references are not independent samples.

[Version 2 store](../src/preprocessing/expanded_flow.py) saves both unpadded 180×320×2 float32 displacements (estimation pixels, not native units) in an uncompressed NPZ. Original source SHA-256, split, previous/current index, native geometry, weights digest, preprocessing and restore recipe identify each pair. ZIP CRC, metadata, dtype, shape and finiteness are checked on load. Restore each field bilinearly with OpenCV and scale dx by W/320, dy by H/180. No quantization. Reuse all 57 valid Phase 11A native pairs **in place** rather than attempting to invert interpolation. The old cache, evaluations and smoke checkpoint remain separate. Verified sequential decoding advances from a single seek per missing run; keep the preceding RGB frame, hash the source once per store and load RAFT once per process. Publish complete pairs atomically from a same-directory temporary file (no-clobber hard link for concurrent writers). On resume a published file must pass checks or generation raises; missing files are never represented by zero flow.

[Measured pilot](../outputs/metrics/temporal_consistency/expanded/pilot.json): original 001 frames 1–41, 40 new files totaling 36,948,732 bytes (923,718/pair on average vs ~3.69 MB native). Wall 64.20 s, bidirectional RAFT 60.83 s, decoding/lookup 0.16 s, writing/readback verification plus pilot mask checks 3.18 s. Observed process peak working set during pilot ~402 MiB (Windows; includes model, not additional memory per pair). Mean reliable fraction 95.63%. Resume 0.90 s, 40 reused, zero inference. Linear projection ~5.15 h and ~10.68 GB new storage for 11,562 compact pairs; actual time depends on CPU load. C: initially had 258.34 GiB free. True RAFT compact estimates on genuine pairs 441:206→207 and 641:1→2 compared with Phase 11A files after restoration: maximum component difference 0 native pixels, zero mask disagreements and zero difference in frozen temporal metric (source human density on train, cached prediction on validation). Acceptance thresholds: ≤1e−5 px, no mask disagreement, ≤1e−12 metric difference.

## Evaluation and training interface

Use the unchanged [11A reliability and metric definition](TEMPORAL_CONSISTENCY.md): bilinear backward warp in native pixels, unit-mass densities, mean absolute probability/pixel on reliable targets. Compare variants on identical masks; no new saliency predictions and no claim about a jointly trained model. Macro = mean of valid per-video means; pair-weighted = sum of valid per-pair scores / eligible count, not pooled pixels. Original validation reports both unscreened and adaptive-candidate-excluded measurements (no oracle annotation). Stitched reports inserted-only and adaptive separately. Pair 90→91 is never valid. Pre = target ≤90; post = previous ≥91. First N = target 91 through 90+N inclusive (so N−1 within-shot pairs). Late = previous ≥120; unverified natural transitions may remain. Reused windows and sources prevent naive independent-pair uncertainty claims.

The split-scoped FlowStore.sequence yields original chronological indices and B2HW forward/backward tensors with B1HW reliability masks. Structural and requested event exclusions are explicit, missing caches raise. Training-only training_batch gathers eligible adjacent indices relative to one clip and returns stacked backward fields, masks, and eligible/excluded/invalid counts or lists. Stack five offset-stream outputs by original frame key with ordered_predictions; reject duplicates, gaps and stride-five pairs. Select previous/current rows using returned indices. For bounded memory, batch small fixed-length clips separately, then reduce only nonempty pair losses; retain per-clip event/state boundaries and detached warm-up context. No validation source is accepted by this training path.

Gradient study: fixed first three training original IDs (targets 16–20, advance only to avoid adaptive candidates), first three training edits (targets 91–95). Warm up each offset on two preceding samples; no optimizer. Probe separate derivatives of supervised KL and native-pixel-count-scaled temporal MAE for gate parameters and the DHF1K-specific output projection. The projection can require gradients for diagnostics without changing its weights. Ratio = 0.01 × ||grad temporal|| / ||grad KL||, not a fraction of the gradient of a sum. Measure cosine to distinguish reinforcing and opposing directions.

## Reproduction / resume

Use the existing isolated CPU Torch environment (add pandas==2.2.3 for numeric tables; core environment unchanged). From repository root, with FFmpeg on PATH:

~~~powershell
.\.venv\Scripts\python.exe -m scripts.expanded_candidates
$py='.\.venv-unisal\Scripts\python.exe'
& $py -m scripts.expand_flow
# Optional limited generation: --split train --ids 001 041 --start 11 --end 31
& $py -m scripts.expanded_gradients
& $py -m scripts.evaluate_expanded_flow
& $py -m scripts.plot_expanded_flow
.\.venv\Scripts\python.exe -m pytest -q
& $py -m pytest -q tests/test_flow_expansion.py tests/test_phase11_flow.py tests/test_gate_integration.py tests/test_unisal_baseline.py
~~~

The same generation command resumes an interrupted run. No official UNISAL modifications or deployment-time RAFT. The [expanded result directory](../outputs/metrics/temporal_consistency/expanded/) is distinct from frozen Phase 11A outputs.

## Train-only feasibility and weighting

Six five-target probes, four valid adjacent pairs each. Mean backward motion spanned 0.42–7.35 native pixels and reliable coverage 86.1–99.2%. At coefficient 0.01, gate temporal/KL norm ratios (percent) were 0.0584, 0.1011, 0.1944 on original 001/041/081 and 0.0321, 0.0760, 1.2783 on edits train_01/02/03. Readout ratios were 0.1483, 0.0568, 0.1310, 0.1282, 0.1995, 0.1699%. [Losses, individual norms and cosines](../outputs/metrics/temporal_consistency/expanded/gradients.json). No optimizer step or validation selection. Large ratios can reflect small supervised gradients, not unusually useful temporal gradients. Gradients on the three-scalar gate were nearly opposite to supervised gradients on all three original probes and train_03, aligned on train_01 and train_02. This shows a gate signal, not that training only the gate suffices.

**Phase 13 candidate, not an optimized coefficient:** start with KL warm-up, then ramp the coefficient on HW-scaled MAE. For an initial 1% median gate-gradient target, the six-clip median ratio at 0.01 is about 0.089%; a nominal coefficient near 0.11 is a train-only starting estimate. Do not blindly multiply the coefficient when supervised gradients are near zero: cap each update's temporal contribution (e.g. at 5% of the supervised norm), skip empty masks, and monitor signed alignment, accuracy and recovery separately. Compare gate-only to gate plus the small DHF1K output projection while keeping the backbone frozen. Unfreezing is an ablation to test, not an established improvement. Re-estimate scaling on more training sources before locking the Phase 13 runs.

Adaptive screening flagged training frames 361:343 and 561:529; validation 641:247,368 and 681:409,752. Content candidates are recorded separately, not silently merged into the adaptive policy. All are unreviewed. Native and compact records use one-based original pairs even when the consumer is a stitched edit. Runs on disjoint source groups can share the store; do not sum overlapping worker wall intervals as elapsed laptop runtime. Long wall intervals can include time when the host was not actively computing.

Software checks: full core suite 61 passed, 4 isolated modules skipped; selected PyTorch/RAFT/UNISAL suites 16 passed with one upstream warning. Original UNISAL clean at 7f8ca1a7ecb3dbc1bf7fca837cb6186a85ac27d9; weights SHA-256 4a9157411f1741d588b15670d15295e998805648b8b6348599fe447298338481. No changes to the Phase 11A evaluation or artifacts.

Historical Phase 11B power-limited checkpoint (2026-12-26T22:58:06.3733527+05:30): 6380/11,619 original pairs present (6323 compact, 57 retained; 5239 remaining). Windows reported 6% discharging and 7 minutes estimated runtime; full-set scores unavailable. Workers may continue while awake. Do not start a duplicate run. After interruption resume via the expansion protocol; evaluate, plot, then run scripts.summarize_flow_expansion. Six genuine training gradient probes completed; core 61 passed, 4 skips; pretrained integration 16 passed. Phase 11B WARNING, not PASS.

## Final verification ? PASS (27 December 2026)

The final source-key inventory exactly matched every expected (partition, original ID, previous/current frame) from the validated DHF1K manifest. Zero missing, unexpected or overlapping keys. Train 8,737; validation 2,882. All 11,619 keys are available: 11,562 compact (10,680,182,908 bytes) and 57 retained native (210,316,384 bytes); total **10,890,499,292 bytes**. The 5,340 non-cut stitched occurrences reuse 4,166 unique original pairs. No new field spans any of the 30 inserted cuts.

Recorded time is not processor time. The 39 completed source log entries sum to 60,200.16 s inside estimation calls and 60,633.96 s worker wall time. The separate 40-pair pilot recorded 60.83 s inference / 64.20 s wall and 0.90 s for resume verification. Timers include standby; worker intervals overlap and interrupted source runs have no final log row. Consequently neither sum is active laptop runtime or exact end-to-end compute cost. The pilot report (17:25 IST) to final generation log (23:52 IST) spans about 6 h 27 min, excluding initial setup/pilot; the final coverage report was written at 00:01 IST. The final sequential pass alone recorded 2607.78 s estimation / 2726.45 s source wall.

All errors below are mean absolute probability per native pixel **multiplied by one million**. The ten edits have the same eligible pair counts, so macro and pair-weighted means agree. Both cutoff policies selected the same pairs and both hard-reset variants yielded identical scores.

| Edit | Reliable % | Continuous | Hard oracle = detector | Fixed soft |
|---|---:|---:|---:|---:|
| validation_01 | 88.41 | 0.51075 | 0.48643 | 0.49607 |
| validation_02 | 88.47 | 0.57088 | 0.58577 | 0.58080 |
| validation_03 | 90.67 | 0.34390 | 0.35940 | 0.34780 |
| validation_04 | 86.93 | 0.79320 | 0.80699 | 0.79252 |
| validation_05 | 97.83 | 0.15246 | 0.14917 | 0.14998 |
| validation_06 | 89.98 | 0.32235 | 0.33193 | 0.32264 |
| validation_07 | 89.42 | 0.38719 | 0.43964 | 0.41057 |
| validation_08 | 98.14 | 0.28722 | 0.28720 | 0.28524 |
| validation_09 | 80.57 | 0.82288 | 0.77474 | 0.79138 |
| validation_10 | 96.09 | 0.37436 | 0.37861 | 0.37336 |

| Stitched window | Eligible | Reliable % | Continuous | Hard (both) | Soft |
|---|---:|---:|---:|---:|---:|
| whole | 1780 | 90.65 | 0.45652 | 0.45999 | 0.45503 |
| pre | 890 | 94.46 | 0.32106 | 0.32106 | 0.32106 |
| post | 890 | 86.84 | 0.59198 | 0.59892 | 0.58901 |
| first_5 | 40 | 88.12 | 0.52678 | 0.50307 | 0.48240 |
| first_15 | 140 | 88.37 | 0.65820 | 0.64126 | 0.62116 |
| first_30 | 290 | 87.63 | 0.58535 | 0.59767 | 0.57196 |
| late | 600 | 86.46 | 0.59519 | 0.59952 | 0.59725 |

Whole stitched: 1,790 candidate occurrences per policy, 10 excluded, 0 invalid or unavailable. Hard reset is better on the frozen near-cut subset but slightly worse than continuous on whole edits. The slight whole-edit advantage for soft reset is descriptive, not a significance or trained-model claim.

| Original | All pairs / screened pairs | Continuous, all | Continuous, adaptive | Reliable %, all / adaptive |
|---|---:|---:|---:|---:|
| 601 | 738 / 738 | 0.11059 | 0.11059 | 97.73 / 97.73 |
| 621 | 413 / 413 | 0.19953 | 0.19953 | 98.33 / 98.33 |
| 641 | 419 / 417 | 0.55182 | 0.54223 | 93.78 / 94.13 |
| 661 | 464 / 464 | 0.46027 | 0.46027 | 83.38 / 83.38 |
| 681 | 848 / 846 | 0.84576 | 0.84491 | 81.77 / 81.79 |
| macro | 2882 / 2878 | 0.43359 | 0.43150 | 91.00 / 91.07 |
| weighted | 2882 / 2878 | 0.46010 | 0.45813 | 90.23 / 90.29 |

All four original adaptive exclusions are unreviewed candidates; no unavailable/invalid pairs. No hard/soft original predictions were requested. All 60 Phase 11A eligible short-window scores matched exactly for all variants. Six final plots decoded successfully; the seventh PNG is a historical partial-coverage snapshot. The prior 61-test core and 16-test isolated results remain applicable. Final targeted verification exercised compact identity/integrity and sequential decode/source reuse without invoking RAFT or training.

[Final inventory and short-window regression](../outputs/metrics/temporal_consistency/expanded/coverage.json) ? [per-video results](../outputs/metrics/temporal_consistency/expanded/per_video.csv) ? [policy and window aggregates](../outputs/metrics/temporal_consistency/expanded/aggregates.csv) ? [plots](../outputs/plots/temporal_consistency/expanded/). The live checkpoint and earlier WARNING are historical, not final status.
