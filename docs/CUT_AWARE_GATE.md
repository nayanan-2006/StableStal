# Phase 10 · controlled recurrent-state suppression

## Integration and scope

[StableSal adapter](../src/saliency/stablesal_model.py) owns a private instance of the [unchanged baseline](./UNISAL_BASELINE.md). Official UNISAL.forward(x, target_size=None, h0=None, return_hidden=False, source="DHF1K", static=None) calls ConvGRU.forward(input_tensor, hidden=None); its sole ConvGRUCell.forward(x, h_tm1) updates one layer. The state returned per stream is a one-element list; the measured hidden tensor for the official preprocessing is [1,256,7,12]. A temporary forward pre-hook on the cell replaces only its previous hidden tensor; removal is guaranteed even on failure. The existing official forward still computes the residual, decoder, spatial smoothing and log-density. Inference uses exp and native unit-mass float32 output. Each adapter is for one caller at a time (the upstream model and hook are stateful). No upstream edits or extra CNN, no frozen-weight copies in gate checkpoints.

Each independent prediction call initializes five lists [None], one for each original frame offset. Blocks of at most 5×chunk frames advance each offset separately. A cut k is consumed when previous < k <= current; initial samples have no old state. Thus frame 91 reaches offsets 0..4 at 91..95 after 86..90. Multiple events in an interval are listed individually but trigger one suppression. A trace records previous, current, offset, crossed event indices, scalar gate and state shape. Oracle/soft use inserted events; detector reads only AdaptiveDetector candidates. The hard modes differ in event source, not network arithmetic. No cut input changes the output map directly.

[Gate](../src/saliency/cut_gate.py): g=sigmoid(w·z+b), h'=(1−g)h. z=[any interval event, maximum adjacent-frame visual change over the interval]. Visual change is mean absolute RGB difference of 32×18 area-downsampled adjacent frames divided by 255. Fixed transformation, no validation statistics. First/missing change has value zero. No adaptive score magnitude used: events are binary evidence, not calibrated probabilities. Initialize w=(2,0), b=−4; absent/present gates ≈0.018/0.119. In learned mode sigmoid is differentiable even when no event occurs. Continuous g=0; hard g=1 on events; diagnostic soft g=0.5 on oracle events only. Three trainable scalars; 3,714,872 frozen base parameters. The separate [opt-in EMA reset](../src/reframing/cut_reset.py) is not used for the neural comparison. Original Phase 6 smoothers are unchanged.

## Trainability and verification

Only train_01 (official train sources 201 and 441) was used for the Adam feasibility step. Offset-zero context: 76,81,86; detach at the truncation boundary, then score 91,96,101. Minimize mean per-frame KL(G||P) with genuine unit human densities and official log probabilities. Evaluation-mode batch normalization, frozen pretrained parameters, gradients through the gated state. No validation labels used for optimization. Initial KL 1.359479; gradient [0.018826,0.005632,0.021571], L2 0.029179. One step at 0.001 changed [2,0,−4] to [1.999,−0.001,−4.001]. Exact hash of all frozen parameters unchanged. Upstream refreshes its nonparameter dropout-mask buffer even in eval; dropout is disabled and this is not a learned weight change. Correct/missed/extra/shifted event plumbing exercised on actual training pixels, not a learned-robustness evaluation. [Checkpoint](../models/checkpoints/cut_gate_smoke.pt) is a one-step smoke artifact only.

A 95-frame genuine continuous-mode comparison to the frozen stitched baseline gave maximum absolute error 0 (tolerance 1e−7). The independent integration suite checks chunk equivalence, state isolation, valid maps, checkpoint round-trip and gradients. Complete core suite: 61 passed, 2 isolated modules skipped; UNISAL integration suite: 5 passed, one upstream meshgrid warning. Source checkpoint SHA-256 still matches Phase 5.

## Reproduction

From repository root; input datasets and caches are local. Validation generation checks complete maps and source/checkpoint hashes on resume. Outputs never target baseline directories.

~~~powershell
.\.venv-unisal\Scripts\python.exe -m scripts.run_cut_gate
.\.venv-unisal\Scripts\python.exe -m scripts.train_gate_smoke
.\.venv\Scripts\python.exe -m scripts.evaluate_cut_gate
.\.venv-unisal\Scripts\python.exe -m scripts.profile_cut_gate
.\.venv\Scripts\python.exe -m pytest -q
.\.venv-unisal\Scripts\python.exe -m pytest -q tests/test_gate_integration.py tests/test_unisal_baseline.py
~~~

[Predictions and per-frame event traces](../outputs/heatmaps/cut_gate/), [machine-readable results](../outputs/metrics/cut_gate/), [plots](../outputs/plots/cut_gate/). Windows 5/15/30 include the first N post-cut frames; inclusive recovery horizons are elapsed-frame thresholds, not the same indexing. Paired differences are variant minus continuous. Differences in recovery time are undefined when either member is censored. Conditional timing quantiles are not population estimates. Protocol and dependency limitations: [Phase 9](./EVALUATION_PROTOCOL.md).

## Measured paired results

All 30 variant/video runs completed separately (5,400 new maps), compared with 1,800 cached control maps. Frame-level audit checked every event and all five offsets. Maximum pre-event error: 0.0. All adaptive and oracle inputs matched; maximum hard-mode map difference: 0.0. Neither detector mode nor fixed soft mode is a trained gate.

| Mode | Window | CC | NSS | SIM | AUC-Judd |
|---|---|---:|---:|---:|---:|
| continuous | whole | 0.52972 | 3.42436 | 0.38778 | 0.92377 |
| continuous | 5 | 0.25784 | 1.30848 | 0.24994 | 0.84515 |
| continuous | 15 | 0.34740 | 1.87201 | 0.29747 | 0.87920 |
| continuous | 30 | 0.39566 | 2.17084 | 0.32547 | 0.89561 |
| oracle | whole | 0.53372 | 3.44689 | 0.38832 | 0.92476 |
| oracle | 5 | 0.34774 | 1.84865 | 0.25694 | 0.85700 |
| oracle | 15 | 0.40069 | 2.20020 | 0.30498 | 0.88688 |
| oracle | 30 | 0.41907 | 2.31073 | 0.32890 | 0.89987 |
| detector | whole | 0.53372 | 3.44689 | 0.38832 | 0.92476 |
| detector | 5 | 0.34774 | 1.84865 | 0.25694 | 0.85700 |
| detector | 15 | 0.40069 | 2.20020 | 0.30498 | 0.88688 |
| detector | 30 | 0.41907 | 2.31073 | 0.32890 | 0.89987 |
| soft | whole | 0.53307 | 3.44245 | 0.38907 | 0.92467 |
| soft | 5 | 0.32949 | 1.70913 | 0.26895 | 0.85481 |
| soft | 15 | 0.38897 | 2.11024 | 0.31130 | 0.88640 |
| soft | 30 | 0.41584 | 2.28385 | 0.33330 | 0.89991 |

| Mode | Endpoint | Observed / censored | Conditional median / P90 frames | By 5 / 15 / 30 elapsed |
|---|---|---|---|---|
| continuous | first | 8 / 2 | 7.5 / 14.2 | 40% / 70% / 80% |
| continuous | sustained | 6 / 4 | 9.5 / 11.5 | 20% / 60% / 60% |
| oracle | first | 9 / 1 | 0.0 / 3.2 | 80% / 90% / 90% |
| oracle | sustained | 7 / 3 | 0.0 / 6.6 | 60% / 70% / 70% |
| detector | first | 9 / 1 | 0.0 / 3.2 | 80% / 90% / 90% |
| detector | sustained | 7 / 3 | 0.0 / 6.6 | 60% / 70% / 70% |
| soft | first | 8 / 2 | 2.0 / 6.2 | 70% / 80% / 80% |
| soft | sustained | 6 / 4 | 2.5 / 8.5 | 50% / 60% / 60% |

| Edit | Continuous first / sustained | Hard (both) | Soft |
|---|---|---|---|
| validation_01 | 10 / 10 | 0 / 3 | 5 / 5 |
| validation_02 | 0 / 0 | 0 / 0 | 0 / 0 |
| validation_03 | censored / censored | 2 / censored | censored / censored |
| validation_04 | 13 / 13 | 8 / 12 | 9 / 12 |
| validation_05 | 5 / 9 | 0 / 0 | 0 / 0 |
| validation_06 | 17 / censored | 0 / 0 | 2 / censored |
| validation_07 | censored / censored | 2 / censored | 2 / censored |
| validation_08 | 10 / 10 | 0 / 0 | 5 / 5 |
| validation_09 | 2 / censored | censored / censored | censored / censored |
| validation_10 | 2 / 2 | 0 / 0 | 0 / 0 |

[Paired accuracy differences by window](../outputs/metrics/cut_gate/paired_accuracy.csv) and [per-edit recovery, censoring and differences](../outputs/metrics/cut_gate/paired_recovery.csv).

Measured four-thread laptop CPU prediction/export wall time (including IO and trace collection): oracle 258.7 s, detector 401.4 s, soft 258.0 s. Do not interpret these totals as gate-only overhead; one detector run had unusually high wall time. Separate 20-frame clip benchmark, median ms/frame over three timed passes after warm-up: official 132.56, continuous 130.20, oracle 127.71, soft 125.97, learned 128.36. [All timing samples and deltas](../outputs/metrics/cut_gate/overhead.json). These short runs include preprocessing and native output conversion. Timing noise can exceed incremental gate cost. Observed generator process peak working set during execution: 519.6 MiB (Windows; not gate-only memory or a mobile measurement).

This is a paired development experiment on ten edits reusing five sources. Recovery is an overlap proxy using gaze recorded on the source material, not a measurement of hidden-state contamination. Identical candidate lists cannot establish detector robustness; no validation evaluation of the minimally trained checkpoint or crop reset was performed. Future real-cut, missed/extra-event, dissolve and fast-motion evaluations remain open. No flow or boundary loss or Phase 11 work.
