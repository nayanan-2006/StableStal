# Phase 11 — offline RAFT and temporal metric v1

**Scope:** real flow and gate-only training feasibility, not full training. No deployment dependency or modification to official UNISAL. [Phase 9 definitions](EVALUATION_PROTOCOL.md) remain unchanged; this version specifies the flow estimator, reliability rule, sampling window and aggregation used with its flow_error.

## Motion fields and cache

[Official TorchVision RAFT Small](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.optical_flow.raft_small.html), C_T_V2 (FlyingChairs + FlyingThings3D); [official checkpoint](https://download.pytorch.org/models/raft_small_C_T_V2-01064c6d.pth), 4,006,189 bytes, SHA-256 01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27. Existing Python 3.11 environment, torch 2.7.1+cpu, torchvision 0.22.1+cpu, four CPU threads. No package upgrades. 990,162 RAFT parameters. RGB uint8 frames, area-resize to 320×180, official transform to [-1,1], replicate-pad bottom to 184 (both dimensions divisible by eight and >=128). Use final update of 12 in eval/inference mode. Reverse inputs for backward flow; remove pad, bilinearly resize fields and multiply dx,dy by native/estimation width,height respectively.

Native float32 H×W×2 forward and backward fields, one file per original source/partition/adjacent one-based pair, not per stitched occurrence. Local metadata includes original video SHA-256, frame indices, dimensions, checkpoint identity, software versions and preprocessing. Validate before atomic publication and on cache reuse. Construction boundaries have no flow file. [Exact coverage and source mappings](../outputs/metrics/temporal_consistency/coverage/320x180/).

Cold genuine bidirectional smoke (train_01 frames 1,2): 0.9104 s excluding model loading, 3,686,400 uncompressed flow bytes/pair. At that rate 66 within-edit occurrences would need about 60 s and 243 MB before reuse. Actual cache: **57 distinct pairs**, 210,316,384 bytes including metadata, 45.16 s summed flow estimation (not end-to-end IO). Train: source 201 starts 277–281 and 441 starts 206–210. Validation distinct pairs per source: 601:3, 621:6, 641:16, 661:6, 681:16. All eleven selected edits cover frames 89–96; each has one pre-cut pair, five post-cut pairs and one excluded cut. Extra original training context in source 201 is not validation data. No full-dataset coverage claim.

## Geometry, reliability and loss

For current pixel p=(x,y), backward displacement B points to q=p+B(p) on the previous grid. Use bilinear grid_sample at (2qx/(W−1)−1,2qy/(H−1)−1), align_corners=True, zero padding; invalid/out-of-bounds targets excluded. Sample forward flow F at q. Accept finite correspondences only if ||B+F(q)||² <= 0.01(||B||²+||F(q)||²)+0.5 in native pixel units. Require in-bounds q and no nonfinite forward interpolation contributors. This is a reliability/occlusion proxy, not ground-truth occlusion. An event at the current frame invalidates the pair. Oracle policy uses inserted events; adaptive policy uses only detector candidates to classify cuts. If an unavailable source pair is not detector-flagged it is skipped as unavailable, never silently scored.

Unit-normalize each prediction over its native spatial grid. No saliency resize, Jacobian correction or post-warp renormalization. Compare current density to bilinear pullback of previous density on reliable pixels, mean absolute error per pair in probability/pixel; lower means closer motion consistency only. Mean over nonempty pairs for training; all-empty returns graph-connected zero and count zero, not a successful score. Flow and masks detached, gradients through both predictions. Evaluation uses the frozen independent NumPy implementation on identical masks across all four variants; equal-weight means over eligible pairs per video and over videos. Empty evaluation pairs are not assigned zero.

## Genuine validation results

Window 89–96 on validation_01 through validation_10. Per policy: 70 candidate transitions, **60 eligible, 10 cut-excluded, 0 otherwise skipped**. Oracle and AdaptiveDetector independently identified exactly the same cuts here. Hard variants had identical prediction maps in Phase 10. Errors below are multiplied by one million for readability; percentages refer to reliable target pixels on eligible pairs.

| Edit | Continuous | Hard (oracle / detector) | Soft | Valid % |
|---|---:|---:|---:|---:|
| 01 | .9551 | .6223 | .7901 | 89.82 |
| 02 | .7598 | .7196 | .7247 | 86.41 |
| 03 | .4435 | .4939 | .4153 | 89.63 |
| 04 | .8901 | .8843 | .8273 | 81.17 |
| 05 | .4879 | .4244 | .4482 | 98.70 |
| 06 | .4715 | .4939 | .4564 | 89.41 |
| 07 | .5642 | .9145 | .6793 | 78.49 |
| 08 | .6270 | .5665 | .5868 | 98.55 |
| 09 | 1.2771 | .6578 | .8905 | 88.50 |
| 10 | .5298 | .5044 | .4755 | 95.33 |
| Macro | .70059 | .62815 | .62940 | 89.60 |

[Per-pair scores](../outputs/metrics/temporal_consistency/pairs.csv), [per-video and macro scores](../outputs/metrics/temporal_consistency/summary.json), [genuine panels, exclusion and comparison](../outputs/plots/temporal_consistency/). No new saliency inference for validation. Source reuse, short cut-centred windows, low-resolution motion estimation and rejection of hard correspondences constrain interpretation; e.g. hard reset increased error on edit 07. No significance or mobile-speed claims.

## Gate-only feasibility

Only train_01. Separate truncated contexts 81/86 through 85/90 for the five offsets. Compute post-cut log densities for original frames 91..95 with intact autograd, stack in chronological order and compare adjacent pairs 91→92 through 94→95. Never apply adjacent flow to stride-five pairs. Pair 90→91 explicitly absent. Context before the gate is detached; both predictions in each temporal term retain gradients.

Adam, one step, LR .001, initial Phase 10 conservative gate. KL(G||P)=1.4275739; raw temporal L1=5.04608e−7. Since a uniform unit density is 1/(HW), use dimensionless temporal loss HW×L1=0.116262 and a small fixed coefficient .01: total 1.428737. Train-only gradient norms before weighting: KL .076836; scaled temporal .002469 (weighted .00002469); this step is dominated by supervised loss. Temporal gradients [0.00170992,0.00049809,0.00170992] were finite and nonzero. Gate [2,0,−4] → [1.999,−.001,−4.001]. All 3,714,872 frozen parameters retained their hash. [Smoke evidence](../outputs/metrics/temporal_consistency/training.json) and [one-step checkpoint](../models/checkpoints/temporal_smoke.pt). This is not validation evidence for a trained temporal model.

## Reproduce (PowerShell from repository root)

~~~powershell
$py='.\.venv-unisal\Scripts\python.exe'
& $py -m scripts.cache_optical_flow --id train_01 --split train --start 89 --end 96
& $py -m scripts.cache_optical_flow --id 201 --split train --start 277 --end 282
$ids=1..10 | ForEach-Object { 'validation_{0:d2}' -f $_ }
& $py -m scripts.cache_optical_flow --id $ids --split validation --start 89 --end 96
& $py -m scripts.evaluate_temporal
& $py -m scripts.train_temporal_smoke
& $py -m pytest -q tests/test_phase11_flow.py tests/test_gate_integration.py tests/test_unisal_baseline.py
.\.venv\Scripts\python.exe -m pytest -q
~~~

Core suite 61 passed, 3 environment-specific skips. Isolated integration suites 12 passed (one upstream meshgrid warning), including actual pretrained RAFT comparison against a cached training pair. CPU path verified. Cache CLI also accepts CUDA in a compatible externally provisioned environment; GPU performance unmeasured.
