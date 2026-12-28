# StableSal — phase tracker

## Phase 1: PASS — requirements analysis only

Reviewed both rendered proposal pages including the architecture and cut-bleed diagrams, and the full roadmap body, equations, ablation matrix, milestones and fallback table. Cross-checked the [requirements](./docs/PROJECT_REQUIREMENTS.md) against proposal §§1–5 and roadmap phases 1–16. Initially the workspace contained only the two references. No packages, datasets or weights installed/downloaded; no repository initialization, model implementation, benchmark or remote push.

| Environment check | Finding |
|---|---|
| OS / CPU | Windows 11 Home Single Language 10.0.26300; Intel Core Ultra 5 125H, 14 cores |
| Memory / disk | 15.44 GiB OS-visible RAM; approximately 288 GiB free on workspace drive C: at inspection |
| Python | Windows launcher lists 3.14 (default) and 3.12; no roadmap-preferred 3.10 or 3.11 registered |
| Virtual environments | None in workspace; no active VIRTUAL_ENV or CONDA_PREFIX. Not a machine-wide inventory. |
| Git / media | Git 2.53.0.windows.2 available; FFmpeg not found on PATH |
| Acceleration | Intel Arc Graphics is the only Windows-reported controller. No NVIDIA GPU detected; nvcc and nvidia-smi not on PATH. No local NVIDIA CUDA on detected hardware; PyTorch runtime not tested. |

## Phase 2: PASS — local CPU environment and repository

Installed per-user CPython 3.11.9 via WinGet from python.org, without adding Python to PATH or replacing the launcher. Python 3.14 remains the launcher default and 3.12 remains registered. Created the project .venv; upgraded pip to 26.3.1, setuptools to 84.2.1 and wheel to 0.48.0. Installed user-level Gyan FFmpeg Essentials via WinGet; ffmpeg and ffprobe both executed and reported 9.1.

The [core pins](./requirements.txt) record all nine installed direct dependencies. The [environment check](./scripts/check_environment.py) ran with .venv/Scripts/python.exe (64-bit Python 3.11.9): all nine imports, both executable version probes, required directories and YAML readability passed; exit 0, zero failed checks. pip check reported “No broken requirements found.” Fresh terminals inherit the WinGet user PATH.

Initialized local Git with no remote, created the requested directory layout and [default settings](./configs/default.yaml), and verified ignore rules on representative data, weights, videos, secrets and the venv. Both reference hashes match Phase 1. No Phase 2 blockers. Use local CPU for development and free Kaggle/Colab GPU sessions for later training. PyTorch, UNISAL, SAM 2, RAFT, TensorFlow, ONNX and CUDA setup remain deferred; no data or weights downloaded.

## Phase 3: PASS — streaming centre-crop baseline

Implemented FFprobe metadata and cadence checks, OpenCV frame iteration and preprocessing, reusable crop geometry, streaming H.264/yuv420p encoding, audio stream copy, validated no-clobber publication, CLI, synthetic fixture generator and pytest coverage. The full suite passed (14 tests), including frame order, VFR rejection, decoded audio equality and failure cleanup.

Both synthetic demonstrations were generated and processed via the CLI. Independent FFprobe decoded-frame counts:

| Fixture | Input → output | Frames in/out | FPS in/out | Video duration in/out | Audio in/out |
|---|---|---|---|---|---|
| engineering_tone | 320×180 → 720×1280 | 24/24 | 30000/1001 | 0.800800 s | AAC, start 0, duration 0.800792 s; identical decoded PCM SHA-256 |
| engineering_silent | 320×180 → 720×1280 | 24/24 | 24/1 | 1.000000 s | No stream in either file |

Sources are under data/raw; results are under outputs/videos with suffix _portrait.mp4. See the [README](./README.md) for reproduction and timing/format limitations. Local CPU only; these are engineering checks, not saliency metrics.

## Pending

Phases 8–16 have not started. Phase 4 real-data verification is complete; see the final entry below.

## Phase 4 initial attempt: WARNING — genuine annotated subset unavailable locally

Verified official dataset releases, terms and splits; see [acquisition notes](./docs/DATASET_SOURCES.md). The primary source exposes two bulk archives totaling about 7.38 GB. No individual annotated subset was listed. No media or annotation bytes downloaded. An extracted subset or approval for the bulk transfer is pending. No secondary dataset was substituted.

Created and ran the manifest builder and inspection CLI: zero DHF1K videos in every split, zero indexed frames and pairs, no plots. Missing/corrupt counts, source overlap and alignment on genuine data cannot be evaluated from an empty inventory. Implemented source-level validation, separate density/fixation handling and bounded RGB clip loading. Full pytest run: 24 passed (14 existing video tests and 10 synthetic dataset cases, including AVI decoding); these are software checks only. Phase 4 cannot pass until the real subset is inventoried, validated, loaded and visualized.
Acquisition follow-up: both official archives approved. Preflight found 301,974,872,064 bytes free. Drive returned HTTP 200 HTML virus-scan confirmation pages for both files; no RAR bytes acquired, no retries or extraction. Manual download links and destination are in the acquisition notes. No new tests or genuine validation; status remains WARNING.

## Phase 4 final: PASS — genuine DHF1K subset

Manual acquisition resolved the Drive confirmation blocker. Both original archives remain under data/raw/DHF1K/archives; full decompression succeeded. Exact sizes, local fingerprints and official annotation mapping are in [DATASET_SOURCES.md](./docs/DATASET_SOURCES.md).

| Official partition | Extracted source IDs | Decoded frames = density pairs = fixation maps |
|---|---|---:|
| Train | 001, 041, 081, 121, 161, 201, 241, 281, 321, 361, 401, 441, 481, 521, 561 | 8,752 |
| Validation | 601, 621, 641, 661, 681 | 2,887 |

The ignored inventory and manifest under data/processed/DHF1K cover all 20 requested sources (284–866 frames each). The existing parser validated all 11,639 decoded frames at 640×360: no excluded sources, missing annotations, duplicate IDs, source overlap or reported shape/index errors. No test sources used. The inspection CLI loaded three consecutive real annotated frames from 001 and 601 and saved RGB, density, overlay and fixation panels for both under outputs/plots. No parser changes. Complete software suite: 24 passed in 16.40 s, separate from the real-data validation. No outstanding Phase 4 blocker. Await explicit Phase 5 authorization.


## Phase 5: PASS — official pretrained UNISAL

Verified the clean official revision and bundled checkpoint, ran real CPU integration checks and audited all 2,887 saved probability maps on the five local validation videos. No source or frame gaps. Official inference parity, chunk equivalence, video reset and serialization checks passed. Core: 24 passed; baseline: 3 passed; pip check clean. Full-run profiles show 774.80 s model / 916.11 s end to end. See the [baseline report](./docs/UNISAL_BASELINE.md) for coverage, provenance, commands and limitations. Phase 6 has not started.


## Phase 6: PASS — independent reframing baselines

Reused all 2,887 cached UNISAL densities without rerunning validation inference. Rendered 15 complete 720×1280 H.264 portrait MP4s at 30 FPS and saved one-based trajectories, five comparison sheets and five trajectory plots. Independent full decoding verified 8,661 output frames, matching video duration, audio stream metadata and trajectory length/indices. EMA (alpha 0.3) lowered measured jitter relative to raw on all five videos; human density retention did not universally improve. See [methods and per-video results](./docs/REFRAMING_BASELINE.md).

Verified the new-video two-stage workflow on a 24-frame 30 FPS silent fixture with genuine pretrained inference, then core-only encoding. Complete core tests: 32 passed, one baseline-environment-only module skipped; no UNISAL wrapper or upstream changes. No mobile, subject-retention or cut-aware performance claims. No remaining Phase 6 blockers. Phase 7 awaits explicit authorization.


## Phase 7: PASS — shot detection and cut-event interface

Re-executed both installed PySceneDetect detectors on all 2,887 genuine validation frames and seven engineering fixtures. Every exported frame row, cut list and shot range matched the rerun, with readable timelines and candidate-pair sheets. Clear fixture cuts localized exactly at 25 and 49 where present. Full core suite: 45 passed, one isolated UNISAL module skipped. Genuine outputs contain 11 distinct candidate boundaries, not ground truth; all human reviews pending. See [results, timing and stride-five contract](./docs/SHOT_DETECTION.md). No UNISAL, crop-state, dataset or portrait-video changes. No Phase 7 blocker. Phase 8 requires explicit authorization.

## Phase 8 — PASS: controlled cut-bleed construction

Built 20 train and 10 development-validation videos from disjoint official DHF1K sources (seed 42). Verified all 5,400 stitched frames against decoded originals and audited all annotation mappings (4,207 distinct original frames). Thirty known edits at frame 91; correct/missed/extra/shifted variants stored separately. Both detectors evaluated: content 29/30 exact, adaptive 30/30; five other content candidates are unverified. Generated five plots. Core suite: 49 passed, 1 skipped in 29.66 s. Original gaze maps describe source footage, not viewers of the stitched sequence. [Methods, results and artifact links](docs/CUT_BLEED_DATASET.md). Phase 9 not started.

## Phase 9 — PASS: evaluation framework and baseline benchmark

Evaluated all 2,887 original and 1,800 stitched validation maps at native resolution without exclusions. Revalidated existing continuous-state generation caches (286.06 s recorded wall time) against source and checkpoint; no regeneration or model changes. First crossing on 8/10 edits, five-frame sustained onset on 6/10; censored samples retained. Three reframing methods scored; seven plots and machine-readable summaries saved. Full core suite: 58 passed, 1 skipped in 31.12 s. Genuine boundary, subject and flow evaluations deferred for missing independent assets. [Results and limitations](docs/BASELINE_EVALUATION.md). Phase 10 not started.

## Phase 10 — PASS: cut-aware recurrent suppression

Verified separate adapter at the actual ConvGRU cell, five-stream propagation and exact continuous parity on 95 real frames. Produced and audited 5,400 variant predictions against 1,800 cached controls, ten development edits, frozen metrics. Both hard modes sustained recovery on 7/10 vs continuous 6/10; oracle and AdaptiveDetector supplied identical events, soft 0.5 recovered 6/10. Edit 09 lost its temporary first crossing with both interventions. Confirmed finite nonzero gradients for all three gate parameters and an actual train-only Adam step with unchanged base parameters. Core 61 passed/2 isolated skips; pretrained suites 5 passed/1 upstream warning. [Report, timing, plots and limitations](docs/CUT_AWARE_GATE.md). Learned-gate efficacy, real-cut generalization and research-scale training not established. No Phase 11 work.

## Phase 11 — PASS: offline optical-flow temporal consistency

Verified official pretrained RAFT Small CPU inference and 57 unique native-resolution bidirectional caches (210,316,384 bytes). Ten validation edits: identical 60 eligible pairs per policy, 10 cut exclusions, no invalid pairs; mean reliable coverage 89.60%. Macro probability/pixel error: continuous 7.00587e-7; both hard variants 6.28155e-7; fixed soft 6.29403e-7. Train-only adjacent predictions from all five offsets gave finite nonzero temporal gradients and a verified Adam update; frozen weights unchanged. Core 61 passed, 3 skipped; PyTorch suites 12 passed. [Protocol, per-edit results, commands and limitations](docs/TEMPORAL_CONSISTENCY.md). Short windows only; learned-model validation, full training and boundary supervision not performed. Phase 12 not started.

## Phase 11B — expansion in progress
Compact pilot passed on 40 adjacent pairs, including resume with no recomputation. Genuine native/compact comparison on training and validation pairs matched exactly. Manifest target 11,619 original pairs; keep 57 Phase 11A files in place. [Expansion protocol and resumable commands](docs/TEMPORAL_CACHE_EXPANSION.md). No PASS until full coverage and downstream evaluation verified.

Phase 11B checkpoint: At 2026-12-26T22:54:41.1834410+05:30, 5677 compact + 57 retained native = 5734 of 11,619 unique original pairs present; 5885 remaining (live workers may advance). Windows recorded repeated Modern Standby and a 9% discharging battery. No power settings changed. Resume with the documented split/range-aware generation command. Full validation metrics not yet verified.

Phase 11B power-limited checkpoint (2026-12-26T22:58:06.3733527+05:30): 6380/11,619 original pairs present (6323 compact, 57 retained; 5239 remaining). Windows reported 6% discharging and 7 minutes estimated runtime; full-set scores unavailable. Workers may continue while awake. Do not start a duplicate run. After interruption resume via the expansion protocol; evaluate, plot, then run scripts.summarize_flow_expansion. Six genuine training gradient probes completed; core 61 passed, 4 skips; pretrained integration 16 passed. Phase 11B WARNING, not PASS.

## Phase 11B final — PASS (27 December 2026)

Supersedes the power-limited checkpoint. Verified the exact manifest key set across both cache formats: 11,619 unique pairs, 0 overlaps or gaps, 10,890,499,292 bytes. Ten stitched edits: 1,780 scored, 10 cuts, no invalid or unavailable pairs. Macro warping MAE (probability/pixel): continuous 4.56519e-7, oracle and detector hard 4.59987e-7, fixed soft 4.55034e-7. Five original validation sources: 2,882 pairs unscreened; 2,878 after adaptive exclusions. All 60 frozen Phase 11A comparisons matched. Six train-only gradient probes and all six final plots present. Core 61 passed / 4 isolated skips; integration 16 passed; final two targeted cache tests passed in 18.44 s. No regeneration, optimizer steps or evaluation reruns during final verification. Upstream clean and checkpoint hash unchanged. [Final report, timing caveats and Phase 13 recommendation](docs/TEMPORAL_CACHE_EXPANSION.md). No Phase 12 work.

## Phase 12A — PASS (bounded offline feasibility only)

Reused clean official SAM 2 checkout; verified SAM 2.1 Tiny digest. Training-only image pilot: 8 sources, 18 decisions (8 accepted, 10 rejected), 29,664 cache bytes. Verified resume reused 18/18, no inference. Two independent three-frame propagation runs around train_01 cut 91 demonstrated both person tracking and background drift. Image wall 47.85 s; video wall 121.86 s. Seven targeted tests passed. UNISAL checkout clean, checkpoint unchanged; no training, validation tuning, or flow-cache changes. See [pilot protocol, evidence and manual commands](docs/BOUNDARY_SUPERVISION_PILOT.md). Independent DAVIS scoring and research-scale generation remain pending; 12B not started.

## Phase 12B — PASS (engineering coverage and quality audit)

15/15 training sources, 8,752 canonical decisions, 2,744 accepted and 6,008 rejected. Exact inventory matches; 1,119 accepted stitched occurrences represent 948 distinct masks. Saved runtime, rejection and quality distributions, 17 review sheets and bounded flow consistency diagnostic. Three targeted tests passed. [Results and Phase 12C requirements](docs/BOUNDARY_SUPERVISION_EXPANSION.md). Independent DAVIS evaluation pending; no Phase 12C implementation or inference during audit.

## Phase 12C — WARNING: full independent cross-check pending

Implemented the eligibility-aware differentiable edge loss; five matched genuine probes, one bounded private-model optimization step, 14 targeted tests passed. Official DAVIS archive verified; two bike-packing objects evaluated on one held-out frame (J=.8063/F=.7169 macro across objects). Full three-sequence evaluation is prepared but not launched. See [results, protocols and exact manual command](docs/BOUNDARY_LOSS_IMPLEMENTATION.md). Frozen baseline and previous caches preserved; no Phase 13 training.

## Phase 12C final — PASS

Three frozen DAVIS sequences, five verified objects, 343/343 held-out comparisons; zero metric discrepancy at every aggregation. Completed CPU teacher run and artifact integrity verified without inference. Retained 14 targeted passes; one new decoder test passed. [Final evidence and next-phase readiness](docs/BOUNDARY_LOSS_IMPLEMENTATION.md). Earlier WARNING resolved. Phase 13 not started.

Morning closure verification: cached full-run J/F independently reproduced with maximum absolute error 0; no teacher inference or Phase 13 work. Future expensive runs require preflight, persistent progress logs, checkpoints, validated reuse, safe resume and machine-readable summaries.

## Phase 13A — planning PASS; cloud execution unverified

Measured 3 gate + 65 readout parameters. Header-only archive census completed. Prepared Colab/Kaggle preflight, matched experiments and A/B/C resource plans. Synthetic CPU diagnostic reference returned normalized native map; strict GPU preflight correctly exited 1 on CPU-only laptop. Cloud GPU parity, real-clip memory/throughput, durable checkpoint restoration and production trainer remain pending. No uploads, cache generation, extraction or training. [Handoff](docs/GPU_TRAINING_READINESS.md). Phase 13B not started.

## Phase 13 scope revision — hackathon prototype

Active: existing 15/5 originals, 20/10 stitches, cached flow/masks only. Deferred 60/600-source expansion. [Revised plan](docs/PHASE13_EXPERIMENT_DESIGN.md) prioritizes the genuine resume pilot, two headline runs + three ablations, blind original evaluation, unprompted DAVIS boundary evaluation, measured latency and working reframing demo. Added numerical TCC; targeted test passed. Prepared private qualification ZIP and Colab notebook; verified extracted archive on CPU reached expected no-CUDA exit. GPU qualification, production trainer, genuine resume pilot, final student evaluation and demo remain pending. No full training or uploads.
