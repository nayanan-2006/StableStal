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

Phases 7–16 have not started. Phase 4 real-data verification is complete; see the final entry below.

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
