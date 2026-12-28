# StableSal

Code Trio's SIC AI Hackathon project studies cut-aware recurrent video saliency for stable 16:9 to 9:16 mobile reframing. See the [proposal](./round1_proposal_draft.pdf), [roadmap](./StableSal_Development_Roadmap.docx) and [current phase status](./PROJECT_PROGRESS.md). Phase 3 provides a streaming centre-crop baseline without saliency prediction.

## Windows CPU setup

Install Python 3.11 side by side from python.org or WinGet (Python.Python.3.11); there is no need to change the default interpreter. Install FFmpeg and FFprobe on your user PATH, for example with the command below. Open a new terminal after PATH changes. From the repository root:

```powershell
winget install --id Gyan.FFmpeg.Essentials -e --scope user
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_environment.py
.\.venv\Scripts\python.exe -m pip check
```

Use the [default configuration](./configs/default.yaml) for portable paths and CPU defaults. Training is planned for free Kaggle or Colab GPU sessions; research frameworks and model weights are not part of the core setup.


## Centre-crop demonstration (PowerShell, repository root)

Use new filenames: neither command overwrites files. The generator produces synthetic engineering fixtures, not datasets. Omit --audio for a silent clip.

```powershell
.\.venv\Scripts\python.exe -m scripts.generate_test_video --output data/raw/demo.mp4 --audio --fps 30000/1001
.\.venv\Scripts\python.exe -m scripts.reframe_video --input data/raw/demo.mp4 --output outputs/videos/demo_portrait.mp4 --width 720 --height 1280
.\.venv\Scripts\python.exe -m pytest -q
```

Use 1080 by 1920 for a larger output. The default 720 by 1280 path crops original BGR frames, not model-size previews. Crop bounds are exclusive; the limiting source dimension is rounded down to even and the other to the nearest even pixel. This can introduce up to one pixel of aspect rounding. FFprobe checks every presentation timestamp against the rational CFR grid (half a source tick for rounding); video duration must agree within one time-base tick. VFR, nonzero video starts, rotated metadata, multiple video streams and non-square pixels are unsupported. Audio streams are copied, not re-encoded; start and duration must agree within 1 ms. Subtitle/data streams are not copied. The output filesystem must support hard links for atomic no-overwrite publication.

## Phase 4: dataset preparation

Read [dataset sources and acquisition conditions](./docs/DATASET_SOURCES.md) first. No dataset download is implicit. After inspecting the authorized subset, write a local JSON inventory (e.g. data/processed/DHF1K/inventory.json): an array with one record per original source. Required: id (numeric DHF1K ID), source (repository-relative AVI or numeric frame directory). For a video, set first_index to the inspected first annotation index; do not guess it. Set density and fixation to their separate original PNG directories or null if unavailable. Optionally declare split as train, validation or test: inconsistent assignments are excluded. Do not include temporary engineering fixtures. The supplied inventory defines the subset: include problematic sources so their exclusions appear in the manifest.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_dataset --inventory data/processed/DHF1K/inventory.json
.\.venv\Scripts\python.exe -m scripts.inspect_dataset
.\.venv\Scripts\python.exe -m pytest -q
```

With no local files, preparation without an inventory records an empty manifest, not a validated dataset. The loader selects only valid rows in one official split. Clip start is a zero-based position; stride counts frames within the source, and returned indices preserve original numbering. RGB remains uint8. Density is float32 normalized to unit sum after optional resize; fixation is separate and uses nearest-neighbor resize. Use original-resolution files for evaluation, especially sparse fixation metrics. AVI access decodes from the beginning for accurate indexing, so late random seeks are not optimized.
The authorized DHF1K subset is now available locally: 15 training and 5 validation sources, 11,639 annotated frames. Use the preparation and inspection commands above with the existing inventory. Inspection writes consecutive RGB, density, overlay and fixation views under outputs/plots. See [acquisition details](./docs/DATASET_SOURCES.md) for archive fingerprints and the one-based mapping.


## Official UNISAL baseline

See the [Phase 5 reproduction guide](./docs/UNISAL_BASELINE.md) for isolated CPU setup, smoke and full inference commands, verified coverage and timings. The core environment remains independent.

## Portrait reframing baselines

The [Phase 6 guide](./docs/REFRAMING_BASELINE.md) includes commands for fixed, raw maximum-mass and EMA-smoothed crops, the two-environment workflow for new videos, and measurements on five complete validation videos.

## Shot boundary detection

See the [Phase 7 guide](./docs/SHOT_DETECTION.md) for CPU detector commands, one-based cut flags, engineering fixtures and pending boundary reviews. No detector output is applied to UNISAL or crop smoothing.

## Controlled hard-edit dataset

See [the Phase 8 construction guide](./docs/CUT_BLEED_DATASET.md) for selection, source mappings, lossless encoding, robustness events and reproduction commands. The local clips remain Git-ignored.

## Development baseline evaluation
See [Phase 9 measurements and reproduction commands](docs/BASELINE_EVALUATION.md) and the [frozen evaluation protocol](docs/EVALUATION_PROTOCOL.md).

## Cut-aware recurrent gate
See the [Phase 10 adapter, reproduction commands and paired results](docs/CUT_AWARE_GATE.md). The pretrained UNISAL control and Phase 9 evaluation remain independent.

## Offline temporal consistency
See [Phase 11: flow-cache commands, paired measurements and gate-only training smoke](docs/TEMPORAL_CONSISTENCY.md). RAFT is not used during deployment inference.

Phase 11B passed: all 11,619 original adjacent pairs are cached. See the [verified results and reproduction protocol](docs/TEMPORAL_CACHE_EXPANSION.md) for full-edit and original-validation scores, training-only gradient diagnostics and limitations.

## Offline boundary supervision

The [Phase 12A pilot](docs/BOUNDARY_SUPERVISION_PILOT.md) describes the frozen gaze-prompt policy, verified native mask cache, measured CPU costs and manual generation commands. To verify the existing training pilot without regenerating valid decisions, run:

    .\.venv-sam2\Scripts\python.exe -m scripts.sam2_pilot --mode pilot

The cache contains auxiliary training targets and explicit rejections, not independent human segmentation labels. No changes are required in the core or deployment environments.

Phase 12B: [full training mask coverage and quality audit](docs/BOUNDARY_SUPERVISION_EXPANSION.md). All 8,752 training decisions verified; only 2,744 carry an eligible pseudo-mask.

[Phase 12C boundary loss and independent DAVIS cross-check](docs/BOUNDARY_LOSS_IMPLEMENTATION.md): training-only eligibility-aware gradients, matched loss probes, and a resumable official J/F teacher evaluation. No change to student inference.

Phase 12C **PASS**: [closure and Phase 13 handoff](docs/BOUNDARY_LOSS_IMPLEMENTATION.md). Independent cached-mask rescoring reproduced all 343 DAVIS object-frame comparisons exactly; prompted teacher video-macro J/F = 0.788931/0.901702, not student accuracy.

[Cached-only verification statistics](outputs/metrics/boundary_loss/davis/verification/summary.json) · [Held-out trajectories](outputs/plots/boundary_loss/davis/verification/trajectories.png).

Phase 13A: [cloud setup and diagnostic](docs/GPU_TRAINING_READINESS.md), [archive-based expansion budgets](docs/PHASE13_DATASET_EXPANSION_PLAN.md), [matched experiments and overnight controls](docs/PHASE13_EXPERIMENT_DESIGN.md). GPU qualification pending.
