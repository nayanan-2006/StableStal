# Phase 12A: offline annotation-guided pseudo-masks

## Frozen policy: density-point-v1 (before inference)

Human density measures *where people looked*, fixations mark sampled gaze locations. Neither delineates object extent. Object segmentation estimates pixels belonging to an object; salient-subject segmentation additionally requires choosing which object matters. SAM 2 answers geometric prompts, not that selection question. These masks are uncertain auxiliary supervision, not human segmentation or deployment inputs. Validation, if requested separately, is annotation-guided diagnostic data, never an independent segmentation benchmark.

At native resolution normalize the nonnegative density to unit mass. Smooth with Gaussian sigma 1.5% of shorter side; use the first maximum in raster order as one positive XY click. Reject if the most-attended 10% of pixels contain less than 35% of mass (diffuse), or if a second smoothed peak outside radius 20% of shorter side reaches 80% of the first (ambiguous; may be two objects or two parts of one). No forced union of multiple subjects. No automatic negatives: low gaze does not mean background. No fabricated object boxes from gaze extents. Adapter also accepts explicit signed points and native XYXY boxes for separately identified protocols.

Request three image candidates. Require positive click containment, area in [0.005,0.70] of image, at least 20% of gaze mass, mass/area >=1.2 and predicted IoU >=0.65. Among passing candidates maximize predicted IoU, then mass, then prefer lower candidate index. Thresholds are fixed engineering filters, not validation-tuned. Background peaks can still pass. Reject on failure; rejected records have no training target (not an all-background target). Fixed per-frame policy uses no temporal context. Video pilot prompts only on first frame of each segment; no identity or state crosses a cut.

## Provenance and reproducibility

Use Meta's [SAM 2 checkout](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) and [SAM 2.1 Hiera Tiny checkpoint](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt), 156,008,466 bytes; SHA-256 7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69. Credit Ravi et al., *SAM 2: Segment Anything in Images and Videos*. Retain the Apache-2.0 license and upstream notices, including third-party licenses where applicable. Tiny (~38.9M parameters) minimizes pilot cost; Small (~46M) is another official checkpoint, not tested and not interchangeable. Neither is part of the mobile model.

Upstream requires Python >=3.10, torch >=2.5.1 and torchvision >=0.20.1; upstream recommends WSL for Windows. Tested native Windows Python 3.11.9 with CPU torch 2.7.1 and torchvision 0.22.1. The separate SAM environment reads the existing CPU binaries and official checkout via a local .pth file; hydra-core 1.3.2, iopath 0.1.10 and psutil 7.2.2 are available there. No upstream code edited, no CUDA extension or hole-filling postprocessing. Keep the linked environment in place. Predictions use native XY; SAM's predictor performs its own transforms. Predicted mask quality is not measured IoU.

## Training image pilot

Deterministic pairs near six source midpoints and six original frames corresponding to train_01 frames 88–93: 18 native 640x360 frames from eight training sources. Two ambiguous anchors, eight prompted frames with no eligible candidate, eight accepted. Foreground covered 1.06–14.17% across accepted masks, with 1–17 connected components. Examining the [contact sheet](../outputs/plots/boundary_supervision/pilot/overview.jpg) shows a crowd, a landscape without a well-defined subject, a moving figure, partially obscured people and a gymnast. The three pre-cut person masks from 201 were accepted; all three post-cut masks from 441 were rejected. The striped machine part in 481 and fragmented candidate in 281 illustrate why acceptance does not certify subject identity. In 561 the decision changes on adjacent frames. No measured independent segmentation accuracy, disappearance rate or long-range identity-drift rate. Diffuse-branch exercised in tests only: even the least concentrated genuine map in a training scan at stride 25 had 83.7% of mass in the top decile.

Measured CPU (4 torch threads): model construction including digest 5.437 s; first prompted image 2.677 s; mean of 15 warm calls 2.554 s; 16 calls total 40.981 s; other decoding/selection/panel/cache operations 1.435 s combined. Wall 47.852 s excluding interpreter startup; peak process working set 1,173,864,448 bytes. 29,664 logical cache bytes (1,648/frame). Verified second pass: 18 reused, 0 model calls, 0.146 s. See [machine reports](../outputs/metrics/boundary_supervision/). Extrapolating this small pilot's prompt rate to 8,752 training frames yields roughly 5.7 CPU hours and 14.4 MB logical records before filesystem overhead; neither is a guarantee. No GPU timing measured.

## Cache and manual research-scale execution (not launched)

Use independent-image masks for the first research run. The split/source/one-based-index key resolves a compressed, lossless packed binary array plus JSON; rejection has no mask. Every load checks identity and SHA-256 over metadata and payload. Each new entry is read back for exact equality. Publication uses a temporary file and atomic no-overwrite hard link on the same local filesystem. An interruption can leave an unreferenced temporary file but not a partial published record. Do not place this on a filesystem without hard links. A corrupt or mismatched record stops the run: inspect and quarantine just that entry before resuming. Reuse a training entry for a stitch only through its verified original-frame mapping with identical original pixels, density, prompt policy and independent-image context. Do not reuse propagated targets, independently re-encoded frames or validation entries as training supervision. Different models/policies require a new namespace. No validation generation command is enabled.

PowerShell at the project root, **only after separate 12B authorization**:

    .\.venv-sam2\Scripts\python.exe -m scripts.sam2_pilot --mode generate --device cpu
    .\.venv-sam2\Scripts\python.exe -m scripts.sam2_pilot --mode verify

Repeat the same generate command after interruption; --source 201 restricts it to one training ID. Progress is printed per source. Expect 8,752 verified decisions (not 8,752 accepted labels) under data/cache/sam_masks/density-point-v1/train and a timestamped JSON report. Never replace missing targets with background. Verify before consuming any cache.

Optional Linux NVIDIA GPU route (not benchmarked): mount a private copy of the repo, training videos/annotations and unchanged manifests at the working directory. Use a local hard-link-capable disk; use a fresh cache for a separate GPU experiment. With Python 3.11 and a CUDA-12.6-compatible driver:

    python3.11 -m venv .venv-sam2
    source .venv-sam2/bin/activate
    pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
    pip install numpy==1.26.4 opencv-python-headless==4.10.0.84 hydra-core==1.3.2 iopath==0.1.10 psutil==7.2.2 tqdm pillow
    mkdir -p models/checkpoints
    git clone https://github.com/facebookresearch/sam2 models/checkpoints/sam2_upstream
    git -C models/checkpoints/sam2_upstream checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
    export PYTHONPATH="$PWD/models/checkpoints/sam2_upstream:$PWD"
    curl -fL -o models/checkpoints/sam2.1_hiera_tiny.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
    python -c "import torch; assert torch.cuda.is_available()"
    python -m scripts.sam2_pilot --mode pilot --device cuda
    python -m scripts.sam2_pilot --mode generate --device cuda
    python -m scripts.sam2_pilot --mode verify --device cuda

## Independent evaluation preparation

Use the [official DAVIS 2017 semi-supervised TrainVal 480p release](https://davischallenge.org/davis2017/code.html), not test or unsupervised data. The official bulk ZIP was documented at 832,766,765 bytes; allow space for both archive and extracted files. No separate small labeled release established; no download or DAVIS score in this phase. Extract preserving DAVIS/{JPEGImages/480p,Annotations/480p,ImageSets/2017}. See [access and licensing](DATASET_SOURCES.md). Freeze a feasibility subset as the first three lexically sorted sequence IDs in val.txt. Use each nonzero non-void indexed object in the first mask, assign its original ID, prompt with its tight native box; propagate independently of later labels. Exclude initialization frame, ignore void 255, report missing/absent-object cases explicitly. Score later predictions against independent human masks with official DAVIS region J and contour F, per object then macro across videos; also distinguish our native two-pixel contour score from official F. Never call this a test of gaze or deployable subject selection.

## Genuine oracle-cut video probe and decision

Run the bounded video experiment with `.\.venv-sam2\Scripts\python.exe -m scripts.sam2_video_pilot`. The first CPU bfloat16 attempt was stopped for latency; the completed run used ordinary CPU inference mode. Each side of the inserted cut had a new predictor state, independently initialized from the first frame's gaze peak. The public video API read temporary JPEGs from the stitched video, not the original-source RGB arrays used for image masks. These are descriptive comparisons, not a pixel-identical ablation. No detector-based reset was tested.

| Stitched frames | Original | Initialization + prompt | Propagation + overlay | Mask area in pixels | Adjacent mask IoU |
|---|---|---:|---:|---|---|
| 88–90 | 201:280–282 | 6.71 s | 87.07 s | 2608, 2468, 2412 | .897, .894 |
| 91–93 | 441:206–208 | 6.20 s | 19.23 s | 8798, 11251, 16042 | .653, .585 |

Model build 1.43 s; end-to-end 121.86 s; peak working set 1,195,429,888 bytes. Timings include local load variability; not a throughput benchmark. In the [first segment](../outputs/plots/boundary_supervision/pilot/propagation_88.jpg) the outline follows the moving person. In the [second](../outputs/plots/boundary_supervision/pilot/propagation_91.jpg) it includes a vertical background strip and grows into unrelated regions near people. A reset prevents cross-cut memory, not bad initialization. No propagation mask was published as training supervision. Recommend independent images with rejection for the first research-scale experiment; do not reinterpret propagated overlap as accuracy.

Targeted verification: 7 tests passed in 7.07 s in the SAM environment. Verified clean independent UNISAL checkout and unchanged distributed checkpoint SHA-256; flow results not rewritten. Phase 12A feasibility PASS; no independent DAVIS evaluation, loss training or full mask generation performed.
