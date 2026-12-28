# Phase 12C — training-only boundary supervision

Human density estimates attention, not foreground membership. SAM provides uncertain object extent conditional on a density prompt. Optimize spatial edge alignment, not pixelwise segmentation BCE or foreground-uniform KL. Retain supervised gaze KL on every frame. The training audit found small masks, fragmented components and frequent rejection: avoid equal penalties per component, signed distance penalties across the entire interior, and promoting arbitrary high-frequency contrast.

Primary control: from native normalized log density compute u = sigmoid(log(p) + log(HW)), a bounded differentiable contrast relative to uniform that needs no division by spatial variance. Let e be the 3x3 local max-minus-min of u. Unlike Sobel it is orientation independent on the square lattice and has bounded amplitude; Sobel is smoother but responses vary with orientation and require magnitude calibration. Use the same morphological gradient on binary mask m to obtain target contour c. Within square radius r=2 native pixels (Chebyshev, not Euclidean), measure mean pooled e over c (soft recall) and fraction of e within dilated c (soft precision). Loss = 1 minus their stabilized harmonic mean, averaged only over accepted frames. Spurious edges consume precision, missing edges reduce recall; a flat field scores no agreement. No uniform-interior objective. Use native grids for all experiments; non-native experiments must explicitly choose radius in output pixels. This is not the unchanged two-native-pixel thresholded evaluation F1.

## Data contract and matched training probes

The loader reads only canonical training keys and requires source/density fingerprints, split, one-based index, frozen model/policy/config, independent-image context and digest. It returns compact boolean targets, a dense eligibility vector and aligned original keys. An all-rejected batch has zero target rows, not negative masks. Resize only for a corresponding full-frame image resize, never an implicit crop; inputs with other geometry must be transformed identically before use. Keep masks detached. Missing, corrupt or misidentified records are errors.

For 5-frame truncated probes, each of five stride-five streams has two detached history frames. Same model state, inputs and forward graph for A=KL, B=KL+.01B, C=KL+.01T, D=KL+.01T+.01B; T is reliable-pixel flow MAE times HW. KL uses every frame. Adaptive candidates on originals are possible cuts, not human labels; adaptive plus inserted exclusions on stitches. All cached, no teacher inference during these probes. Only the private gate and DHF1K output projection were differentiable. The frozen baseline and native boundary metric were not edited.

|Training clip|Eligible / 5|Flow pairs|KL|Scaled T|B|
|---|---:|---:|---:|---:|---:|
|041:16–20 (high)|3|4|1.05934|.07552|.97363|
|001:16–20 (medium)|1|4|1.18906|.09501|.98908|
|241:16–20 (low)|0|4|.94849|.14180|0|
|train_05:89–93|0|3|1.21262|.11819|0|
|train_18:89–93|3|3|1.87983|.05692|.98371|

Seven eligible occurrences, seven distinct masks. train_18 contributed one before and two after k=91; train_05 none. Both excluded the 90→91 temporal pair. Uniform-frame sampling across the full training subset yields 31.35% eligibility; averaging source rates yields 32.33%. These descriptive expectations do not fix selection bias. Sample original sources before clips in a controlled alternative, cap repeated windows, keep rejected frames in KL and eligible flow terms, do not repeatedly sample 241's three accepted masks.

[Raw norms, A–D totals and matched gradient norms](../outputs/metrics/boundary_loss/gradients.json), [gradient directions and ratios](../outputs/metrics/boundary_loss/gradients.csv), [comparison plot](../outputs/plots/boundary_loss/gradient_ratios.png). Across eligible clips, unweighted B/KL norm ratios .0197–.0310 gate, .0203–.0551 readout; T/KL ratios across all five .0584–.2136 gate and .0568–.3175 readout. Gate KL/B cosine approximately +1 on both originals but -.995 on train_18; readout +.796, +.815 and -.491 respectively. No directions reported for a zero gradient. Same-clip boundary-only one-step displacement ~.001 L2 each for gate and readout; boundary .983705→.983685, KL 1.879826→1.880017, T .056915→.056956. Frozen parameter fingerprint unchanged; no checkpoint saved. This shows gradient transmission and slight same-batch conflict, not improved saliency or generalization. Probe runtime 125.62 s, process peak working set 950,632,448 bytes.

**Phase 13 proposal, not executed:** retain KL weight 1 and initial temporal .01 control. After a KL-only warm-up, ramp boundary weight from 0 to .1 over the next tenth of planned steps, alongside no-boundary and .01 controls: at .1 the observed nonzero boundary contribution is about .2–.55% of KL gradient norm. Do not increase solely to equalize gradients, particularly given opposite directions near the cut and missing labels. Log per-group ratios, KL, source coverage and held-out saliency; keep uniform eligible weights primary. Confidence weighting or gate-only training are separate ablations. Precision/recall saturation near flat predictions and max/min ties can limit optimization; no claim this loss alone can train a flat model.

## Independent evaluation protocol and reproduction

Use [official semi-supervised DAVIS 2017 TrainVal 480p](https://davischallenge.org/davis2017/code.html), Pont-Tuset et al. (2017) and Perazzi et al. (2016); annotations CC BY 4.0, footage rights separate. Metric implementation: davisvideochallenge/davis2017-evaluation commit ac7c43fca936f9722837b7fbd337d284ba37004b, scikit-image 0.25.2. We pass void to official region J and contour F (disk radius ceil(.008 × image diagonal)); not the frozen native two-pixel student metric. Each first-frame object gets a separate SAM 2.1 Tiny state and native bounding box; no later human prompt, independent binary masks may overlap. Exclude first frame; report absent objects and retain official empty-mask convention; missing predictions abort. All subsequent frames including the last are eligible in this cross-check; this is not a leaderboard submission. Average frames per object, objects per sequence, then sequences. Scores compare prompted segmentation with held-out human object masks, not gaze or the DHF1K prompt policy.

Future **unprompted student** cross-check: freeze the same sequences and frames, never supply masks/boxes or use best-matching object selection. Score the thresholded saliency prediction against the union of all annotated visible non-void objects using the frozen native two-pixel F1; report per-sequence valid counts, absent-reference cases, and individual objects descriptively without oracle assignment. DAVIS objects need not be attended, and domain shift and multi-object ambiguity limit interpretation; separately evaluate actual gaze on DHF1K. Neither DAVIS protocol tunes the loss weights.

PowerShell at the repository root (use existing SAM environment):
    
    .\.venv-sam2\Scripts\python -m scripts.boundary_gradients
    .\.venv-sam2\Scripts\python -m scripts.report_boundary_gradients
    .\.venv-sam2\Scripts\python -m scripts.davis_teacher --scope pilot --device cpu
    .\.venv-sam2\Scripts\python -m scripts.davis_teacher --scope full --device cpu

Full propagation is manual. Repeat the last command after interruption: completed object score records and mask bundles are fingerprinted against source images, held-out labels, model/config/device and frame identities; only incomplete objects restart. Inspect outputs/metrics/boundary_loss/davis/full/cpu/summary.json only after all three sequences finish.

Archive acquisition: approximately 255.6 GB free before download. Official [480p ZIP](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip) retained at data/raw/DAVIS/trainval.zip, 832,766,765 bytes; local SHA-256 e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492 (not a published checksum). ZipFile.testzip verified entry CRCs. Extracted subset and split list: 29,547,480 logical bytes including completion marker. The lexical validation selection was bike-packing (69 frames, IDs 1/2), blackswan (50, ID 1) and bmx-trees (80, IDs 1/2). Full completion requires five object-level records and 343 post-initialization object-frame comparisons; pilot is separate. SAM 2 and DAVIS scoring run offline and are not dependencies of student inference.

Gradient verification used the official UNISAL checkpoint SHA-256 4a9157411f1741d588b15670d15295e998805648b8b6348599fe447298338481; upstream checkout clean after experiments. Neither original-source mask nor flow cache was regenerated.

**Status: WARNING — bounded implementation and feasibility passed; full independent evaluation awaits manual execution.** Genuine pilot: two separately prompted bike-packing objects scored on held-out frame 00001. Object 1 J=.635803/F=.463523; object 2 J=.976734/F=.970314; equal-object means J=.806268/F=.716919. End-to-end 73.108 s inclusive of archive checking/extraction, peak process working set 1,086,066,688 bytes, object mask bundles plus score records 6,049 bytes excluding plots/summary. [Pilot results](../outputs/metrics/boundary_loss/davis/pilot/cpu/summary.json) and [contour overlays](../outputs/plots/boundary_loss/davis/): cyan human, green SAM. No inference about long-run drift from one frame. Targeted tests: 14 passed in 41.95 s (boundary training + existing SAM cache). Tests include a finite-difference gradient, rejected-frame invariance, bounded-contrast half precision, shifted contour optimization, native key resolution, and official void-aware J/F. Do not begin Phase 13 on the basis of this pilot.

## Final closure — PASS

The preceding manual-handoff WARNING is historical. Offline decoding and rescoring matched every saved frame J/F, object mean, video mean and overall mean exactly (max absolute difference 0). The archive-derived first three lexical val sequences have 68/49/79 post-initialization frames respectively: bike-packing (910×480; two objects), blackswan (854×480; one), bmx-trees (854×480; two). Five verified score records and five verified prediction bundles, 343 unique comparisons, zero absent references, zero empty predictions, no missing or unexpected entries. Verified initial boxes, order, dimensions, RGB/annotation content hashes, checkpoint, config, CPU, protocol and both result digests. Pilot artifacts remain separate. Full CPU run: 4,257.878 s wall, peak working set 2,063,106,048 bytes, 585,154 bytes of object bundles and records.

|Unit|J|F|J&F|
|---|---:|---:|---:|
|bike-packing 1|.675513|.691191|.683352|
|bike-packing 2|.840675|.915901|.878288|
|bike-packing macro|.758094|.803546|.780820|
|blackswan 1 = video|.955563|.974064|.964814|
|bmx-trees 1|.526315|.904562|.715439|
|bmx-trees 2|.779958|.950428|.865193|
|bmx-trees macro|.653136|.927495|.790316|
|Frozen equal-video macro|.788931|.901702|.845317|
|Equal-object macro|.755605|.887229|.821417|
|Pooled object-frames|.737956|.885002|.811479|

J excludes void from intersection and union; empty valid union scores one. Official F removes void before contours: both contours empty scores one, only one empty scores zero. Native contour tolerance is 8 px on bmx-trees (ceil .008 × diagonal), not the student's frozen two pixels. Early/middle/late contiguous thirds and minima by J&F: [thirds](../outputs/metrics/boundary_loss/davis/verification/thirds.csv), [objects and worst frames](../outputs/metrics/boundary_loss/davis/verification/objects.csv), [per-frame measurements](../outputs/metrics/boundary_loss/davis/verification/frames.csv), [plots and overlays](../outputs/plots/boundary_loss/davis/verification/). Green=overlap, cyan=missed foreground, red=excess foreground. Both BMX objects lose region overlap over time; bike-packing 1 improves in the last third. Blackswan stays high. At BMX object 1 frame 61 only 282 pixels overlap, 1,039 excess and 144 missed; region J=.1925 while F=.7765. The overlay shows a small bicycle with thin contours: nearby but overfilled outlines can fit the official contour tolerance while missing region extent. This is not an established identity switch or causal drift diagnosis.

Reproduce without inference: `python -m scripts.verify_davis_full` in the existing SAM environment. One new bundle-decoding test passed (14 third-party deprecation warnings); retained the prior 14 targeted passes and matched gradient evidence. Training-only identity and sparse eligibility, eligible-count reduction, connected zero, fp16 stability, gate/readout transmission and frozen weights have no outstanding Phase 12C blocker. Teacher cross-check only: first-frame human boxes, selected three sequences. Neither gaze-prompt pseudo-label validity nor student boundary performance follows; keep the unprompted student protocol above unchanged.

### Phase 13 handoff (not started)

Private pretrained model, cut gate, trainable output projection, KL, cut-excluded reliable flow and sparse boundary objective are ready for controlled GPU runs. Current inventory: 15 training + five development-validation originals, 20/10 train/validation stitches, 11,619 unique cached adjacent pairs across originals and 2,744 eligible of 8,752 training mask decisions. Keep validation sources and their derived clips disjoint; partition any new original sources before generating derived assets. Prefer adding diverse distinct training sources rather than repeating low-coverage labels; distinguish increased coverage from independent data. Provision a CUDA-compatible NVIDIA GPU with a matched PyTorch/torchvision build, verify native-grid memory, parity and resume on a short clip first; no GPU VRAM minimum or throughput established here. Compare gate-only with gate + output projection, matched seeds, initialization, train/validation partitions, samples, optimizer, step budget and frozen evaluation. Keep continuous UNISAL and A/B/C/D controls, KL=1, scaled temporal=.01, boundary off/.01/warm-up then ramp to .1; log coverage, source balance, ratios and gradient conflicts. No weight selection from DAVIS. Save environment, hashes, configs, trainable parameter list, optimizer/scheduler/RNG and sampler state.

Cached-only closure check: BMX object 1 mean J fell .630 → .522 → .423 across contiguous thirds while F remained .915 → .919 → .879. The corresponding bicycle contour agreement should not be read as equally strong region coverage. [Combined object trajectories](../outputs/plots/boundary_loss/davis/verification/trajectories.png).
