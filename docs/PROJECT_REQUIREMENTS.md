# StableSal: scope and acceptance

Sources: [proposal](../round1_proposal_draft.pdf) p. 1 §§1–3 and Fig. 1 (users, architecture), p. 2 §§4–5 and Fig. 2 (protocol and release); [roadmap](../StableSal_Development_Roadmap.docx) §§1–11 (priorities, phases and fallbacks). All gates below describe future evidence, not achieved performance.

## Priorities and research question

For creators, camera/gallery apps and researchers, test whether learned cut resets and boundary/temporal supervision improve subject retention, crop stability and recovery under a mobile budget. Standard fixation accuracy must be reported alongside stability; leaderboard rank is not the claim.

- **Essential prototype:** video I/O, untouched pretrained UNISAL, centre crop and saliency-guided portrait reframing, shot flags, cut-aware smoothing, hard and learned state resets and controlled cut-bleed evaluation.
- **Full project:** flow and boundary losses, independent boundary cross-check, real and stitched cuts, accuracy and stability comparisons, ablations, confidence intervals, blind viewer study, Gradio comparison demo, distillation, FP16 export, Android profiling and reproducible release. Disclose infeasible commitments; a fallback is not the same result.
- **Stretch:** INT8 quantization. TransNet V2 is an alternative detector, not a mandatory second implementation.

## Architecture and objective

Frames → light encoder → gated RNN → decoder → saliency map → bounded, smoothed 9:16 crop. A parallel shot detector supplies cut flag/confidence to the gate and resets crop smoothing on the first new-shot frame. Hard control: h′ = (1 − cut)h_prev. Learned reset: g = sigmoid(Wz + b); h′ = (1 − g)h_prev. Feed h′ into the current recurrent update; z may include flag, confidence and compact frame-change features.

L = L_saliency + λt L_temporal + λb L_boundary. Warp the prior map into current coordinates; temporal loss = sum(M × abs(current − warped)) / (sum(M) + ε). Mask cuts, bad flow and occlusions. Use differentiable edge alignment to reliable SAM 2 pseudo-masks as auxiliary supervision, not segmentation in place of fixation prediction. Cache RAFT flow, masks and teacher predictions outside the inference graph.

## Roadmap phase acceptance gates

| Phase | Evidence required |
|---|---|
| 1 Requirements | Review both sources, figures and tables; inventory environment; record priorities, risks and acceptance without implementation. |
| 2 Environment | Initialize repository and roadmap layout; document interpreter and package versions, verify FFmpeg and imports in their intended environments. |
| 3 Video processing | Decode 16:9 MP4, record dimensions/FPS, resize inputs, centre-crop and re-encode. Verify exact 9:16 playback, frame timing/count and synchronized audio when present. |
| 4 Data | Dataset preparation report and verified sequence loader. Begin with 20–50 permitted development videos. Verify frame/annotation alignment, official splits and zero source-video overlap. DHF1K (proposal: 1,000 videos) is primary; separately evaluate NTIRE 2026 (2,000, sound-on mouse tracking); reserve DAVIS 2017 for boundary cross-check. Verify access and licenses. |
| 5 UNISAL | Pin official code and pretrained weight identity. Reproduce inference and record maps, overlays, latency and multi-shot failure observations in baseline report; plot post-cut bleed when stitched clips exist. |
| 6 AI reframing | Select full-height crop maximizing enclosed saliency mass, smooth within shots and clamp. Width = 9H/16 (even width near 608 at H=1080); resize to exact portrait aspect. Verify bounds every frame, audio and centre-crop comparison. |
| 7 Shot detector | Validate PySceneDetect indices and one flag per frame against known cuts; report false positives on fast motion and misses in similar scenes. Verify reset signals reach both consumers. |
| 8 Cut set | Document methodology and start with 20 controlled clips plus real multi-shot evaluation. Split sources before stitching DHF1K clips. Preserve original maps and exact indices (60+60 frames: cut at zero-based 60). Include displaced subjects, similar/different scenes, whip pans, dissolves, occlusion and multiple cuts. Release scripts and indices, not videos. |
| 9 Metrics | Freeze definitions below before training; check known-answer cases including immediate and absent recovery. Deliver metric code, specification, per-video CSV and plots. |
| 10 Gate | StableSal-v1 and implementation report: verify carry/reset endpoints; train soft gate on real and stitched cuts with injected false/missed flags. Compare recovery against original and hard reset on unseen clips including dissolves and whip pans. |
| 11 Temporal loss | StableSal-v2 and report: verify cached RAFT warp direction on known motion and zero contribution from invalid pixels and cuts; compare warping error with v1. |
| 12 Boundary loss | StableSal-v3 and report: prompt SAM 2 with permitted attention regions, propagate within shots, filter/cache masks, verify differentiable edge loss. Measure boundary F1 alongside fixation accuracy and independently cross-check on DAVIS. |
| 13 Training and ablation | Fine-tune pretrained weights on short sequences with checkpoints and validation monitoring. Tune λ on validation only. Training and ablation reports compare original UNISAL, smoothing, hard reset, full StableSal and three variants removing gate, flow or boundary individually. Compare AutoFlip where reproducible. Report per-video bootstrap confidence intervals and a small blind A/B viewer test; record any feasibility gap. |
| 14 Mobile | Establish FP32 reference, distil smaller student, export ONNX with explicit recurrent state inputs/outputs, attempt FP16 and verify sequence-level state and accuracy parity across cuts. Deliver model and benchmark report. Target ≥15 FPS at about 320×180 on mid-range Android (~66.67 ms/frame); measure model-only and end-to-end separately. Without a phone label desktop CPU profiling explicitly. |
| 15 Demo | Gradio MP4 upload, model selection, downloadable portrait output, heatmap, crop box and shot timeline. Compare centre crop and side-by-side StableSal, UNISAL and AutoFlip (record availability). Demonstrate recovery, moving-subject trajectory and measured size/speed. Show annotation-dependent metrics only for annotated evaluation clips. |
| 16 Release | Clean-environment reproduction using training, evaluation, metric and cut-set scripts, permitted checkpoints and demo. Test CPU/GPU and exported parity; cover stationary/moving/multiple subjects, cuts, occlusion, fast motion, low light, dissolves, audio, invalid files and long sequences. Deliver testing, license and final project reports. Identify untested platforms. |

## Measurement protocol

- Follow DHF1K conventions for CC, NSS, SIM and AUC-J. Use fixation samples versus density maps as appropriate; do not pool NTIRE scores with DHF1K.
- Boundary F1 compares thresholded saliency contours with object contours at **2 pixels** tolerance; freeze threshold and resolution. Temporal warping error compares maps only on valid, non-occluded within-shot pixels.
- Following Fig. 2, count frames until prediction is closer to the new frame's ground truth than the old-shot reference. Freeze distance, reference selection, ties and observation window before experiments. Report median, p90 and unrecovered cases.
- Jitter = mean absolute second difference of crop centre within shots. Retention = fraction of annotated frames containing **at least 95% of the subject mask** in the crop; this is not a promised success rate.
- Record parameter count, serialized MB, p50/p95 latency, FPS and FP32-to-FP16 accuracy delta with hardware, precision, runtime and timing scope. Speed is not a measurement of power.

## Dependencies and risks

Core roadmap stack: Python 3.10/3.11, VS Code, Git/GitHub, PyTorch, OpenCV, FFmpeg, PySceneDetect, NumPy, Pandas, Matplotlib, Gradio and pytest. Compatibility is not verified yet:

- Legacy UNISAL may depend on older Torch/torchvision APIs, transforms and checkpoint semantics. Pin an isolated working environment rather than modifying the control. Match Torch/torchvision binaries to Python, OS and GPU driver.
- SAM 2 may need newer Torch and CUDA build tooling. RAFT variants differ in normalization, padding, flow direction and vector scale. Isolate offline workers and key caches by source, frame pair, resolution and model revision. Limited GPU memory/storage favors short sequences and cached supervision on available Colab/Kaggle GPUs.
- Match ONNX exporter opset and recurrent operators to the target mobile runtime/provider. Verify multi-frame numerical drift, not just graph loading. FP16 may be slower or unsupported on CPU. If necessary export components separately; TFLite is an alternative subject to parity, not an assumed conversion.
- Pretrained weights may overlap evaluation sources: audit provenance. Data access delays call for permitted samples, not invented datasets. SAM masks can emphasize irrelevant objects and false flags can erase useful memory: retain fixation metrics and hard-reset control even if the proposed method loses.
