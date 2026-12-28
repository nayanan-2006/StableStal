# Phase 7: shot boundary detection

The [detector](../src/cut_detection/shot_detector.py) runs the installed PySceneDetect 0.7.4 API on every native BGR frame. ContentDetector uses mean absolute HSV component changes (equal H/S/V weights, zero edge weight) with threshold 27 and its default flash filter. AdaptiveDetector compares that same score with the mean score of its two neighbors on each side, using ratio threshold 3 and minimum content 15. Both have a minimum scene length setting of 15 frames. These are untuned defaults, not learned probabilities. Native-resolution execution is intentional; scores need not match auto-downscaled CLI runs.

## Frame contract

A cut at k is the first frame of the new shot. Convert the detector's zero-based event frame to k by adding one, **not** by using the loop iteration that emitted it. Adaptive detection uses lookahead. Frame 1 is initial=1, shot_id=1, cut=0. Presentation time is (k−1)/FPS seconds; a shot covering [a,b] lasts (b−a+1)/FPS seconds. The JSON stores inclusive ranges, starts and durations. CSV metrics not available at the first frame or rolling-window edges are blank, not zero.

For a future crop reset at native cadence, consume the cut flag before updating frame k. For the five UNISAL offsets, track each offset's own last original index p. Before processing q, consult crossed(sorted_cuts,p,q): it returns every k satisfying p < k ≤ q. For a cut at 25, the streams first see the new shot at 25,26,27,28,29 respectively. Multiple crossed boundaries remain distinguishable; new videos start with fresh state and need no synthetic cut. These are offline event interfaces only: neither baseline consumer was changed.

## Reproduction

Use PowerShell in the repository root, with FFmpeg and FFprobe on PATH. Existing output directories are protected; use fresh roots for another run.

```powershell
.\.venv\Scripts\python.exe -m scripts.detect_shots --source 601 621 641 661 681 --detector both --visualize --output outputs/metrics/shot_detection_repeat --plot-dir outputs/plots/shot_detection_repeat
.\.venv\Scripts\python.exe -m scripts.detect_shots --input example.mp4 --detector adaptive --threshold 3 --min-scene-len 15 --window 2 --min-content 15
.\.venv\Scripts\python.exe -m scripts.generate_shot_fixtures --output outputs/videos/new_shot_fixtures
.\.venv\Scripts\python.exe -m pytest -q
```

Input is restricted to MP4/AVI satisfying the existing CFR reader contract. Export includes scores (content, HSV/edge deltas, adaptive ratio when applicable), source/frame indices, initial/cut flags, timestamps and shot IDs. Under [metrics](../outputs/metrics/shot_detection/) and [plots](../outputs/plots/shot_detection/), select source/detector. Each run has frames.csv, boundaries.json, review.csv and a timeline; pairs_N.png exists only for detected candidates. Content timelines include the unmodified Phase 6 trajectory series if available. Reviewers can replace pending with true_abrupt_cut, false_positive, gradual_transition or uncertain and add notes. There are no independent genuine-video labels here.

## Results

All seven [engineering fixtures](../outputs/videos/shot_fixtures/) have 72 frames at 30 FPS with separate annotation JSONs. Both detectors returned [25] on single and [25,49] on multiple; both returned no cuts on continuous, moving object, gradual brightness, rapid pan and dissolve. The annotated dissolve spans frames 25–48: neither method localized it. These are engineering cases, not the research cut-bleed set.

| Source | Frames | Content cuts (shots) | Adaptive cuts (shots) | Content / adaptive seconds |
|---|---:|---|---|---|
| 601 | 739 | none (1) | none (1) | 10.425 / 6.945 |
| 621 | 414 | none (1) | none (1) | 3.857 / 3.249 |
| 641 | 420 | 247, 368, 400 (4) | 247, 368 (3) | 3.129 / 4.148 |
| 661 | 465 | none (1) | none (1) | 5.485 / 5.890 |
| 681 | 849 | 164, 186, 320, 349, 752, 805, 838 (8) | 409, 752 (3) | 7.051 / 6.176 |

Recorded laptop wall times include probing, CFR verification, decoding, detection and frame record assembly, not CSV export or plotting. No inference or encoding is involved. Two-frame inspection gives reason for caution: the content-only 399→400 pair in 641 shows nearly identical dog framing; the adaptive-only 408→409 pair in 681 shows the same workbench. Neither observation establishes an independently verified label. Fast motion can trigger a candidate, similar shots or short scenes can be missed, and the adaptive window can miss events near clip ends. No precision, recall, F1 or causal crop-motion claims.

The [consolidated review CSV](../outputs/metrics/shot_detection/candidate_review.csv) lists all 11 distinct genuine candidates once. All review labels remain pending.
