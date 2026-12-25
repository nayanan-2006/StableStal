# Phase 6: independent portrait reframing baselines

All three methods use the same original-resolution frame and full-height, even-width crop (202×360 for the 640×360 inputs). Crop bounds are exclusive; the cropped frame is resized to 720×1280. These are baselines, not the final StableSal model.

**Fixed:** keep the crop centered. **Raw:** sum the predicted density over rows, cumulatively sum columns, and maximize the difference between prefix sums at the right and left boundaries. This costs one pass over the map plus a linear scan across source columns, not a copy per candidate. For a scaled map the selector integrates partial edge columns by linear interpolation of the cumulative mass. The cached reader specifically requires native-resolution float32, finite, nonnegative unit-mass maps with a complete one-based index sequence and matching source profile. Near ties (absolute tolerance 1e-13) choose the nearest prior raw centre, or the frame midpoint initially; remaining ties choose the leftmost candidate.

**Smoothed:** initialize from the first raw centre, then apply c(t) = c(t−1) + α(raw(t)−c(t−1)), optionally cap the update in source pixels, clamp to bounds and round the output crop position. Default α=0.3 is an engineering choice, not a tuned result. State is local to one video; there is no shot detection.

## Reproduction (PowerShell, repository root)

Output MP4 and trajectory files must not already exist. Choose fresh output locations when repeating a run.

```powershell
foreach ($id in '601','621','641','661','681') {
  foreach ($method in 'center_crop','saliency_raw','saliency_smoothed') {
    .\.venv\Scripts\python.exe -m scripts.reframe_saliency --source $id --method $method --alpha 0.3 --output "outputs/videos/$method/$id.mp4" --trajectory "outputs/metrics/reframing/$method/$id.csv"
  }
}
.\.venv\Scripts\python.exe -m scripts.compare_reframes
```

Use --max-frames for a prefix, --max-move for an optional EMA movement limit, --width/--height for even 9:16 output sizes, and --predictions for a per-source cache override. The original Phase 3 centre-crop command still works without predictions. The comparison command uses predictions for diagnostics even for fixed crops; labels are read only for scoring and never for selection.

**New video, two environments:** supply a fresh prediction directory. The first stage requires an even-height, square-pixel landscape MP4 or AVI with one zero-start, unrotated CFR video track at exactly 30 FPS; it rejects other rates rather than silently changing UNISAL's five-stream temporal spacing. The second stage checks the input file SHA-256. Requires compatible audio for MP4 stream copy; unsupported inputs fail explicitly. Full videos retain original audio tails, including DHF1K audio streams longer or shorter than video. Prefixes trim on audio packet boundaries.

```powershell
.\.venv-unisal\Scripts\python.exe -m scripts.predict_video --input landscape.mp4 --output outputs/heatmaps/my_clip
.\.venv\Scripts\python.exe -m scripts.reframe_saliency --input landscape.mp4 --predictions outputs/heatmaps/my_clip --method saliency_smoothed --output outputs/videos/my_clip_portrait.mp4
```

Verified these stages using real pretrained UNISAL on a new 24-frame, 30 FPS silent synthetic engineering fixture. It produced a decodable 720×1280 MP4, 0.8 s with no audio. The five genuine validation sources instead used the existing predictions without recomputation.

## Diagnostics

Each [trajectory CSV](../outputs/metrics/reframing/) records source ID, one-based frame, crop bounds, raw and applied x-centre, predicted mass and independent human density mass. Mass is the fraction of total frame density in the **applied** crop; GT uses the native annotation, not the prediction. Report video means. Displacement is mean |Δx|, maximum is max |Δx| (source pixels per frame); jitter is mean |x(t)−2x(t−1)+x(t−2)| (pixels per frame squared). These are whole-video diagnostics without shot exclusions. Neither retention measure is segmentation-based subject-in-crop accuracy or boundary F1.

Full videos: [fixed](../outputs/videos/center_crop/), [raw](../outputs/videos/saliency_raw/), [smoothed](../outputs/videos/saliency_smoothed/); each filename is the source ID plus .mp4. See [per-video summary](../outputs/metrics/reframing/summary.csv) and [contact sheets and trajectories](../outputs/plots/). Contact sheets show a shared midpoint; source boundaries are white dotted (fixed), orange dashed (raw) and cyan solid (smoothed).

| ID | Method | Predicted % | Human % | Mean displacement | Jitter | Max displacement |
|---|---|---:|---:|---:|---:|---:|
| 601 | center_crop | 86.66 | 98.22 | 0.00 | 0.00 | 0 |
| 601 | saliency_raw | 86.97 | 98.11 | 0.86 | 1.44 | 8 |
| 601 | saliency_smoothed | 86.97 | 98.11 | 0.38 | 0.58 | 4 |
| 621 | center_crop | 88.70 | 92.98 | 0.00 | 0.00 | 0 |
| 621 | saliency_raw | 90.06 | 93.52 | 1.18 | 1.93 | 6 |
| 621 | saliency_smoothed | 90.05 | 93.53 | 0.54 | 0.69 | 2 |
| 641 | center_crop | 29.05 | 26.17 | 0.00 | 0.00 | 0 |
| 641 | saliency_raw | 74.41 | 73.00 | 13.04 | 23.85 | 332 |
| 641 | saliency_smoothed | 72.67 | 72.44 | 5.41 | 5.26 | 98 |
| 661 | center_crop | 82.00 | 81.61 | 0.00 | 0.00 | 0 |
| 661 | saliency_raw | 84.33 | 79.12 | 3.72 | 5.68 | 29 |
| 661 | saliency_smoothed | 84.27 | 79.35 | 1.21 | 1.40 | 8 |
| 681 | center_crop | 84.41 | 89.56 | 0.00 | 0.00 | 0 |
| 681 | saliency_raw | 86.85 | 88.33 | 7.31 | 12.07 | 131 |
| 681 | saliency_smoothed | 86.61 | 88.56 | 2.34 | 2.56 | 39 |
