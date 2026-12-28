# Frozen development evaluation v1

Use native 360×640 scalar arrays, one-based video frame indices, zero-based pixel coordinates, no resizing or heatmap rendering. Original five DHF1K validation videos and ten controlled validation edits are separate populations. Engineering fixtures test definitions only. Reject dimension, index, nonfinite, negative density and nonbinary fixation errors. Positive-mass densities P,G are normalized by their sums. Zero mass is not a distribution. Undefined scalar scores are missing, never perfect.

| Higher-is-better accuracy | Definition |
|---|---|
| CC [-1,1] | Mean centered product divided by population standard deviations. Constant input: undefined. |
| NSS (unitless z-score, either sign) | Mean population-standardized prediction on distinct positive fixation pixels. Empty fixations or constant prediction: undefined. |
| SIM [0,1] | Sum of pixelwise minima of unit densities. |
| AUC-Judd [0,1] | Threshold at distinct fixation scores descending, include all tied pixels (>=); integrate TPR against FPR with trapezoids and endpoints (0,0),(1,1). All tied gives 0.5; empty positive or negative class: undefined. |

Official UNISAL also uses fixation thresholds, but rounds rates and sorts on sensitivity; here thresholds order the ROC without rounding. NSS uses population rather than Torch sample standard deviation; no empty-fixation fallback of one. CC uses Pearson; SIM uses normalized density overlap without contrast stretching. This is not a leaderboard reproduction.

At cut k=91 old reference O=mean(G86..G90); post frame t: d=SIM(Pt,Gt)-SIM(Pt,O). Report first d>0 and onset of first run of five consecutive d>0. Elapsed frames = onset-k, milliseconds = frames*1000/30; lower is earlier. Right-censor noncrossings at last observable onset (89 elapsed; 85 for five-frame onset). Inclusive fractions by 5,15,30 elapsed use all ten edits. Quantiles are empirical linear median/P90 conditional on observed recoveries, with denominator and censor count. Flag weak contrast if SIM(O,mean(G91..95))>=0.5, an untuned interpretation flag. Original viewers did not see these edits; this measures relative overlap, not hidden state contamination.

Crop rectangles use half-open bounds. Retention=sum of unit density in applied crop [0,1], higher better. Horizontal centre x in native pixels, normalized x/W. Mean and max |first difference| (px/frame), mean |second difference| (px/frame²); within-segment jitter excludes triples straddling the edit. Lower means less motion, not necessarily better framing. Independent nonempty subject mask: successful if >=95% of subject pixels retained.

Boundary: predicted density threshold at >=0.5 of own positive maximum (configurable); independent binary reference. Inner 8-neighbor contour incl. image edges. Precision/recall are fractions of contour pixels within Euclidean distance <=2 native pixels of the other contour; harmonic F1. Both empty: undefined; one empty: F1 zero, absent denominator undefined. Higher better [0,1]. Temporal: target-to-previous backward flow (dx,dy) in native pixels, bilinear-sample previous unit density at (x+dx,y+dy); mean absolute error against current density over in-bounds valid nonoccluded target pixels. Lower better (0..1 probability per pixel); cut or no eligible pixels: undefined. No estimated research masks/flows substituted.

Per-video means omit undefined values per metric and report counts. Macro averages give each valid video equal weight; frame-weighted summaries pool valid frames. No frame-level independence assumption. Seeded bootstrap operates on supplied unit means, not frames; naive stitched-video resampling would be exploratory and potentially overconfident: only five shared original sources, with overlapping windows. No significance claims. All original and stitched videos included; plot first numbered example plus all recovery outcomes.
An all-zero prediction is not a valid saliency density and yields no boundary scores. An empty independent subject mask yields an undefined coverage result.
