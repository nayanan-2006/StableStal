# Controlled DHF1K cut-bleed development set

This is a local collection of hard edits with known source mappings. It is not a collection of human gaze recordings on the edited movies. No model predictions, training, recurrent resets or recovery scores enter its construction.

## Reproduce

From the repository root in the core environment with FFmpeg and FFprobe on PATH:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_cut_dataset
.\.venv\Scripts\python.exe -m scripts.inspect_cut_dataset
.\.venv\Scripts\python.exe -m pytest -q
```

The builder requires the verified DHF1K source manifest, original AVIs/annotations, and the Phase 7 candidate files for reproducing validation screening. It refuses to overwrite an existing output directory. For a second build use --output data/processed/cut_dataset_repeat. The inspection command reads the canonical build. The [local manifest](../data/processed/cut_dataset/manifest.json) and [silent videos](../data/processed/cut_dataset/videos/) are ignored by Git. Share construction code and indices, not footage. Original source attribution and terms: [dataset sources](./DATASET_SOURCES.md).

## Selection and indexing

* Use only official training sources for training edits and official validation sources for validation edits. Check numeric partition assignments and reject duplicate source IDs/paths before pairing. Each selected edit uses distinct sources; each unordered source pair appears at most once per split. No official test source is used.
* Consider seven evenly spaced starts per source, including the first and last possible 90-frame windows. Exclude windows crossing a *listed* detector candidate internally where Phase 7 outputs exist. Training sources have no such screening. Distinct source videos provide different footage but do not guarantee distinct semantics or cut-free segments.
* Shuffle candidate pairs with seed 42 separately per split. Greedily minimize first the maximum and then the combined previous usage of the pair; shuffle order breaks ties. Randomly orient the chosen pair. Cycle through the lowest, median and highest centroid-distance options among its eligible window combinations. These are **relative within-pair ranks**, not universal difficulty labels; no detector success or model behavior is used for selection.
* A and B each contribute 90 consecutive native-resolution frames. Stitched indices are one-based: 1–90 from A, 91–180 from B. Only 91 is labeled as an inserted boundary. Shot IDs 1/2 denote the construction segments; a zero inserted-cut flag means **not inserted here**, not independently confirmed as a non-cut.
* Encode original decoded BGR images at 640×360, 30 FPS into FFV1 AVI, with no audio by design. Decode the result, compare every frame's SHA-256 against the corresponding source BGR buffer, and check codec, frame count, FPS and silence. References point directly to original density PNGs and separate fixation PNGs, without copying or blending labels.

## Characterization, detection and event variants

Normalize each human density to unit mass, then average stitched frames 86–90 and 91–95 separately. For each mean map the centroid is the expectation of zero-based pixel coordinates. Report signed horizontal displacement (post minus pre), Euclidean centroid distance (pixels), and density overlap (sum of pixelwise minima; 1 means identical distributions). These describe the edit, **not** model performance.

Run both unchanged Phase 7 detectors. Score exact detection at 91 and inclusive tolerance 89–93; at most one hit per edit. Candidates outside that tolerance are recorded separately and are not labeled false positives. The manifest stores all candidate indices.

The immutable inserted-cut field is separate from sparse simulated event lists: correct [91], missed [], correct plus one artificial extra (not within five frames of 91 and not frame 1), or a single event shifted by ±2 or ±3 frames. Seed is 42 plus the one-based sample number, plus 100 for validation. Simulated extra events are wrong relative to the inserted edit only. Neither footage nor labels change.

Validation reuses five original sources and is development evaluation, not the official independent DHF1K test benchmark. Some source windows may overlap within a split. Viewers did not watch these new edits; actual post-cut attention could differ. Dissolves would blend content and require a separate labeling/evaluation protocol; original maps cannot simply be called human annotations for a blend.

## Verified Phase 8 results

Generated and decoded 20 training and 10 validation FFV1 videos: 3,600 + 1,800 frames, 30 inserted cuts at frame 91. All 5,400 decoded frames matched source pixels. Independent manifest audit confirmed all mappings, decoded the 4,207 distinct original density/fixation pairs at 640×360, and found 30 unique sample IDs, 30 unique unordered pairs and zero shared source IDs between splits.

Training source reuse: three times each: 001, 041, 081, 201, 241, 281, 361, 441, 521, 561; twice each: 121, 161, 321, 401, 481. Validation: 601, 621, 641, 661, 681 four times each.

| Split | Horizontal shift px (min/median/max) | 2D displacement px | Density overlap |
|---|---|---|---|
| Train | -151.50 / -3.45 / 340.14 | 6.50 / 72.21 / 340.95 | 0.00011 / 0.14303 / 0.54966 |
| Validation | -120.08 / -7.43 / 150.74 | 3.18 / 46.51 / 168.92 | 0.00239 / 0.07385 / 0.41139 |

ContentDetector: exact and ±2 hit rates both 19/20 train, 10/10 validation; missed train_10. Four other training candidates and one other validation candidate. AdaptiveDetector: 20/20 and 10/10 at both tolerances; no other candidates. These are inserted-edit hit rates, not general-purpose accuracy.

[Plots and contact sheets](../outputs/plots/cut_dataset/). Core suite: 49 passed, 1 skipped in 29.66 s.
