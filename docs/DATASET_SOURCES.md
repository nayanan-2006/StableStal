# Phase 4 acquisition record

## DHF1K — primary, initial subset acquired

[Authors' release and terms](https://github.com/wenguanwang/DHF1K) · [authors' Google Drive](https://drive.google.com/drive/folders/1sW0tf9RQMO4RR7SyKhU8Kmbm4jwkFGpQ). The folder listing was accessible anonymously; no registration form is specified. Both authorized download requests returned an HTML virus-scan confirmation page, not RAR bytes. The authors also link Baidu in the README. They specify CC BY 4.0 and request citation of Wang et al. (CVPR 2018 and TPAMI). No research-only clause is stated there. Preserve attribution and keep footage out of Git.

The public listing contains video.rar (3.76 GB) and annotation.rar (3.62 GB), not individual annotated source downloads. Those displayed sizes total about 7.38 GB **before extraction**. No raw gaze archive, code archive or Hollywood/UCF data is needed. Do not mistake the size quoted for Hollywood-2 for the size of DHF1K.

1. Bulk transfer is approved. Manually download [video.rar](https://drive.google.com/file/d/1UEFQmRdDbtVT-ePjMZVrv9oVV0ra631s/view) and [annotation.rar](https://drive.google.com/file/d/1zs63yz_MvIvKLV2Gv7SGnYtK3os_TDcl/view) into `data/raw/DHF1K/archives/` with the original filenames. For a reproducible initial coverage sample, take IDs 001, 041, …, 561 (15 train) and 601, 621, 641, 661, 681 (5 validation). This is range coverage, not a claim of class balance.
2. Keep original names and hierarchy under `data/raw/DHF1K/`. Source IDs 001–600 are train; 601–700 validation; 701–1000 test. Test labels are withheld; follow the authors' submission procedure, never impute them.
3. The release documents AVI video, separate per-source PNG density and binary fixation directories, and an official frame-extraction script. Verify actual names, first index, resolution, file counts and frame alignment after extraction. These have now been verified on the initial subset (see below). Do not index a fixation PNG as a continuous density.
4. Record inspected sources as described in the [README](../README.md), then run preparation and inspection. Keep derived clips keyed to the original source ID and official split.

### Local acquisition and mapping

Both archives were supplied manually. Sizes and locally computed SHA-256 fingerprints (not author-published checksums):

| Archive | Bytes | SHA-256 |
|---|---:|---|
| video.rar | 4,032,563,381 | 0a9da0d057a22217e3ab513515d04325c3478b3bb57ebcefbd9178e70d25875b |
| annotation.rar | 3,888,600,981 | 9216c1b9a5b7e8541bf14aa5097bc451dff1b7411620b05ab7f69531c7a6af95 |

Full archive decompression completed without error. Extract only the selected video/NNN.AVI and annotation/NNNN/{maps,fixation} directories. The [authors' generate_frame.m](https://drive.google.com/file/d/1zMQu2QESIbqBUcc39gt330Yo-aRNNB_e/view) numbers the first decoded frame 0001, not 0000. This agrees with the observed PNG numbering. All 20 AVI streams are MPEG-4 Part 2, 640×360, 30 fps. The 11,639 decoded frames align with 11,639 density PNGs and 11,639 binary fixation PNGs at native resolution. The loader did not require format changes.

## DAVIS 2017 — independent boundary check only

[Official downloads](https://davischallenge.org/davis2017/code.html) · [2017 rules](https://davischallenge.org/challenge2017/rulesdates.html) · [challenge paper](https://arxiv.org/abs/1704.00675). Semi-supervised partitions: 60 train, 30 validation, 30 test-dev, 30 test-challenge. Public train/val includes frame images and indexed, per-object segmentation masks, **not fixation maps**. Public test archives supply first-frame annotations; dense test scoring is server-side. Use the 2017 split lists, not 2019 unsupervised partitions. The official 480p TrainVal ZIP returned HTTP 200 anonymously and Content-Length 832,766,765 bytes; no archive downloaded. Use the TrainVal 480p link for the later boundary check. The organizers license new annotations under CC BY 4.0; that does not establish blanket rights to underlying footage. Verify clip-specific reuse before redistribution.

## NTIRE 2026 — separate mouse-tracking evaluation

[Organizers' repository](https://github.com/msu-video-group/NTIRE26_Saliency_Prediction) · [official data host](https://huggingface.co/datasets/ANDRYHA/VideoSaliencyChallenge) · [challenge report](https://arxiv.org/abs/2604.14816). Public dataset listing and split JSON accessible anonymously. Actual split JSON counts: 1,200 train, 300 public test, 500 private test; no separate validation partition listed. Post-challenge test ground truth has been released. The organizers specify CC-BY; retain per-video attribution/license metadata from VideoInfo.json. Unlike DHF1K, observers used a mouse with audio enabled.

Use the organizers' named archives: Videos.zip (35,589,723,454 bytes), SaliencyTrain/Test (12,975,715,212 / 8,152,613,826 bytes) and FixationsTrain/Test (1,458,853,236 / 307,685,626 bytes). Continuous saliency is distributed as compressed 10-bit map videos. For fixation metrics use per-frame coordinate JSON, not the lossy binary PNG previews. Follow TrainTestSplit.json and the official evaluation code. Only listing/split metadata inspected; no media or annotations acquired.


