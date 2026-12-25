# Phase 5: pretrained UNISAL baseline

[Droste, Jiao & Noble, ECCV 2020](https://arxiv.org/abs/2003.05477) · [official implementation at the pinned revision](https://github.com/rdroste/unisal/tree/7f8ca1a7ecb3dbc1bf7fca837cb6186a85ac27d9) · [distributed checkpoint](https://github.com/rdroste/unisal/blob/7f8ca1a7ecb3dbc1bf7fca837cb6186a85ac27d9/training_runs/pretrained_unisal/weights_best.pth). The repository is Apache-2.0; retain upstream notices and cite the paper. The checkpoint ships in the same repository; no separate checkpoint license was identified. Dataset terms still apply.

The clean checkout matches official HEAD. Checkpoint: 15,368,928 bytes; SHA-256 4a9157411f1741d588b15670d15295e998805648b8b6348599fe447298338481; Git blob f06b52c56405bbf11b40cf1b4307573aa4035bea. The wrapper checks its fingerprint before CPU weights-only deserialization and strict state-dict loading. Disabling the redundant backbone initialization does not omit CNN parameters from the restored model.

## Reproduce from the repository root (PowerShell)

On a fresh checkout with the validated DHF1K manifest and original files available:

```powershell
git clone https://github.com/rdroste/unisal models/baseline/unisal
git -C models/baseline/unisal checkout --detach 7f8ca1a7ecb3dbc1bf7fca837cb6186a85ac27d9
py -3.11 -m venv .venv-unisal
.\.venv-unisal\Scripts\python.exe -m pip install -r requirements-unisal.txt
.\.venv-unisal\Scripts\python.exe -m pip check
.\.venv-unisal\Scripts\python.exe -m scripts.run_unisal_baseline --source 601 --max-frames 12 --chunk 1
.\.venv-unisal\Scripts\python.exe -m scripts.run_unisal_baseline --source 601 621 641 661 681 --split validation --start-frame 1 --chunk 6 --threads 4 --device cpu
.\.venv-unisal\Scripts\python.exe -m pytest -qs tests/test_unisal_baseline.py
```

Upstream specifies Torch 1.0, OpenCV 3.4 and CUDA 9.2, leaving Python and torchvision unpinned. Rather than install that historical GPU stack, the isolated Windows environment uses Python 3.11.9, Torch 2.7.1+cpu, torchvision 0.22.1+cpu, NumPy 1.26.4, OpenCV 4.10.0.84 and SciPy 1.13.1. See [all baseline pins](../requirements-unisal.txt). No upstream edits, training or core environment changes required.

## Inference contract

MobileNetV2 encoder, residual mobile ConvGRU (256 hidden channels), skip-connected decoder, learned Gaussian priors and domain-specific adaptation, batch normalization and smoothing. Use the checkpoint's DHF1K branch, not static-image bypass. Total parameters: 3,714,872. PIL Lanczos resizes uint8 RGB to H×W = 224×384, then scales to [0,1] and normalizes by RGB means (0.485,0.456,0.406) and standard deviations (0.229,0.224,0.225). Input [1,T,3,224,384]; target-resolution output [1,T,1,360,640] is spatial log density. Exponentiate and normalize to native-resolution float32 unit mass. Plot color scales are display-only.

At 30 FPS, each of five independent phase offsets runs at 6 FPS. Carry the offset's hidden state through chunks; initialize from None (upstream zeros) for every new source. Interleave outputs into their original one-based indices. T is at most 6 in the full run. A noninitial start frame is a cold-start excerpt, not equivalent to processing its preceding context. No added temporal smoothing or shot reset.

## Verified results on local validation sources

| Video | Inclusive frame range | Model seconds | End-to-end seconds |
|---|---|---:|---:|
| 601 | 1–739 | 204.09 | 244.20 |
| 621 | 1–414 | 171.72 | 198.82 |
| 641 | 1–420 | 96.84 | 113.17 |
| 661 | 1–465 | 106.58 | 125.51 |
| 681 | 1–849 | 195.57 | 234.41 |

The full-run profile files under [predictions](../outputs/heatmaps/unisal/validation/) record a shared load of 0.565 s and warm-up of 0.201 s, excluded from the totals. Across 2,887 frames: dataset reads 61.87 s, preprocessing 38.56 s, model 774.80 s, output writing/plots 26.49 s; wall time 916.11 s including other overhead. Model throughput 3.73 FPS (268.4 ms/frame amortized); end-to-end 3.15 FPS (317.3 ms/frame). Laptop CPU, four Torch threads; neither single-frame latency percentiles nor Android measurements.

All saved NPY files checked against manifest indices, dimensions, dtype, finiteness, nonnegativity and unit mass. Five consecutive-frame comparison panels in [plots](../outputs/plots/) show RGB, human density, prediction and overlay. The actual pretrained 12-frame 601 check matched the official Trainer inference path (maximum absolute probability difference 2.55e-10; rtol 1e-4, atol 1e-9). Chunked and full subsequences agreed; processing another source did not change repeated predictions. Core tests: 24 passed. Baseline integration tests: 3 passed, one upstream meshgrid deprecation warning. Baseline pip check passed.

These five complete clips are not the complete 100-video validation partition. The pinned DHF1K run config reserves IDs 601–700 for validation. No benchmark accuracy, cut-recovery or mobile speed claim is made; these predictions are the unmodified reference for later phases.
