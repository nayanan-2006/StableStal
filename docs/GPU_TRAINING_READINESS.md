# Phase 13A: cloud GPU readiness

Planning delivered; hardware acceptance pending. No production training, extraction, uploads or new teacher runs. See [expansion scenarios](PHASE13_DATASET_EXPANSION_PLAN.md) and [matched controls](PHASE13_EXPERIMENT_DESIGN.md).

## What runs today

Independent official UNISAL (pinned code and hash), stride-five recurrent groups, learnable interval-event gate, native KL, flow reliability/cut exclusion, compact canonical boundary labels and all three differentiable objectives exist. [Original baseline](BASELINE_EVALUATION.md): five-video macro CC .52105, NSS 3.18931, SIM .38925, AUC .92404. Use the unchanged [evaluation protocol](EVALUATION_PROTOCOL.md). [Boundary report](BOUNDARY_LOSS_IMPLEMENTATION.md) shows sparse eligibility and conflicting gradients; no demonstrated trained student gain. The current probes are not an epoch trainer. Baseline preprocessing creates CPU tensors; StableSal.group stacks them on CPU, and prediction export assumes CPU NumPy. The adapter is not an nn.Module with a single .to() method. Upstream recurrent initialization uses default CUDA device: test one visible GPU first. Do not patch the upstream control.

Missing: private device-aware student adapter and data transfer, complete split-aware clip batching, detached interleaved TBPTT/state reset, optimizer/scheduler/AMP strategy, deterministic sampler with restart cursor, logging/checkpoints, validation/early stopping, cloud parity and throughput evidence. Freeze BN statistics and dropout as in eval-mode control while enabling gradients on explicitly named private parameters. Keep offline teachers out of the training environment.

## Manual preflight on either service

Use only a free accelerator personally available to you. [Colab FAQ](https://research.google.com/colaboratory/faq.html): VM lifetimes, accelerators and usage limits vary. [Kaggle notebook settings](https://www.kaggle.com/docs/notebooks): inspect the accelerator selector, remaining allowance, internet access, runtime limits and output persistence in your own account. No particular GPU, quota, background execution or session duration verified. Do not assume closing a browser preserves a run.

1. Stage a private project tarball yourself. For this preflight it needs only project code, requirements and the independent models/baseline/unisal checkout including its checkpoint. Preserve relative paths (tar root contains scripts/, src/, models/, requirements-gpu.txt). No dataset needed. Record tar SHA-256 on laptop with Get-FileHash; verify after transfer. Never share raw videos, private outputs or credentials publicly.
2. Colab: create notebook, Runtime → Change runtime type → GPU. Mount your own Drive using the Files panel; place the tar in MyDrive/stablesal/project.tar. In a shell cell use the Colab setup below. Kaggle: create private notebook, attach your private input containing project.tar; enable an available GPU and internet for package installation. Adjust the input slug to the one actually shown in Files. Use Kaggle setup instead. Run shell blocks in a single %%bash cell (shell variables do not persist between cells).

~~~bash
# Colab setup:
PROJECT_TAR=/content/drive/MyDrive/stablesal/project.tar
WORK=/content/stablesal
REPORT=/content/drive/MyDrive/stablesal/results
# Kaggle alternative: replace the preceding three lines:
# PROJECT_TAR=/kaggle/input/stablesal-private/project.tar
# WORK=/kaggle/working/stablesal
# REPORT=/kaggle/working/stablesal-results
set -euo pipefail
nvidia-smi
df -h
sha256sum "$PROJECT_TAR"   # compare with the recorded local digest before extracting
mkdir -p "$WORK" "$REPORT"
tar -xf "$PROJECT_TAR" -C "$WORK"
cd "$WORK"
# Isolate from the notebook kernel. uv can provision 3.11 if not preinstalled.
python -m pip install --user uv==0.8.15
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.11
uv venv --python 3.11 --seed .gpu-env
PY=.gpu-env/bin/python
"$PY" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install -r requirements-gpu.txt
"$PY" -m pip check
RUN="$REPORT/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN"
nvidia-smi > "$RUN/driver.txt"
"$PY" -m pip freeze > "$RUN/environment.txt"
"$PY" -m scripts.check_gpu_readiness --try-bf16 --report "$RUN/readiness.json" 2>&1 | tee "$RUN/preflight.log"
~~~

Use the [official matching Linux wheels](https://pytorch.org/get-started/previous-versions/) with a compatible NVIDIA driver. Wheel CUDA runtime != local toolkit version. Fail rather than silently installing CPU wheels or replacing the system driver. Pinned direct dependencies are in [requirements-gpu.txt](../requirements-gpu.txt); retain actual resolved environment lock with each run. If downloads are disabled, stage a compatible private wheelhouse manually. Colab Drive is persistent but unsuitable for hot small-file random access. Kaggle working files are session-local until saved/downloaded: save a **private notebook output version** or copy/export verified checkpoints before session expiry, reattach privately as read-only input next session. Test saving and restoring a dummy checkpoint across sessions before relying on unattended jobs. If account limits prevent durable periodic export, use shorter jobs, not an unprotected overnight session.

PASS from the bounded script means synthetic native-grid FP32 forward/backward and CPU/CUDA density parity (total variation <=.001), not training readiness. Optional BF16 autocast tests output TV <=.02 and finite gradients; unsupported BF16 is skipped, not certified. Keep FP32 master params, log-density normalization, KL, temporal warps/reductions and boundary reductions FP32 initially; separately test FP16 with scaler, zero/near-zero/all-rejected batches and parity of actual gate/readout gradients and validation metrics. Disable mixed precision if unstable. No optimizer step in the diagnostic. [Local negative preflight](../outputs/metrics/gpu_readiness/local.json): verified official SHA and parameter counts, expected exit 1 (CPU-only). CPU reference half of diagnostic separately produced 1×1×360×640, mass 1.0000006. No measured cloud VRAM, speed or minimum GPU requirement.

## Resource ledger

* Measured parameter counts: base 3,714,872, gate 3, DHF1K projection 65 already included in base. FP32 resident weights 14,859,500 bytes incl. gate; buffers extra. Gradient + two Adam moments add 12 bytes/trainable scalar: 36 bytes gate-only, 816 gate+projection; full fine-tune would add ~44.6 MB. Adam step metadata, allocator and workspace extra. Full private FP32 state checkpoint ~15 MB plus buffers; delta weights + two moments for 68 scalars ~816 bytes plus serialization, step, RNG, scheduler, sampler and immutable base reference. Budget >=3 generations and verify actual serialized size.
* At 640×360 one FP32 density/log-map is 921,600 bytes. Five steps with prediction, probability and GT copies ~13.82 MB; four native bidirectional XY flow pairs ~14.75 MB plus ~0.92 MB boolean reliability. Five eligible boolean boundary masks <=1.152 MB; zero eligible => no dense mask rows. Packed on disk is not the training layout.
* Activation examples, not peak: 5×3×224×384 FP32 input 5.16 MB; five 256×7×12 FP32 hidden states ~0.43 MB; one 64×56×96 feature ~1.38 MB per step. Intermediate decoder/ConvGRU gates, retained graphs across steps, pooling indices, autograd saves, convolution/warp workspaces, CUDA context and prefetch make peak materially higher. Do not add parameter count to inputs and call that minimum VRAM. Start B=1, five target frames with detached history; log synchronized peak allocated/reserved and free VRAM after warm-up before increasing B or unroll. Real throughput/precision comparison requires same actual clip without SAM/RAFT.
* Compact flow pair read ~0.924 MB, restored native arrays ~3.69 MB/pair before reliability. Four pairs alone ~3.7 MB disk reads per clip; measure seek/decode, verification, collation, pinned transfer, synchronized compute, and write time separately. For example 10.9 GB transfer at sustained 50 Mbit/s takes ~29 minutes ignoring overhead; not a measured transfer rate. Use private per-source shards with manifest SHA-256; verify before extraction on local scratch. Stage only active partitions/flow shards; read-only manifests plus source/checkpoint hashes must match. Reserve room for both transfer shards and materialized working set; never copy all experiment outputs or venvs.

**Prototype fast path:** use the [qualification notebook](../notebooks/colab_qualification.ipynb) with the [private qualification ZIP](../outputs/colab/stablesal-qualification.zip). No dataset staging until qualification passes. Rebuild via python -m scripts.package_colab_qualification; compare the printed SHA with the notebook before uploading.
