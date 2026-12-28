"""Bounded cloud preflight. Synthetic two-frame recurrence, no optimizer or teacher."""
import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
import torchvision

from src.saliency.unisal_baseline import Baseline, CHECKSUM
from src.saliency.cut_gate import CutGate
from src.saliency.cut_aware_state import suppress
from src.losses.boundary_alignment import boundary_loss


def probe(model, gate, inputs, device, amp=False):
    model.to(device)
    gate.to(device)
    x = inputs.to(device)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp):
        with torch.no_grad():
            _, state = model(x[:, :1], return_hidden=True, source="DHF1K",
                             static=False, target_size=(360, 640))
        strength = gate(x.new_tensor([1., .3]))
        result, _ = model(x[:, 1:], h0=[suppress(state[0], strength)], return_hidden=True,
                          source="DHF1K", static=False, target_size=(360, 640))
    logp = result[:, 0].float()
    target = torch.zeros_like(logp, dtype=torch.bool)
    target[..., 100:180, 130:260] = True
    loss = boundary_loss(logp, target, torch.ones(1, dtype=torch.bool, device=device))
    gradients = torch.autograd.grad(loss, [*gate.parameters(), *model.adaptation_dhf1k.parameters()])
    if not all(torch.isfinite(g).all() for g in gradients):
        raise ValueError("nonfinite gradients")
    probs = logp.detach().exp()
    if not torch.isfinite(probs).all() or abs(float(probs.sum())-1) > .001:
        raise ValueError("invalid output probability mass")
    return probs.cpu()


def inspect(report, try_amp):
    report.update(python=platform.python_version(),torch=str(torch.__version__),
                  torchvision=str(torchvision.__version__),cuda_build=torch.version.cuda,
                  cuda_available=torch.cuda.is_available(),checkpoint_sha=CHECKSUM)
    torch.manual_seed(13)
    torch.set_num_threads(4)
    model = Baseline().model.requires_grad_(False)
    gate = CutGate()
    model.adaptation_dhf1k.requires_grad_(True)
    report.update(base_parameters=sum(p.numel() for p in model.parameters()),
                  gate_parameters=sum(p.numel() for p in gate.parameters()),
                  projection_parameters=sum(p.numel() for p in model.adaptation_dhf1k.parameters()))
    if not report["cuda_available"]:
        raise RuntimeError("CUDA unavailable: no GPU probe or parity measurement")
    if (sys.version_info[:2],str(torch.__version__),str(torchvision.__version__)) != (
            (3,11),"2.7.1+cu126","0.22.1+cu126"):
        raise RuntimeError("unexpected cloud stack; use requirements-gpu.txt")
    report.update(gpu=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
                  free_total_vram=torch.cuda.mem_get_info(),bf16_supported=torch.cuda.is_bf16_supported())
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    x=torch.randn(1,2,3,224,384)
    reference=probe(model,gate,x,"cpu")
    for amp in ([False,True] if try_amp and report["bf16_supported"] else [False]):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start=time.perf_counter()
        actual=probe(model,gate,x,"cuda",amp)
        torch.cuda.synchronize()
        tv=float((reference-actual).abs().sum()/2)
        report["bf16" if amp else "fp32"]=dict(tv_vs_cpu=tv,seconds=time.perf_counter()-start,
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
        if tv > (.02 if amp else .001):
            raise ValueError("synthetic parity outside predeclared TV tolerance")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True)
    parser.add_argument("--try-bf16",action="store_true")
    args=parser.parse_args()
    args.report.parent.mkdir(parents=True,exist_ok=True)
    report=dict(status="FAIL",free_disk=shutil.disk_usage(args.report.parent).free)
    try:
        inspect(report,args.try_bf16)
        report["status"]="PASS"
    except Exception as exc:
        report["error"]=str(exc)
    with tempfile.NamedTemporaryFile(mode="w",dir=args.report.parent,delete=False) as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,args.report)
    print(json.dumps(report,indent=2))
    return int(report["status"]!="PASS")


if __name__=="__main__":
    raise SystemExit(main())
