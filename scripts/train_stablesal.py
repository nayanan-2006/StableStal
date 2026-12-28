"""FP32 one-clip updates. Checkpoint at clip boundaries; never infer teachers."""
import argparse
import hashlib
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from torch.nn import functional as F
from src.saliency.stablesal_model import StableSal, CHECKSUM
from src.losses.boundary_alignment import objective,boundary_loss
from src.losses.temporal_consistency import consistency


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def atomic(path,writer):
    tmp=path.with_suffix(path.suffix+".partial")
    with tmp.open("wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def document(path,data):
    atomic(path,lambda f:f.write(json.dumps(data,indent=2,allow_nan=False).encode()))


def frozen_hash(model):
    h=hashlib.sha256()
    for name,t in list(model.named_parameters())+list(model.named_buffers()):
        if not t.requires_grad and not name.split(".")[-1].startswith("drop_mask_"):
            h.update(name.encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def schedule(entries,step,seed):
    epoch,pos=divmod(step,len(entries))
    order=list(range(len(entries)))
    random.Random(seed+epoch).shuffle(order)
    return entries[order[pos]]


def forward(model,entry,data,arm,step,device,cfg):
    start,end=entry["start"],entry["end"]
    rgb=data["rgb"]
    if len(rgb)!=end-start+12 or entry["split"]!="train":
        raise ValueError("clip length or split mismatch")
    changes={}
    frames={}
    prev=None
    for i,img in enumerate(rgb,start-11):
        frames[i]=dict(index=i,rgb=img,source_id=entry["source"])
        thumb=cv2.resize(img,(32,18),interpolation=cv2.INTER_AREA).astype(np.float32)
        changes[i]=0. if prev is None else float(np.abs(thumb-prev).mean()/255)
        prev=thumb
    events=set(entry["events"])
    cut=entry["cut"]
    scenario="adaptive"
    if cut:
        scenario=("correct","missed","shifted","extra")[(step//len(cfg["clips"]))%4]
        events.discard(cut)
        if scenario!="missed": events.add(cut+2 if scenario=="shifted" else cut)
        if scenario=="extra": events.add(cut-3)
    events=sorted(events)
    mode="learned" if arm in "BDE" else "continuous"
    preds={}
    for offset in range(min(5,end-start+1)):
        i=start+offset
        with torch.no_grad():
            _,state=model.group([frames[i-10],frames[i-5]],[None],None,events,changes,mode,None)
        indices=list(range(i,end+1,5))
        logp,_=model.group([frames[k] for k in indices],state,i-5,events,changes,mode,None)
        preds.update(zip(indices,logp[0],strict=True))
    logs=torch.stack([preds[k] for k in range(start,end+1)])
    def tensor(name): return torch.from_numpy(data[name]).to(device)
    gt=tensor("gt").float()
    kl=F.kl_div(logs[:,0],gt/gt.sum((-2,-1),keepdim=True),reduction="batchmean")
    indices=data["indices"]
    temporal=logs.sum()*0
    if arm in "BCE" and len(indices):
        l,r=indices.T.tolist()
        temporal=consistency(logs[l].exp(),logs[r].exp(),tensor("backward"),tensor("reliable"))[0]*gt.shape[-1]*gt.shape[-2]
    boundary=logs.sum()*0
    if arm in "BCD":
        boundary=boundary_loss(logs,tensor("targets"),tensor("eligible"))
    total=objective(kl,temporal,boundary,saliency_weight=cfg["kl"],temporal_weight=cfg["temporal"],boundary_weight=cfg["boundary"])
    return total,dict(kl=kl.item(),temporal=temporal.item(),boundary=boundary.item(),total=total.item(),
                      eligible=data["eligible"].tolist(),pairs=len(indices),excluded=entry["excluded"],scenario=scenario)


def train(a):
    cfg=json.loads(a.config.read_text(encoding="utf-8-sig"))
    entries=json.loads(a.manifest.read_text())
    if [(e["source"],e["start"]) for e in entries]!=[tuple(c) for c in cfg["clips"]]:
        raise ValueError("manifest/config mismatch")
    signature=dict(config=cfg,manifest=sha(a.manifest),base=CHECKSUM,arm=a.arm,device=a.device,
                   budget=a.steps,version=1,torch=str(torch.__version__))
    seed=cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=StableSal()
    model.base.model.to(a.device).eval()
    projection=model.base.model.adaptation_dhf1k.requires_grad_(True)
    gate=model.gate.to(a.device).requires_grad_(a.arm in "BDE")
    params=dict([("projection."+n,p) for n,p in projection.named_parameters()]+
                [("gate."+n,p) for n,p in gate.named_parameters() if p.requires_grad])
    initial={n:p.detach().clone() for n,p in params.items()}
    frozen=frozen_hash(model.base.model)
    optimizer=torch.optim.Adam(params.values(),lr=cfg["lr"])
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=1,gamma=1.)
    latest=a.run/"latest.json"
    rows=[]
    if latest.exists():
        pointer=json.loads(latest.read_text())
        path=a.run/pointer["file"]
        if sha(path)!=pointer["sha"]: raise ValueError("checkpoint digest mismatch")
        ck=torch.load(path,map_location="cpu",weights_only=True)
        if ck["signature"]!=signature or ck["frozen"]!=frozen: raise ValueError("incompatible resume")
        with torch.no_grad():
            for n,p in params.items(): p.copy_(ck["params"][n])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        torch.set_rng_state(ck["rng"])
        random.setstate(ck["python_rng"])
        st=ck["numpy_rng"]
        np.random.set_state((st[0],st[1].numpy(),*st[2:]))
        if a.device=="cuda": torch.cuda.set_rng_state_all(ck["cuda_rng"])
        rows=ck["history"]
        if len(rows)!=ck["cursor"]: raise ValueError("sampler cursor mismatch")
    if a.device=="cuda": torch.cuda.reset_peak_memory_stats()
    for step in range(len(rows),min(a.steps,a.stop_after or a.steps)):
        tick=time.perf_counter()
        e=schedule(entries,step,seed)
        path=a.manifest.parent/e["file"]
        if sha(path)!=e["sha"]: raise ValueError(f"invalid shard {path}")
        optimizer.zero_grad(set_to_none=True)
        with np.load(path,allow_pickle=False) as data:
            loss,row=forward(model,e,data,a.arm,step,a.device,cfg)
        loss.backward()
        norms={}
        for group in ("gate","projection"):
            gs=[p.grad.flatten() for n,p in params.items() if n.startswith(group)]
            if gs:
                norm=torch.cat(gs).norm()
                if not norm.isfinite(): raise ValueError("nonfinite gradient")
                norms[group]=norm.item()
        if not loss.isfinite(): raise ValueError("nonfinite objective")
        optimizer.step()
        scheduler.step()
        if a.device=="cuda": torch.cuda.synchronize()
        elapsed=time.perf_counter()-tick
        rows.append(dict(row,step=step+1,source=e["source"],start=e["start"],keys=e["keys"],norms=norms,
                         lr=optimizer.param_groups[0]["lr"],seconds=elapsed,fps=len(e["keys"])/elapsed,
                         rss=psutil.Process().memory_info().rss,peak_cuda=torch.cuda.max_memory_allocated() if a.device=="cuda" else 0))
        if frozen_hash(model.base.model)!=frozen: raise ValueError("frozen parameters/buffers changed")
        st=np.random.get_state()
        ck=dict(signature=signature,cursor=step+1,frozen=frozen,history=rows,params={n:p.detach().cpu() for n,p in params.items()},
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),
                python_rng=random.getstate(),numpy_rng=(st[0],torch.tensor(st[1].astype(np.int64)),*st[2:]),
                cuda_rng=torch.cuda.get_rng_state_all() if a.device=="cuda" else [])
        path=a.run/f"step_{step+1:06}.pt"
        atomic(path,lambda f:torch.save(ck,f))
        document(latest,dict(file=path.name,sha=sha(path)))
        atomic(a.run/"progress.jsonl",lambda f:f.write("".join(json.dumps(r)+"\n" for r in rows).encode()))
        print(step+1,e["source"],row["total"],flush=True)
    updates={n:float((p.detach()-initial[n]).norm()) for n,p in params.items()}
    document(a.run/"summary.json",dict(status="complete" if len(rows)==a.steps else "paused",steps=len(rows),
             updates=updates,frozen=frozen,history=rows,device=a.device))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=list("ABCDE"),default="B")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--steps",type=int,default=2)
    p.add_argument("--stop-after",type=int)
    p.add_argument("--config",type=Path,default=Path("configs/trainer.json"))
    p.add_argument("--manifest",type=Path,default=Path("outputs/training_shards/pilot/manifest.json"))
    p.add_argument("--run",type=Path,required=True)
    a=p.parse_args()
    if a.steps<1 or (a.stop_after is not None and not 1<=a.stop_after<=a.steps): p.error("invalid budget")
    a.run.mkdir(parents=True,exist_ok=True)
    train(a)
