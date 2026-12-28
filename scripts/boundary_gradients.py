"""Matched training-only gradient decompositions. No persistent parameter updates."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil
import torch
from scripts.expanded_gradients import FlowStore, StableSal, sequential, training_batch, consistency, OUT
from src.training.boundary_data import BoundaryTargets
from src.losses.boundary_alignment import boundary_loss,objective

DEST=Path("outputs/metrics/boundary_loss")


def probe(model,store,targets,sid,start):
    edit=sid in store.edits
    row=(store.edits if edit else store.sources)[sid]
    assert row["split"]=="train"
    events=set(row["detectors"]["adaptive"]["candidates"] if edit else json.loads((OUT/"candidates"/f"{sid}_adaptive.json").read_text())["cuts"])
    if edit: events.add(row["inserted_cut"])
    events=sorted(events)
    idx=list(range(start,start+5))
    frames={}
    changes={}
    prev=None
    for i,img in enumerate(sequential(row["path" if edit else "source"],start-11,idx[-1]),start-11):
        frames[i]=dict(index=i,rgb=img,source_id=sid)
        thumb=cv2.resize(img,(32,18),interpolation=cv2.INTER_AREA).astype("float32")
        changes[i]=0 if prev is None else float(abs(thumb-prev).mean()/255)
        prev=thumb
    pred=[]
    for i in idx:
        with torch.no_grad():
            _,state=model.group([frames[i-10],frames[i-5]],[None],None,events,changes,"learned",None)
        logp,_=model.group([frames[i]],state,i-5,events,changes,"learned",None)
        pred.append(logp[0,0])
    logs=torch.stack(pred)
    gt=torch.from_numpy(np.stack([cv2.imread(row["frames"][i-1]["density"],0) for i in idx])).float()
    gt=gt/gt.sum((-2,-1),keepdim=True)
    kl=torch.nn.functional.kl_div(logs[:,0],gt,reduction="batchmean")
    masks,eligible,keys=targets.batch(sid,idx)
    bound=boundary_loss(logs,masks,eligible)
    batch=training_batch(store,sid,start,idx[-1],events)
    temporal=logs.sum()*0
    if batch["count"]:
        l,r=zip(*batch["indices"])
        temporal=consistency(logs[list(l)].exp(),logs[list(r)].exp(),batch["backward"],batch["mask"])[0]*np.prod(logs.shape[-2:])
    return (kl,temporal,bound),dict(source=sid,indices=idx,keys=keys,eligible=eligible.tolist(),
            pre=sum(bool(e) and i<91 for i,e in zip(idx,eligible)) if edit else None,
            post=sum(bool(e) and i>=91 for i,e in zip(idx,eligible)) if edit else None,
            pairs=batch["count"],excluded=batch["excluded"])


def main():
    tick=perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    store=FlowStore("train")
    targets=BoundaryTargets(store.sources,store.edits)
    model=StableSal()
    readout=model.base.model.adaptation_dhf1k
    readout.requires_grad_(True)
    groups={"gate":list(model.gate.parameters()),"readout":list(readout.parameters())}
    def frozen():
        digest=hashlib.sha256()
        for p in model.base.model.parameters():
            if not p.requires_grad: digest.update(p.detach().numpy().tobytes())
        return digest.hexdigest()
    before=frozen()
    records=[]
    for sid,start in [("041",16),("001",16),("241",16),("train_05",89),("train_18",89)]:
        losses,row=probe(model,store,targets,sid,start)
        row["loss"]=dict(zip(("kl","temporal","boundary"),[x.item() for x in losses]))
        row["conditions"]={}
        for label,tw,bw in [("A",0,0),("B",0,.01),("C",.01,0),("D",.01,.01)]:
            row["conditions"][label]=objective(*losses,temporal_weight=tw,boundary_weight=bw).item()
        for name,params in groups.items():
            vs=[torch.cat([g.flatten() for g in torch.autograd.grad(loss,params,retain_graph=True)]) for loss in losses]
            a,t,b=vs
            cosine=lambda x,y: float(torch.nn.functional.cosine_similarity(x,y,dim=0)) if x.norm()*y.norm()>0 else None
            row[name]=dict(norm=[float(v.norm()) for v in vs],cos_kt=cosine(a,t),cos_kb=cosine(a,b),cos_tb=cosine(t,b),
                           ratio_t=float(t.norm()/a.norm()) if a.norm() else None,ratio_b=float(b.norm()/a.norm()) if a.norm() else None,
                           combined_norm=[float(v.norm()) for v in (a,a+.01*b,a+.01*t,a+.01*(t+b))])
        records.append(row)
    # One steepest-descent boundary step; capped per-group L2 displacement.
    # Epoch-scale training is explicitly out of scope.
    opt={}
    for name,params in groups.items():
        grads=torch.autograd.grad(losses[2],params,retain_graph=True)
        norm=torch.cat([g.flatten() for g in grads]).norm()
        old=[p.detach().clone() for p in params]
        with torch.no_grad():
            for p,g in zip(params,grads): p.add_(g,alpha=-.001/max(float(norm),1e-12))
        opt[name]=float(torch.cat([(p-q).flatten() for p,q in zip(params,old)]).detach().norm())
    after,_=probe(model,store,targets,sid,start)
    assert frozen()==before
    result=dict(records=records,step=dict(before=row["loss"],after=[x.item() for x in after],updates=opt,frozen_sha=before),
                seconds=perf_counter()-tick,peak_bytes=psutil.Process().memory_info().peak_wset)
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/"gradients.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

