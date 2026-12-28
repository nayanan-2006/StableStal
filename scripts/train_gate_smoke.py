"""One train-only truncated KL step; deliberately not a trained research model."""
import hashlib
import json
from itertools import islice

import cv2
import numpy as np
import torch

from scripts.run_cut_gate import frames
from src.preprocessing.dataset_manifest import ROOT,official_split
from src.saliency.stablesal_model import StableSal


def fingerprint(model):
    h=hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model=StableSal()
    s=next(s for s in json.loads((ROOT/"data/processed/cut_dataset/manifest.json").read_text())["samples"] if s["id"]=="train_01")
    assert s["split"]=="train" and all(official_split(int(seg["source"]))=="train" for seg in s["segments"])
    dataset=list(frames(s))
    prev=None
    changes={}
    for f in dataset:
        thumb=cv2.resize(f["rgb"],(32,18),interpolation=cv2.INTER_AREA).astype(np.float32)
        changes[f["index"]]=float(abs(thumb-prev).mean()/255) if prev is not None else 0.
        prev=thumb
    before=fingerprint(model.base.model)
    original={k:v.clone() for k,v in model.base.model.state_dict().items()}
    with torch.no_grad():
        _,context=model.group(dataset[75:90:5],[None],None,(),changes,"learned",None)
    logp,_=model.group(dataset[90:105:5],[h.detach() for h in context],86,(91,),changes,"learned",None)
    labels=[]
    for i in (91,96,101):
        m=cv2.imread(str(ROOT/s["frames"][i-1]["density"]),0).astype(np.float32)
        labels.append(torch.from_numpy(m/m.sum(dtype=np.float64)).float())
    gt=torch.stack(labels)
    prediction=logp[0,:,0]
    assert torch.isfinite(prediction).all() and torch.allclose(prediction.exp().sum((-1,-2)),torch.ones(3),atol=2e-5)
    loss=torch.nn.functional.kl_div(prediction,gt,reduction="batchmean")
    opt=torch.optim.Adam(model.gate.parameters(),lr=.001)
    old=torch.cat([p.detach().flatten() for p in model.gate.parameters()]).clone()
    loss.backward()
    grad=torch.cat([p.grad.flatten() for p in model.gate.parameters()])
    assert torch.isfinite(loss) and torch.isfinite(grad).all() and grad.norm()>0
    opt.step()
    new=torch.cat([p.detach().flatten() for p in model.gate.parameters()])
    changed=[k for k,v in model.base.model.state_dict().items() if k not in original or not torch.equal(v,original[k])]
    assert not torch.equal(old,new), (old,new,grad)
    assert set(changed)<= {"rnn.cell_list.0.drop_mask_1"}, changed
    assert fingerprint(model.base.model)==before
    path=ROOT/"models/checkpoints/cut_gate_smoke.pt"
    if path.exists():
        check=StableSal()
        check.load(path)
        assert all(torch.allclose(a,b) for a,b in zip(check.gate.parameters(),model.gate.parameters()))
    else:
        model.save(path)
    # Exercise each real event list at its first affected offset on actual pixels.
    variants={}
    with torch.no_grad():
        for name,events in s["simulated_events"].items():
            k=events[0] if events else 91
            if k<=5:
                k+=5
            trace=[]
            warm=dataset[(k-1)%5:k-1:5]
            _,prior=model.group(warm,[None],None,tuple(sorted(events)),changes,"learned",None)
            model.group([dataset[k-1]],prior,k-5,tuple(sorted(events)),changes,"learned",trace)
            variants[name]=trace[0]
    result=dict(sample=s["id"],context=[76,81,86],post=[91,96,101],loss=loss.item(),grad=grad.tolist(),
                grad_norm=grad.norm().item(),before=old.tolist(),after=new.tolist(),frozen_hash=before,
                unchanged=True,changed_runtime_buffers=changed,variants=variants)
    out=ROOT/"outputs/metrics/cut_gate"
    out.mkdir(parents=True,exist_ok=True)
    (out/"training_smoke.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()



