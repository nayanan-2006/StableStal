"""Truncated all-five-stream training on the first training edit only."""
import json
from itertools import islice
import cv2
import numpy as np
import torch
from scripts.temporal_data import catalog,window,ROOT,REPORT
from scripts.train_gate_smoke import fingerprint
from scripts.run_cut_gate import frames
from src.saliency.stablesal_model import StableSal
from src.losses.flow_masks import reliable
from src.losses.temporal_consistency import consistency


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    sources,edits=catalog()
    s=edits["train_01"]
    assert s["split"]=="train"
    cached=dict(window(s,sources,edits))
    assert cached[90] is None
    data={f["index"]:f for f in islice(frames(s),79,95)}
    changes={}
    prev=None
    for i,f in data.items():
        img=cv2.resize(f["rgb"],(32,18),interpolation=cv2.INTER_AREA).astype(np.float32)
        changes[i]=float(abs(img-prev).mean()/255) if prev is not None else 0.
        prev=img
    model=StableSal()
    frozen=fingerprint(model.base.model)
    params=list(model.gate.parameters())
    before=torch.cat([p.detach().flatten() for p in params]).clone()
    logmaps=[]
    for i in range(91,96):
        with torch.no_grad():
            _,ctx=model.group([data[i-10],data[i-5]],[None],None,(),changes,"learned",None)
        logp,_=model.group([data[i]],ctx,i-5,(91,),changes,"learned",None)
        logmaps.append(logp[0,0])
    logs=torch.stack(logmaps)
    targets=[]
    for i in range(91,96):
        m=cv2.imread(str(ROOT/s["frames"][i-1]["density"]),0).astype(np.float32)
        targets.append(torch.from_numpy(m/m.sum()))
    kl=torch.nn.functional.kl_div(logs[:,0],torch.stack(targets),reduction="batchmean")
    f,b=[torch.cat([cached[i][j] for i in range(91,95)]) for j in (0,1)]
    raw,counts=consistency(logs[:-1].exp(),logs[1:].exp(),b,reliable(f,b))
    scaled=raw*logs.shape[-1]*logs.shape[-2]
    def gradient(loss):
        return torch.cat([p.flatten() for p in torch.autograd.grad(loss,params,retain_graph=True)])
    tg,sg=gradient(scaled),gradient(kl)
    print("Train-only scale probe:",kl.item(),raw.item(),scaled.item(),sg.norm().item(),tg.norm().item(),flush=True)
    # Small fixed coefficient on density relative to uniform, not native probability/pixel.
    coefficient=.01
    total=kl+coefficient*scaled
    opt=torch.optim.Adam(params,lr=.001)
    total.backward()
    assert torch.isfinite(total) and torch.isfinite(tg).all() and tg.norm()>0 and (counts>0).all()
    assert all(torch.isfinite(p.grad).all() for p in params)
    opt.step()
    after=torch.cat([p.detach().flatten() for p in params])
    assert not torch.equal(before,after) and fingerprint(model.base.model)==frozen
    path=ROOT/"models/checkpoints/temporal_smoke.pt"
    if not path.exists():
        model.save(path)
    check=StableSal()
    check.load(path)
    assert all(torch.equal(p,q) for p,q in zip(params,check.gate.parameters()))
    result=dict(edit=s["id"],frames=list(range(91,96)),excluded_cut=[90,91],kl=kl.item(),raw_temporal=raw.item(),
                scaled_temporal=scaled.item(),lambda_temp=coefficient,total=total.item(),valid_pixels=counts.tolist(),
                grad_scaled_temporal=tg.tolist(),grad_kl=sg.tolist(),before=before.tolist(),after=after.tolist(),frozen_sha256=frozen)
    (REPORT/"training.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
