"""Training-only gradient diagnostics. No optimizer and no model parameter update."""
import json
import cv2
import numpy as np
import torch
from src.preprocessing.expanded_flow import FlowStore,ROOT,OUT,sequential,training_batch,ordered_predictions
from src.saliency.stablesal_model import StableSal
from src.losses.temporal_consistency import consistency
from scripts.train_gate_smoke import fingerprint


def measured(model,store,sid,first):
    edit=sid in store.edits
    row=(store.edits if edit else store.sources)[sid]
    if store.split!="train" or row["split"]!="train":
        raise ValueError("Gradient diagnostics require official train sources")
    path=ROOT/row["path" if edit else "source"]
    events=row["detectors"]["adaptive"]["candidates"] if edit else json.loads((OUT/"candidates"/f"{sid}_adaptive.json").read_text())["cuts"]
    if not edit:
        while any(first-10<k<=first+4 for k in events):
            first+=5
    images={}
    changes={}
    prev=None
    for i,rgb in enumerate(sequential(path,first-11,first+4),first-11):
        images[i]=dict(index=i,rgb=rgb,source_id=sid)
        thumb=cv2.resize(rgb,(32,18),interpolation=cv2.INTER_AREA).astype(np.float32)
        changes[i]=0. if prev is None else float(abs(thumb-prev).mean()/255)
        prev=thumb
    logs=[]
    for i in range(first,first+5):
        with torch.no_grad():
            _,h=model.group([images[i-10],images[i-5]],[None],None,events,changes,"learned",None)
        logp,_=model.group([images[i]],h,i-5,events,changes,"learned",None)
        logs.append([(i,logp[0,0])])
    logs=ordered_predictions(logs,first,first+4)
    gt=[]
    for i in range(first,first+5):
        m=cv2.imread(str(ROOT/row["frames"][i-1]["density"]),0).astype(np.float32)
        gt.append(torch.from_numpy(m/m.sum()))
    kl=torch.nn.functional.kl_div(logs[:,0],torch.stack(gt),reduction="batchmean")
    batch=training_batch(store,sid,first,first+4,events)
    if not batch["count"]: raise ValueError("No eligible supervision")
    left,right=zip(*batch["indices"])
    raw,counts=consistency(logs[list(left)].exp(),logs[list(right)].exp(),batch["backward"],batch["mask"])
    scaled=raw*logs.shape[-2]*logs.shape[-1]
    fractions=batch["mask"].float().flatten(1).mean(1)
    motions=torch.linalg.vector_norm(batch["backward"],dim=1).mean((-1,-2))
    groups={"gate":list(model.gate.parameters()),"readout":list(model.base.model.adaptation_dhf1k.parameters())}
    result=dict(source=sid,first=first,context="post-cut" if edit else "original",pairs=batch["count"],motion=float(motions.mean()),
                valid=float(fractions.mean()),kl=kl.item(),scaled_temporal=scaled.item())
    for label,params in groups.items():
        grads=[torch.cat([p.flatten() for p in torch.autograd.grad(loss,params,retain_graph=True)]) for loss in (kl,scaled)]
        a,b=[v.norm().item() for v in grads]
        result[label]=dict(kl_norm=a,temporal_norm=b,weighted_ratio=.01*b/a if a else None,
                           cosine=torch.nn.functional.cosine_similarity(*grads,dim=0).item())
    return result


def main():
    if (OUT/"gradients.json").exists():
        saved=json.loads((OUT/"gradients.json").read_text())
        if [r["source"] for r in saved]!=["001","041","081","train_01","train_02","train_03"] or not all(r["pairs"]==4 for r in saved):
            raise ValueError("Incomplete gradient study; inspect before rerun")
        print("Reusing all six completed training probes.")
        return
    torch.set_num_threads(4);torch.manual_seed(42)
    store=FlowStore("train")
    model=StableSal()
    before=fingerprint(model.base.model)
    model.base.model.adaptation_dhf1k.requires_grad_(True)
    records=[measured(model,store,sid,16) for sid in ("001","041","081")]
    records.extend(measured(model,store,f"train_{k:02d}",91) for k in (1,2,3))
    assert fingerprint(model.base.model)==before
    (OUT/"gradients.json").write_text(json.dumps(records,indent=2,allow_nan=False))
    print(records)


if __name__=="__main__":
    main()
