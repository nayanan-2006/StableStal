"""Offline temporal evaluation v1; common native masks, no new saliency inference."""
import csv
import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.temporal_data import ROOT,REPORT,catalog,window
from scripts.cache_optical_flow import read_rgb
from src.losses.flow_masks import reliable
from src.losses.flow_warp import warp
from src.evaluation.temporal_metrics import flow_error
from src.reframing.saliency_crop import Predictions

PLOTS=ROOT/"outputs/plots/temporal_consistency"
MODES=("continuous","oracle","detector","soft")


def rgbflow(v,limit):
    dx,dy=v[0].numpy()
    polar=np.zeros((*dx.shape,3),np.uint8)
    polar[:,:,0]=np.mod(np.arctan2(dy,dx)*90/np.pi,180).astype(np.uint8)
    polar[:,:,1]=255
    polar[:,:,2]=np.clip(np.hypot(dx,dy)*255/limit,0,255).astype(np.uint8)
    return cv2.cvtColor(polar,cv2.COLOR_HSV2RGB)


def example(s,i,f,b,mask,p,q):
    path=ROOT/s["path"]
    warped=warp(torch.from_numpy(p)[None,None],b)[0].squeeze().numpy()
    err=np.ma.masked_where(~mask,abs(q-warped))
    limit=max(float(torch.linalg.vector_norm(v,dim=1).max()) for v in (f,b)) or 1.
    fig,axes=plt.subplots(3,3,figsize=(11,7),layout="constrained")
    panels=[(read_rgb(path,i),f"RGB {i}"),(read_rgb(path,i+1),f"RGB {i+1}"),(mask,"Reliable target pixels"),
            (rgbflow(f,limit),"Forward flow"),(rgbflow(b,limit),"Backward flow"),(err,"Masked absolute error"),
            (p,"Previous prediction"),(warped,"Warped previous"),(q,"Current prediction")]
    vmax=max(p.max(),q.max(),warped.max())
    for ax,(im,title) in zip(axes.flat,panels):
        kw=dict(cmap="inferno",vmin=0,vmax=vmax) if title in ("Previous prediction","Warped previous","Current prediction") else {}
        artist=ax.imshow(im,**kw)
        if title=="Masked absolute error":
            fig.colorbar(artist,ax=ax)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{s['id']} · continuous UNISAL · flow hue=direction, brightness 0–{limit:.1f} native px")
    fig.savefig(PLOTS/"within_shot.png")
    plt.close(fig)
    fig,axes=plt.subplots(1,2)
    for ax,k in zip(axes,(90,91)):
        ax.imshow(read_rgb(path,k)); ax.set_title(f"Frame {k}"); ax.axis("off")
    fig.suptitle("Known edit: 90 → 91 excluded; no flow estimated")
    fig.savefig(PLOTS/"excluded_cut.png")
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    PLOTS.mkdir(parents=True,exist_ok=True)
    sources,edits=catalog()
    rows=[]
    summary={}
    for sid,s in edits.items():
        if s["split"]!="validation":
            continue
        caches={m:Predictions((ROOT/"outputs/heatmaps"/("unisal/stitched_validation" if m=="continuous" else "cut_gate/"+m))/sid,sid,s["count"],(360,640)) for m in MODES}
        video={}
        for i,flows in window(s,sources,edits):
            valid=None
            if flows is not None:
                f,b=flows
                valid=reliable(f,b)[0,0].numpy()
            for policy,events in (("oracle",[s["inserted_cut"]]),("adaptive",s["detectors"]["adaptive"]["candidates"])):
                row=dict(video=sid,previous=i,current=i+1,policy=policy)
                rows.append(row)
                if i+1 in events:
                    row["status"]="cut"
                elif valid is None:
                    row["status"]="unavailable_source_pair"
                elif not valid.any():
                    row["status"]="invalid"
                else:
                    row.update(status="eligible",valid_fraction=float(valid.mean()))
                    for m,cache in caches.items():
                        p,q=cache.read(i),cache.read(i+1)
                        row[m]=flow_error(p,q,b[0].permute(1,2,0).numpy(),valid,np.zeros_like(valid))
                        if sid=="validation_01" and i==91 and m=="continuous" and policy=="oracle":
                            example(s,i,f,b,valid,p,q)
        for policy in ("oracle","adaptive"):
            group=[r for r in rows if r["video"]==sid and r["policy"]==policy]
            eligible=[r for r in group if r["status"]=="eligible"]
            cut=sum(r["status"]=="cut" for r in group)
            video[policy]=dict(eligible=len(eligible),cuts=cut,skipped=len(group)-cut-len(eligible),
                               **{k:float(np.mean([r[k] for r in eligible])) if eligible else None for k in (*MODES,"valid_fraction")})
        summary[sid]=video
    with (REPORT/"pairs.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=["video","previous","current","policy","status","valid_fraction",*MODES])
        writer.writeheader();writer.writerows(rows)
    macro={}
    for policy in ("oracle","adaptive"):
        groups=[v[policy] for v in summary.values()]
        macro[policy]={k:sum(v[k] for v in groups) for k in ("eligible","cuts","skipped")}
        for k in (*MODES,"valid_fraction"):
            arr=[v[k] for v in groups if v[k] is not None]
            macro[policy][k]=float(np.mean(arr)) if arr else None
    (REPORT/"summary.json").write_text(json.dumps(dict(per_video=summary,macro=macro),indent=2))
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    for m in MODES:
        ax.plot([sid[-2:] for sid in summary],[v["oracle"][m]*1e6 for v in summary.values()],".-",label=m)
    ax.set(xlabel="Stitched validation edit",ylabel="Mean valid-pixel error × 1,000,000")
    ax.legend();fig.savefig(PLOTS/"paired_errors.png");plt.close(fig)
    print(macro)


if __name__=="__main__":
    main()
