"""Render coverage, motion extremes, errors and training-only gradient diagnostics."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from src.preprocessing.expanded_flow import OUT,ROOT,FlowStore,sequential
from scripts.evaluate_temporal import rgbflow

PLOTS=ROOT/"outputs/plots/temporal_consistency/expanded"


def finish(fig,name):
    fig.tight_layout()
    fig.savefig(PLOTS/name,dpi=140)
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    PLOTS.mkdir(parents=True,exist_ok=True)
    store=FlowStore("validation")
    fig,ax=plt.subplots(figsize=(9,4))
    for split,c in (("train","steelblue"),("validation","darkorange")):
        items=[(sid,s["frame_count"]-1) for sid,s in store.sources.items() if s["split"]==split]
        # Count canonical verified records, not derived occurrences.
        checked=[]
        for sid,n in items:
            scoped=store if split=="validation" else FlowStore("train")
            for i in range(1,n+1):
                dest,native,_=scoped.location(sid,i)
                if not(dest.is_file() or native.is_file()):raise FileNotFoundError(f"{sid}:{i}")
            checked.append(n)
        ax.bar([sid for sid,n in items],checked,color=c,label=split)
    ax.set(ylabel="Cached unique adjacent pairs",xlabel="Original source");ax.legend()
    finish(fig,"coverage.png")
    allpairs=pd.concat([pd.read_csv(p,dtype={"source":str}) for p in sorted((OUT/"evaluation").glob("*.csv"))])
    originals=allpairs[~allpairs.source.str.startswith("validation") & ~allpairs.adaptive]
    stitched=allpairs[allpairs.source.str.startswith("validation") & ~allpairs.inserted]
    fig,ax=plt.subplots()
    for label,data in (("Original (adaptive exclusions)",originals),("Stitched (inserted exclusions)",stitched)):
        ax.hist(data.valid,bins=np.linspace(0,1,41),alpha=.5,density=True,label=label)
    ax.set(xlabel="Reliable target-pixel fraction",ylabel="Density");ax.legend()
    finish(fig,"reliability.png")
    ranked=originals.sort_values("motion").reset_index(drop=True)
    cases=[("Low motion (P05)",ranked.iloc[int(.05*(len(ranked)-1))]),("High motion (P95)",ranked.iloc[int(.95*(len(ranked)-1))]),
           ("Lowest reliable fraction",originals.sort_values("valid").iloc[0])]
    examples=[]
    for label,row in cases:
        sid,i=row.source,int(row.previous)
        a,b=sequential(ROOT/store.sources[sid]["source"],i,i+1)
        _,_,fields,mask=next(store.sequence(sid,i,i+1))
        examples.append((label,sid,i,a,b,fields[1],mask))
    limit=max(torch.linalg.vector_norm(e[-2],dim=1).max().item() for e in examples) or 1.
    fig,axes=plt.subplots(3,4,figsize=(11,7))
    for axs,(label,sid,i,a,b,back,mask) in zip(axes,examples):
        for ax,im,title in zip(axs,(a,b,rgbflow(back,limit),mask[0,0]),(f"{sid}:{i}",f"{sid}:{i+1}","Backward flow","Reliable pixels")):
            ax.imshow(im,cmap="gray");ax.set_title(title);ax.axis("off")
        axs[0].set_title(label+"\n"+f"{sid}:{i}")
    fig.suptitle(f"Original validation pairs; shared flow magnitude scale 0–{limit:.1f} px")
    finish(fig,"examples.png")
    keys=["continuous","oracle","detector","soft"]
    means=stitched.groupby("source")[keys].mean()*1e6
    fig,axes=plt.subplots(2,1,figsize=(10,8))
    means.plot.bar(ax=axes[0]);means.iloc[:,1:].sub(means.continuous,axis=0).plot.bar(ax=axes[1])
    axes[0].set_ylabel("Mean error × 1e6");axes[1].set_ylabel("Difference from continuous × 1e6")
    finish(fig,"paired.png")
    fig,ax=plt.subplots()
    for k in keys:
        curve=stitched.groupby("current")[k].mean()*1e6
        ax.plot(curve.index-91,curve,label=k)
    ax.axvline(0,ls=":",color="black");ax.legend()
    ax.set(xlabel="Target frame relative to cut (cross-cut pair excluded)",ylabel="Macro error × 1e6")
    finish(fig,"timecourse.png")
    gradient=json.loads((OUT/"gradients.json").read_text())
    fig,ax=plt.subplots()
    for label in ("gate","readout"):
        ax.plot([r["source"] for r in gradient],[100*r[label]["weighted_ratio"] for r in gradient],"o-",label=label)
    ax.set(ylabel="Weighted temporal / KL gradient norm (%)",xlabel="Training clip");ax.legend()
    finish(fig,"gradients.png")


if __name__=="__main__":
    main()
