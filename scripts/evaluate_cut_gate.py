"""Score phase-10 variants with frozen phase-9 metrics. Baseline files are read-only."""
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.evaluate_baseline import annotation,aligned_records,METRICS
from src.preprocessing.dataset_manifest import ROOT
from src.evaluation.saliency_metrics import accuracy,density
from src.evaluation.cut_bleed_metrics import crossings,recovery_summary
from src.reframing.saliency_crop import Predictions

OUT=ROOT/"outputs/metrics/cut_gate"
PLOTS=ROOT/"outputs/plots/cut_gate"
MAPS=ROOT/"outputs/heatmaps/cut_gate"
CONTROL=ROOT/"outputs/metrics/baseline/stitched_validation"
MODES=("continuous","oracle","detector","soft")


def evaluate(s,mode):
    sid=s["id"]
    cache=Predictions(MAPS/mode/sid,sid,s["count"],(360,640))
    records=aligned_records(s["frames"],s["count"])
    old=np.mean([density(annotation(f,"density")) for f in records[85:90]],axis=0)
    rows=[]
    for f in records:
        i=f["index"]
        p=cache.read(i)
        scores=accuracy(p,annotation(f,"density"),annotation(f,"fixation"))
        old_sim=np.minimum(density(p),old).sum() if i>=91 else np.nan
        rows.append(dict(video=sid,index=i,**scores,old_sim=old_sim,delta=scores["SIM"]-old_sim))
    return pd.DataFrame(rows)


def summarize(all_rows,cases):
    stats=[]
    edits=[]
    for (mode,sid),group in all_rows.groupby(["mode","video"]):
        post=group[group["index"]>=91].sort_values("index")
        if len(group)!=180 or len(post)!=90:
            raise ValueError("Incomplete evaluation")
        row=dict(mode=mode,video=sid)
        for key,n in (("first",1),("sustained",5)):
            onset=crossings(post.delta,n)
            row[key]=onset
            row[key+"_ms"]=None if onset is None else onset*1000/30
            row[key+"_censored"]=onset is None
        edits.append(row)
        for label,values in (("whole",group),("5",post.head(5)),("15",post.head(15)),("30",post.head(30))):
            stats.append(dict(mode=mode,video=sid,window=label,**values[list(METRICS)].mean().to_dict()))
    stats=pd.DataFrame(stats)
    edits=pd.DataFrame(edits)
    for table,keys,metrics in ((stats,["video","window"],METRICS),(edits,["video"],["first","sustained"])):
        controls=table[table["mode"]=="continuous"].set_index(keys)
        for metric in metrics:
            reference=table.set_index(keys).index.map(controls[metric])
            table[metric+"_difference"]=table[metric]-reference.to_numpy()
    edits.to_csv(OUT/"paired_recovery.csv",index=False)
    stats.to_csv(OUT/"paired_accuracy.csv",index=False)
    summary={}
    for mode in MODES:
        values=edits[edits["mode"]==mode]
        summary[mode]={k:recovery_summary([None if pd.isna(v) else int(v) for v in values[k]]) for k in ("first","sustained")}
        summary[mode]["accuracy"]=stats[stats["mode"]==mode].groupby("window")[list(METRICS)].mean().to_dict("index")
        summary[mode]["valid"]=all_rows[all_rows["mode"]==mode][list(METRICS)].count().to_dict()
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    plot(all_rows,edits,stats,cases)


def plot(data,edits,stats,cases):
    PLOTS.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(5,2,figsize=(11,12),sharex=True,layout="constrained")
    for ax,s in zip(axes.flat,cases):
        for mode,g in data[(data.video==s["id"]) & (data["index"]>=91)].groupby("mode"):
            ax.plot(g["index"]-91,g.delta,label=mode,ls="--" if mode=="detector" else "-")
        ax.axhline(0,color="k",lw=.6)
        ax.set(title=s["id"],ylabel="SIM(current) - SIM(old)")
    axes.flat[0].legend()
    fig.supxlabel("Elapsed frames")
    fig.savefig(PLOTS/"recovery_curves.png")
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    for ax,k in zip(axes,("first","sustained")):
        for j,mode in enumerate(MODES):
            vs=edits[edits["mode"]==mode][k].to_numpy(dtype=float)
            y=np.arange(1,11)+j*.14
            ax.scatter(vs,y,s=14,label=mode)
            ax.scatter(np.full(np.isnan(vs).sum(),90),y[np.isnan(vs)],marker="x",s=14)
        ax.set(title=k,xlabel="Elapsed frames (× at right = censored)",ylabel="Edit",yticks=range(1,11))
    axes[0].legend()
    fig.savefig(PLOTS/"paired_recovery.png")
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for ax,key in zip(axes.flat,METRICS):
        stats.groupby(["window","mode"])[key].mean().unstack().loc[["5","15","30"]].plot.bar(ax=ax,legend=False)
        ax.set(ylabel=key,xlabel="First N post-cut frames")
    axes.flat[0].legend(fontsize=7)
    fig.savefig(PLOTS/"postcut_accuracy.png")
    plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(8,6),layout="constrained")
    for ax,mode in zip(axes,MODES[1:]):
        profile=json.loads((MAPS/mode/"validation_01/profile_gate.json").read_text())
        for offset in range(5):
            rows=[r for r in profile["trace"] if r["offset"]==offset and 81<=r["index"]<=105]
            ax.plot([r["index"] for r in rows],[r["gate"] for r in rows],".-",label=str(offset))
        ax.set(ylabel=mode,xlabel="Source frame")
    axes[0].legend(ncol=5)
    fig.savefig(PLOTS/"streams.png")
    plt.close(fig)
    for number in (3,6,7,9):
        s=cases[number-1]
        fig,axes=plt.subplots(3,4,figsize=(10,6),layout="constrained")
        for axs,i in zip(axes,(90,91,95)):
            images=[density(annotation(s["frames"][i-1],"density"))]
            for base in (ROOT/"outputs/heatmaps/unisal/stitched_validation",MAPS/"oracle",MAPS/"soft"):
                images.append(np.load(base/s["id"]/f"{i:04d}.npy"))
            for ax,m,label in zip(axs,images,("human","continuous","hard","soft")):
                ax.imshow(m,cmap="inferno",vmin=0,vmax=max(im.max() for im in images))
                ax.set_title(f"{i} · {label}")
                ax.axis("off")
        fig.suptitle(s["id"]+" · common density scale within row")
        fig.savefig(PLOTS/f"{s['id']}.png")
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available-only",action="store_true")
    args=parser.parse_args()
    cases=[s for s in json.loads((ROOT/"data/processed/cut_dataset/manifest.json").read_text())["samples"] if s["split"]=="validation"]
    baseline=pd.read_csv(CONTROL/"frames.csv").assign(mode="continuous")
    tables=[baseline]
    for s in cases:
        for mode in MODES[1:]:
            folder=OUT/"frames"/mode
            folder.mkdir(parents=True,exist_ok=True)
            path=folder/f"{s['id']}.csv"
            if not path.exists():
                if args.available_only and not (MAPS/mode/s["id"]).exists():
                    continue
                table=evaluate(s,mode)
                tmp=path.with_suffix(".partial")
                table.to_csv(tmp,index=False)
                tmp.replace(path)
            tables.append(pd.read_csv(path).assign(mode=mode))
    if len(tables)==1+len(cases)*3:
        summarize(pd.concat(tables,ignore_index=True),cases)


if __name__=="__main__":
    main()

