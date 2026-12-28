"""Render all-video summaries and a prespecified edit, without selecting on results."""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing.dataset_manifest import ROOT
from scripts.evaluate_baseline import METRICS, annotation


def main():
    base = ROOT/"outputs/metrics/baseline"
    plots = ROOT/"outputs/plots/evaluation"
    plots.mkdir(parents=True,exist_ok=True)
    combined = {"protocol":"v1","deferred":["boundary_F1","flow_error","subject_in_crop"]}
    for name in ("original_validation","stitched_validation"):
        data = pd.read_csv(base/name/"frames.csv",dtype={"video":str})
        combined[name] = json.loads((base/name/"summary.json").read_text())
        fig,axes = plt.subplots(2,2,figsize=(10,6),layout="constrained")
        for ax,metric in zip(axes.flat,METRICS):
            data.groupby("video")[metric].mean().plot.bar(ax=ax)
            ax.set(ylabel=metric,xlabel="")
        fig.suptitle(name+" · per-video means")
        fig.savefig(plots/f"{name}_accuracy.png")
        plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for ax,metric in zip(axes.flat,METRICS):
        curve=data.groupby("index")[metric].mean()
        ax.plot(curve.index-91,curve)
        ax.axvline(0,color="k",ls=":")
        ax.set(xlabel="Frames relative to inserted edit",ylabel=metric)
    fig.savefig(plots/"cut_accuracy.png")
    plt.close(fig)
    fig,axes=plt.subplots(5,2,figsize=(10,12),sharex=True,sharey=True,layout="constrained")
    tracks=pd.read_csv(base/"stitched_validation/trajectories.csv")
    trajectory_fig,ta=plt.subplots(5,2,figsize=(10,12),sharex=True,sharey=True,layout="constrained")
    for ax,bx,(sid,group) in zip(axes.flat,ta.flat,data.groupby("video")):
        post=group[group["index"]>=91]
        for col,label in (("old_sim","old"),("SIM","current")):
            ax.plot(post["index"]-91,post[col],label=label)
        ax.set(title=sid,ylabel="SIM",xlabel="Elapsed frames")
        for method,t in tracks[(tracks.video==sid)&tracks["index"].between(71,120)].groupby("method"):
            bx.plot(t["index"]-91,t.actual_center,label=method)
        bx.axvline(0,color="k",ls=":")
        bx.set(title=sid,ylabel="Centre x (px)",xlabel="Frames relative to cut")
    axes.flat[0].legend()
    ta.flat[0].legend()
    fig.savefig(plots/"old_current.png")
    trajectory_fig.savefig(plots/"cut_trajectories.png")
    plt.close("all")
    edits=combined["stitched_validation"]["per_edit"]
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    for j,e in enumerate(edits):
        for key,dy,color in (("first",-.12,"tab:blue"),("sustained",.12,"tab:orange")):
            value=e[key]
            ax.scatter(value if value is not None else (89 if key=="first" else 85),j+dy,
                       c=color,marker="x" if value is None else "o",label=key if j==0 else None)
    ax.set(yticks=range(len(edits)),yticklabels=[e["video"] for e in edits],
           xlabel="Elapsed frames (× = censored, not recovered)")
    ax.legend()
    fig.savefig(plots/"recovery.png")
    plt.close(fig)
    cases=json.loads((ROOT/"data/processed/cut_dataset/manifest.json").read_text())["samples"]
    s=next(s for s in cases if s["id"]=="validation_01")
    fig,axes=plt.subplots(3,3,figsize=(10,6),layout="constrained")
    video=cv2.VideoCapture(str(ROOT/s["path"]))
    try:
        for axs,i in zip(axes,(90,91,95)):
            video.set(cv2.CAP_PROP_POS_FRAMES,i-1)
            ok,image=video.read()
            if not ok:
                raise ValueError("Missing example frame")
            pred=np.load(ROOT/f"outputs/heatmaps/unisal/stitched_validation/{s['id']}/{i:04d}.npy")
            for ax,img,title in zip(axs,(image[:,:,::-1],annotation(s["frames"][i-1],"density"),pred),
                                    ("RGB","human density","UNISAL")):
                ax.imshow(img,cmap="inferno")
                ax.set_title(f"{i}: {title}")
                ax.axis("off")
    finally:
        video.release()
    fig.suptitle("validation_01 · display scales independent")
    fig.savefig(plots/"edit_example.png")
    plt.close(fig)
    profiles=[json.loads(p.read_text()) for p in sorted((ROOT/"outputs/heatmaps/unisal/stitched_validation").glob("*/profile_stitched.json"))]
    combined["stitched_inference"]={k:sum(p[k] for p in profiles) for k in ("count","wall_s","model_s","preprocess_s")}
    (base/"summary.json").write_text(json.dumps(combined,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
