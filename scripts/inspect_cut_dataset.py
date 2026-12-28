"""Report measured cut characteristics and visualize originals with their human annotations."""
import json
from collections import Counter
from contextlib import closing
from itertools import islice

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.preprocessing.cut_dataset import centroid, density
from src.preprocessing.dataset_manifest import ROOT, MANIFEST
from src.preprocessing.video_reader import iter_frames


def main():
    out=ROOT/"outputs/plots/cut_dataset"
    out.mkdir(parents=True,exist_ok=True)
    sources={r["source_id"]:r for r in json.loads(MANIFEST.read_text())}
    samples=json.loads((ROOT/"data/processed/cut_dataset/manifest.json").read_text())["samples"]
    fig,axes=plt.subplots(2,1,figsize=(10,6))
    for split in ("train","validation"):
        group=[s for s in samples if s["split"]==split]
        print(split, "reuse", sorted(Counter(seg["source"] for s in group for seg in s["segments"]).items()))
        for metric in ("dx_px","distance_px","similarity"):
            vals=[s[metric] for s in group]
            print(metric, np.min(vals),np.median(vals),np.max(vals))
        for method in ("content","adaptive"):
            events=[s["detectors"][method] for s in group]
            print(method, "exact",sum(e["exact"] for e in events),"within_two",sum(e["within_two"] for e in events),
                  "missed",[s["id"] for s,e in zip(group,events) if not e["within_two"]],
                  "others",sum(len(e["other"]) for e in events))
        axes[0].scatter([s["distance_px"] for s in group],[s["similarity"] for s in group],label=split)
    axes[0].set(xlabel="Centroid distance (px)",ylabel="Density overlap")
    axes[0].legend()
    for j,s in enumerate(samples):
        for method,dy in (("content",0.2),("adaptive",-0.2)):
            cuts=s["detectors"][method]["candidates"]
            axes[1].scatter(cuts,[j+dy]*len(cuts),s=8,c="tab:blue" if dy>0 else "tab:orange")
    axes[1].axvline(91,c="k",ls="--")
    axes[1].set(xlim=(1,180),xlabel="Frame: known edit at 91; content blue, adaptive orange",ylabel="Sample (manifest order)")
    fig.tight_layout()
    fig.savefig(out/"transition_summary.png")
    plt.close(fig)
    for split in ("train","validation"):
        s=next(s for s in samples if s["split"]==split)
        fig,axes=plt.subplots(2,3,figsize=(10,5))
        for axes_row,f in zip(axes,s["frames"][89:91]):
            with closing(iter_frames(ROOT/sources[f["source"]]["source"])) as stream:
                image=next(islice(stream,f["source_index"]-1,None))
            axes_row[0].imshow(image[:,:,::-1])
            axes_row[0].set_title(f"{s['id']}:{f['index']} | {f['source']}:{f['source_index']}")
            axes_row[1].imshow(density(ROOT/f["density"]),cmap="inferno")
            axes_row[1].set_title("Human density")
            axes_row[2].imshow(cv2.imread(str(ROOT/f["fixation"]),0),cmap="gray",interpolation="nearest")
            axes_row[2].set_title("Fixations")
            for ax in axes_row: ax.axis("off")
        fig.suptitle("Inserted abrupt cut: 90 → 91")
        fig.tight_layout()
        fig.savefig(out/f"{split}_boundary.png")
        plt.close(fig)
        centers=np.array([centroid(density(ROOT/f["density"])) for f in s["frames"]])
        fig,ax=plt.subplots()
        ax.plot(range(1,181),centers,label=["x","y"])
        ax.axvline(91,c="k",ls="--")
        ax.set(xlabel="Stitched frame",ylabel="Human density centroid (source pixels)",title=s["id"])
        ax.legend()
        fig.savefig(out/f"{split}_centroids.png")
        plt.close(fig)


if __name__=="__main__":
    main()
