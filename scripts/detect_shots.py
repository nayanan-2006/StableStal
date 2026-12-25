"""Export native-frame scores and candidate shot boundaries (no model required)."""
import argparse
import csv
import json
from contextlib import closing
from pathlib import Path

from src.cut_detection.shot_detector import detect
from src.preprocessing.dataset_manifest import MANIFEST, ROOT
from src.preprocessing.video_reader import iter_frames


def visualize(result, path, directory, trajectory_root=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s, rows = result.summary, result.frames
    directory.mkdir(parents=True, exist_ok=False)
    title = f"{s['source']} / {s['detector']}"
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
    axes[0].plot([r["index"] for r in rows], [r["content_val"] for r in rows], lw=1)
    axes[0].set_title(title)
    axes[0].set_ylabel("Content score")
    if s["detector"] == "adaptive":
        ratio = next(key for key in rows[0] if key.startswith("adaptive_ratio"))
        axes[1].plot([r["index"] for r in rows],[r[ratio] for r in rows], lw=1)
        axes[1].set_ylabel("Adaptive ratio")
    elif trajectory_root is not None:
        for method in ("saliency_raw","saliency_smoothed"):
            trajectory = trajectory_root / method / (s["source"]+".csv")
            if trajectory.is_file():
                with trajectory.open() as f:
                    coords = list(csv.DictReader(f))
                axes[1].plot([int(r["index"]) for r in coords],
                             [float(r["actual_center"]) for r in coords], label=method)
        if axes[1].lines:
            axes[1].legend()
        axes[1].set_ylabel("Crop centre (px)")
    else:
        axes[1].set_visible(False)
    axes[2].step([r["index"] for r in rows],[r["shot_id"] for r in rows], where="post")
    axes[2].set(xlabel="Source frame (one-based)",ylabel="Shot ID")
    for ax in axes:
        for k in s["cuts"]:
            ax.axvline(k,color="red",alpha=.45,ls="--")
    fig.tight_layout()
    fig.savefig(directory / "timeline.png")
    plt.close(fig)

    # Paginate candidate pairs. Collect only resized review thumbnails.
    import cv2
    wanted = {i for k in s["cuts"] for i in (k-1,k)}
    images = {}
    if wanted:
        with closing(iter_frames(path)) as stream:
            for i, frame in enumerate(stream,1):
                if i in wanted:
                    images[i] = cv2.resize(frame,(256,round(256*frame.shape[0]/frame.shape[1])))[:,:,::-1]
    for offset in range(0,len(s["cuts"]),6):
        group = s["cuts"][offset:offset+6]
        fig, axes = plt.subplots(len(group),2,figsize=(7,len(group)*2.2),squeeze=False)
        for pair,k in zip(axes,group):
            for ax,i in zip(pair,(k-1,k)):
                ax.imshow(images[i])
                ax.set_title(f"{title} | {i}")
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(directory / f"pairs_{offset//6+1}.png")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input",type=Path)
    g.add_argument("--source",nargs="+")
    p.add_argument("--detector", choices=("content","adaptive","both"), default="both")
    p.add_argument("--threshold",type=float)
    p.add_argument("--min-scene-len",type=int,default=15)
    p.add_argument("--window",type=int,default=2)
    p.add_argument("--min-content",type=float,default=15.)
    p.add_argument("--output",type=Path,default=ROOT/"outputs/metrics/shot_detection")
    p.add_argument("--plot-dir",type=Path,default=ROOT/"outputs/plots/shot_detection")
    p.add_argument("--visualize", action="store_true")
    args = p.parse_args()
    if args.input:
        sources = [(args.input.stem,args.input,None)]
    else:
        valid = {r["source_id"]:r for r in json.loads(MANIFEST.read_text()) if r["status"]=="valid"}
        if any(i not in valid for i in args.source):
            p.error("Unknown validated manifest source")
        sources = [(i,ROOT/valid[i]["source"],valid[i]["frame_count"]) for i in args.source]
    methods = ("content","adaptive") if args.detector=="both" else (args.detector,)
    for source,path,count in sources:
        for method in methods:
            dest = args.output/source/method
            plots = args.plot_dir/source/method
            if dest.exists() or (args.visualize and plots.exists()):
                raise FileExistsError(f"Use fresh output directories: {dest}, {plots}")
            result = detect(path, source, method, args.threshold, args.min_scene_len,
                            args.window,args.min_content,count)
            result.save(dest)
            if args.visualize:
                visualize(result,path,plots,ROOT/"outputs/metrics/reframing" if args.source else None)
            print(json.dumps(result.summary),flush=True)


if __name__ == "__main__":
    main()
