"""Summarize the three Phase 6 baselines and render one example per source."""
import csv
from contextlib import closing
from itertools import islice

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.preprocessing.dataset_manifest import ROOT
from src.preprocessing.video_reader import iter_frames
from src.reframing.trajectory_smoothing import diagnostics


def main():
    output = ROOT / "outputs"
    methods = ("center_crop", "saliency_raw", "saliency_smoothed")
    colors = ("white", "orange", "cyan")
    summary = []
    for source in ("601", "621", "641", "661", "681"):
        fig, ax = plt.subplots(figsize=(9, 3))
        panel, views = plt.subplots(1, 4, figsize=(12, 4))
        for method, color, view in zip(methods, colors, views[1:], strict=True):
            with (output / f"metrics/reframing/{method}/{source}.csv").open() as f:
                rows = [{**r, **{k:float(r[k]) for k in ("actual_center","raw_center","gt_mass","pred_mass")}}
                        for r in csv.DictReader(f)]
            summary.append(dict(source=source, method=method, **diagnostics(rows)))
            ax.plot([int(r["index"]) for r in rows], [r["actual_center"] for r in rows], label=method)
            # Same temporal midpoint for all methods; show decoded encoded outputs.
            pos = len(rows)//2
            def read(path):
                with closing(iter_frames(path)) as frames:
                    return next(islice(frames, pos, None))[:, :, ::-1]
            if method == methods[0]:
                views[0].imshow(read(ROOT / f"data/raw/DHF1K/video/{source}.AVI"))
                views[0].set_title(f"{source} | frame {pos+1}")
            r = rows[pos]
            views[0].add_patch(Rectangle((int(r["left"]),int(r["top"])),int(r["right"])-int(r["left"]),
                                         int(r["bottom"])-int(r["top"]),fill=False, color=color,
                                         linestyle={"center_crop":":","saliency_raw":"--","saliency_smoothed":"-"}[method]))
            view.imshow(read(output / f"videos/{method}/{source}.mp4"))
            view.set_title(method.replace("_"," "))
        for a in views:
            a.axis("off")
        ax.set(xlabel="Source frame (1-based)", ylabel="Horizontal crop centre (px)", title=f"DHF1K {source}")
        ax.legend()
        for f, name in ((panel,"comparison"),(fig,"trajectory")):
            f.tight_layout()
            f.savefig(output / f"plots/reframing_{source}_{name}.png")
            plt.close(f)
    with (output / "metrics/reframing/summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
