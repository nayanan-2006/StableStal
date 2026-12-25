"""Run the independent pretrained baseline on annotated DHF1K sources."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.preprocessing.dataset_manifest import MANIFEST, ROOT
from src.preprocessing.saliency_dataset import SaliencyDataset
from src.saliency.unisal_baseline import Baseline, CHECKSUM


def comparison(examples, path):
    fig, axes = plt.subplots(len(examples), 4, squeeze=False, figsize=(12, 2.2 * len(examples)))
    for row, (sample, prediction) in zip(axes, examples):
        row[0].imshow(sample["rgb"])
        row[1].imshow(sample["density"], cmap="gray")
        row[2].imshow(prediction, cmap="inferno")
        row[3].imshow(sample["rgb"])
        row[3].imshow(prediction, cmap="inferno", alpha=0.45)
        for ax, title in zip(row, (f"RGB {sample['index']}", "Ground truth", "UNISAL", "Overlay")):
            ax.set_title(title)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", nargs="+", default=["601"])
    p.add_argument("--split", choices=["train", "validation"], default="validation")
    p.add_argument("--start-frame", type=int, default=1, help="One-based source frame index")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--chunk", type=int, default=6, help="Frames per stride-five stream per forward")
    p.add_argument("--device", choices=["cpu"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/heatmaps/unisal")
    args = p.parse_args()
    if min(args.start_frame, args.chunk, args.threads) < 1 or (args.max_frames is not None and args.max_frames < 1):
        p.error("Counts and start index must be positive")
    torch.set_num_threads(args.threads)
    ds = SaliencyDataset(ROOT, json.loads(MANIFEST.read_text()), args.split)
    for source in args.source:
        if source not in ds.sources or args.start_frame > ds.sources[source]["frame_count"]:
            p.error(f"Unknown source or start frame outside {args.split}/{source}")
    start = perf_counter()
    net = Baseline()
    load = perf_counter() - start
    start = perf_counter()
    list(net.predict_video([ds.frame(args.source[0], args.start_frame - 1)]))
    warmup = perf_counter() - start
    for source in args.source:
        if source not in ds.sources:
            p.error(f"{source} not validated in split {args.split}")
        remaining = ds.sources[source]["frame_count"] - args.start_frame + 1
        n = min(remaining, args.max_frames or remaining)
        if n < 1:
            p.error("Requested interval outside source")
        dest = args.output / args.split / source
        dest.mkdir(parents=True, exist_ok=True)
        stats = dict(source=source, split=args.split, first=args.start_frame, count=n,
                     chunk=args.chunk, threads=args.threads, checkpoint_sha256=CHECKSUM,
                     parameters=sum(p.numel() for p in net.model.parameters()),
                     load_s=load, warmup_s=warmup, output_s=0.0, dataset_s=0.0)

        def frames():
            for offset in range(0, n, 5 * args.chunk):
                tick = perf_counter()
                block = ds.clip(source, args.start_frame - 1 + offset, min(5 * args.chunk, n-offset))
                stats["dataset_s"] += perf_counter() - tick
                yield from block

        start = perf_counter()
        examples = []
        for sample, pred in net.predict_video(frames(), args.chunk, stats):
            tick = perf_counter()
            np.save(dest / f"{sample['index']:04d}.npy", pred, allow_pickle=False)
            if len(examples) < 3:
                examples.append((sample, pred))
            stats["output_s"] += perf_counter() - tick
        tick = perf_counter()
        comparison(examples, ROOT / f"outputs/plots/unisal_{source}_{args.start_frame:04d}.png")
        stats["output_s"] += perf_counter() - tick
        stats["end_to_end_s"] = perf_counter() - start
        report = json.dumps(stats, indent=2)
        (dest / f"profile_{args.start_frame}_{n}.json").write_text(report)
        print(report, flush=True)


if __name__ == "__main__":
    main()

