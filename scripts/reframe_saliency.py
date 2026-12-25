"""Reframe from cached UNISAL maps without importing a model framework."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.dataset_manifest import MANIFEST, ROOT
from src.preprocessing.video_reader import probe
from src.reframing.center_crop import crop_box
from src.reframing.pipeline import reframe
from src.reframing.saliency_crop import Predictions, select_crop
from src.reframing.trajectory_smoothing import EMA, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path)
    inputs.add_argument("--source")
    parser.add_argument("--method", choices=("center_crop", "saliency_raw", "saliency_smoothed"), required=True)
    parser.add_argument("--predictions", type=Path, help="Directory containing this video's NPY files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--max-move", type=float)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.trajectory and args.trajectory.exists():
        raise FileExistsError(args.trajectory)
    row = None
    if args.source:
        row = next((r for r in json.loads(MANIFEST.read_text()) if r["source_id"] == args.source
                    and r["status"] == "valid" and r["split"] == "validation"), None)
        if row is None:
            raise ValueError("Unknown validation source")
        path = ROOT / row["source"]
        dest = args.predictions or ROOT / "outputs/heatmaps/unisal/validation" / args.source
        source, count = args.source, row["frame_count"]
    else:
        path = args.input
        if args.predictions is None:
            parser.error("--input requires --predictions from the external-video inference stage")
        dest = args.predictions
        profile = json.loads((dest / "profile_external.json").read_text())
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != profile["input_sha256"]:
                raise ValueError("Prediction source fingerprint mismatch")
        source, count = profile["source"], profile["count"]
    info = probe(path)
    size = info.width, info.height
    predictions = Predictions(dest, source, count, size[::-1])
    smooth = EMA(args.alpha, args.max_move)
    previous = None
    rows = []

    def selector(i, frame):
        nonlocal previous
        p = predictions.read(i)
        box, raw, _ = select_crop(p, size, previous)
        previous = raw
        half = (box[2]-box[0])/2
        if args.method == "center_crop":
            box = crop_box(*size)
        elif args.method == "saliency_smoothed":
            center = smooth.update(raw, half, info.width-half)
            box = crop_box(*size, center=(center, info.height/2))
        left, top, right, bottom = box
        gt_mass = None
        if row:
            record = row["frames"][i-1]
            if record["index"] != i:
                raise ValueError("Annotation index mismatch")
            gt = cv2.imread(str(ROOT / record["density"]), cv2.IMREAD_UNCHANGED)
            if gt is None or gt.shape != p.shape or not gt.any():
                raise ValueError("Ground truth missing or invalid")
            gt_mass = float(gt[top:bottom,left:right].sum()/gt.sum())
        rows.append(dict(source=source, index=i, left=left, top=top, right=right, bottom=bottom,
                         raw_center=raw, actual_center=(left+right)/2,
                         pred_mass=float(p[top:bottom,left:right].sum(dtype=np.float64)), gt_mass=gt_mass))
        return box

    result = reframe(path, args.output, args.width, args.height, selector=selector,
                     max_frames=args.max_frames, source_count=count)
    if args.trajectory:
        args.trajectory.parent.mkdir(parents=True, exist_ok=True)
        with args.trajectory.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(result)
    print(json.dumps(diagnostics(rows)))


if __name__ == "__main__":
    main()

