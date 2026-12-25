"""Stage 1 for new 30 FPS inputs: export native probability maps with source identity."""
import argparse
import hashlib
import json
from pathlib import Path
from contextlib import closing

import cv2
import numpy as np
import torch

from src.preprocessing.video_reader import probe, verify_cadence, iter_frames
from src.saliency.unisal_baseline import Baseline, CHECKSUM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    info = probe(args.input)
    if info.fps != 30 or info.width <= info.height or info.height % 2:
        parser.error("Expected landscape, even-height CFR video at exactly 30 FPS")
    count = verify_cadence(args.input, info)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    net = Baseline()
    source = args.input.stem
    written = 0
    with closing(iter_frames(args.input)) as frames:
        samples = (dict(index=i, source_id=source, rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                   for i, frame in enumerate(frames, 1))
        for sample, prediction in net.predict_video(samples):
            written += 1
            np.save(args.output / f"{sample['index']:04d}.npy", prediction, allow_pickle=False)
    if written != count:
        raise ValueError("Decoded count mismatch; prediction directory incomplete")
    with args.input.open("rb") as f:
        fingerprint = hashlib.file_digest(f, "sha256").hexdigest()
    (args.output / "profile_external.json").write_text(json.dumps(dict(
        source=source, first=1, count=count, input_sha256=fingerprint, checkpoint_sha256=CHECKSUM)))


if __name__ == "__main__":
    main()
