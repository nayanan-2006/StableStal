"""Synthetic engineering fixtures only; not saliency training/evaluation data."""
import argparse
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from src.reframing.video_writer import encode


def generate(path, audio=False, fps=Fraction(24), count=24):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def frames():
        for index in range(count):
            frame = np.full((180, 320, 3), 20 + 180 * index // count, np.uint8)
            cv2.circle(frame, (130 + index % 60, 110), 9, (10, 90, 240), -1)
            cv2.putText(frame, f"{index:03}", (122, 56), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            yield frame

    with TemporaryDirectory(dir=path.parent) as temp:
        video = Path(temp) / "fixture.mp4"
        encode(frames(), video, (320, 180), fps)
        final = video
        if audio:
            final = Path(temp) / "tone.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(video),
                            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
                            "-t", str(float(count / fps)), "-c:v", "copy", "-c:a", "aac",
                            str(final)], check=True)
        os.link(final, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio", action="store_true")
    parser.add_argument("--fps", type=Fraction, default=Fraction(24))
    args = parser.parse_args()
    generate(args.output, args.audio, args.fps)
