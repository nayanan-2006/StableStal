import os
from itertools import islice
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.preprocessing.video_reader import iter_frames, probe, verify_cadence
from .center_crop import crop_box, crop_frame
from .video_writer import encode, remux


@dataclass(frozen=True)
class Result:
    input: Path
    output: Path
    input_resolution: tuple
    output_resolution: tuple
    fps: str
    duration_seconds: float
    frames_processed: int
    audio_streams_copied: int
    processing_seconds: float
    crop_coordinates: tuple | None
    warnings: tuple


def reframe(source, destination, width=720, height=1280, progress=None, *, selector=None, max_frames=None,
            source_count=None):
    started = perf_counter()
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or destination.exists():
        raise FileExistsError(f"Will not overwrite: {destination}")
    if destination.suffix.lower() != ".mp4":
        raise ValueError("Output must be MP4")
    if min(width, height) <= 0 or width % 2 or height % 2 or width * 16 != height * 9:
        raise ValueError("Output must have positive even dimensions and exact 9:16 aspect")
    info = probe(source)
    expected = verify_cadence(source, info)
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    if source_count is not None and source_count != expected:
        raise ValueError("Verified source length differs from prediction coverage")
    total = expected
    expected = min(total, max_frames or total)
    partial = expected < total
    duration = expected / info.fps if partial else info.duration
    size = width, height
    box = crop_box(info.width, info.height)
    destination.parent.mkdir(parents=True, exist_ok=True)

    def transformed(frames):
        for index, frame in enumerate(frames, 1):
            if frame.shape[:2] != (info.height, info.width):
                raise ValueError("Decoded dimensions changed or disagree with metadata")
            selected = selector(index, frame) if selector else box
            yield crop_frame(frame, selected, size)
            if progress:
                progress(index, expected)

    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "video.mp4"
        with closing(iter_frames(source)) as frames:
            count = encode(transformed(islice(frames, expected) if partial else frames), staged, size, info.fps)
        if count != expected:
            raise ValueError(f"Decoded {count} frames, expected {expected}")
        if info.audio:
            final = Path(temp) / "muxed.mp4"
            remux(staged, source, final, duration if partial else None)
        else:
            final = staged
        out = probe(final)
        if ((out.width, out.height) != size or out.fps != info.fps or
                out.codec != "h264" or out.pixel_format != "yuv420p" or
                abs(out.duration - duration) > max(info.time_base, out.time_base) or
                verify_cadence(final, out) != count):
            raise ValueError("Output failed video format, timing or decoded-count validation")
        if len(out.audio) != len(info.audio):
            raise ValueError("Audio stream count changed")
        for before, after in zip(info.audio, out.audio):
            audio_duration = min(before[2], duration - before[1]) if partial else before[2]
            tolerance = 0.05 if partial else 0.001
            if before[0] != after[0] or abs(before[1]-after[1]) > 0.001 or abs(audio_duration-after[2]) > tolerance:
                raise ValueError("Audio codec or timing mismatch")
        os.link(final, destination)  # Atomic no-clobber publication on same filesystem.
    return Result(source, destination, (info.width, info.height), size, str(info.fps),
                  float(out.duration), count, len(out.audio), perf_counter()-started, None if selector else box, ())


