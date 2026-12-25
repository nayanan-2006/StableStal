import subprocess
from fractions import Fraction

import numpy as np
import pytest

from scripts.generate_test_video import generate
from src.preprocessing.frame_processor import bgr_to_rgb, resize_frame, rgb_to_bgr
from src.preprocessing.video_reader import iter_frames, probe
from src.reframing.center_crop import crop_box, crop_frame
from src.reframing.pipeline import reframe


@pytest.mark.parametrize("size,expected", [
    ((1920, 1080), (656, 0, 1264, 1080)), ((64, 64), (14, 0, 50, 64)),
    ((72, 128), (0, 0, 72, 128)), ((36, 128), (0, 32, 36, 96)),
])
def test_crop_geometry(size, expected):
    assert crop_box(*size) == expected
    x, y, r, b = crop_box(*size, center=(-1000, 2000))
    assert x == 0 and b == size[1]
    assert (r-x, b-y) == (expected[2]-expected[0], expected[3]-expected[1])


def test_frame_operations():
    frame = np.full((32, 48, 3), (1, 22, 233), dtype=np.uint8)
    rgb = bgr_to_rgb(frame)
    assert rgb[0, 0].tolist() == [233, 22, 1]
    assert np.array_equal(rgb_to_bgr(rgb), frame)
    assert resize_frame(frame).shape == (180, 320, 3)
    assert resize_frame(frame, 10, 12).shape == (12, 10, 3)
    assert frame.shape == (32, 48, 3)
    with pytest.raises(ValueError):
        crop_frame(frame, (-1, 0, 20, 20))
    with pytest.raises(ValueError):
        resize_frame(frame, 0, 10)


@pytest.mark.parametrize("bad", [None, np.empty((0, 1, 3), np.uint8), np.zeros((2, 2)),
                                  np.empty((2, 2, 4), np.uint8)])
def test_invalid_frames(bad):
    with pytest.raises(ValueError):
        resize_frame(bad)


def test_bad_paths(tmp_path):
    src = tmp_path / "input.mp4"
    with pytest.raises(FileNotFoundError):
        probe(src)
    src.write_bytes(b"not a movie")
    with pytest.raises(ValueError, match="Unreadable"):
        probe(src)
    with pytest.raises(FileExistsError):
        reframe(src, src)
    dest = tmp_path / "exists.mp4"
    dest.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        reframe(src, dest)
    assert dest.read_bytes() == b"keep"


def pcm(path):
    return subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map",
                                    "0:a:0", "-f", "s16le", "-"])


@pytest.mark.parametrize("audio,rate", [(True, Fraction(30000, 1001)), (False, Fraction(24))])
def test_end_to_end(tmp_path, audio, rate):
    source, dest = tmp_path / "input.mp4", tmp_path / "out.mp4"
    generate(source, audio, rate, 12)
    result = reframe(source, dest, 72, 128)
    before, after = probe(source), probe(dest)
    assert before.fps == after.fps == rate
    assert abs(before.duration-after.duration) <= max(before.time_base, after.time_base)
    assert len(after.audio) == int(audio)
    if audio:
        samples = pcm(source)
        assert any(samples) and pcm(dest) == samples
        assert before.audio == after.audio

    decoded = 0
    for original, portrait in zip(iter_frames(source), iter_frames(dest), strict=True):
        assert portrait.shape == (128, 72, 3)
        reference = crop_frame(original, result.crop_coordinates, (72, 128))
        # Each frame has a distinct gray-level ID; compare in an object-free band.
        assert abs(portrait[:10].mean() - reference[:10].mean()) < 5
        decoded += 1
    assert decoded == result.frames_processed == 12
    assert set(tmp_path.iterdir()) == {source, dest}


def test_midstream_failure_cleanup(tmp_path):
    source = tmp_path / "in.mp4"
    generate(source, count=4)

    def interrupt(n, total):
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        reframe(source, tmp_path / "out.mp4", 72, 128, interrupt)
    assert list(tmp_path.iterdir()) == [source]


def test_vfr_rejected(tmp_path):
    source, vfr = tmp_path / "in.mp4", tmp_path / "vfr.mp4"
    generate(source, count=10)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-vf",
                    "select='not(eq(n,4))'", "-fps_mode", "vfr", str(vfr)], check=True)
    with pytest.raises(ValueError, match="Variable frame rate"):
        reframe(vfr, tmp_path / "out.mp4", 72, 128)
