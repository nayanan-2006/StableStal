import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: Fraction
    duration: Fraction
    time_base: Fraction
    reported_frames: int | None  # Container metadata, never a measured count.
    audio: tuple  # (codec, start time, duration) for each stream
    codec: str
    pixel_format: str


def probe(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in (".mp4", ".avi"):
        raise ValueError("Expected an MP4 or AVI input")
    result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                             "-of", "json", str(path)], capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"Unreadable video: {result.stderr.strip()}")
    data = json.loads(result.stdout)
    videos = [s for s in data["streams"] if s["codec_type"] == "video"]
    if len(videos) != 1 or path.suffix.lower()[1:] not in data["format"]["format_name"].split(","):
        raise ValueError("Expected a matching container with one video stream")
    v = videos[0]
    if (int(v.get("start_pts", 0)) != 0 or v.get("sample_aspect_ratio", "1:1") not in
            ("1:1", "N/A") or any(s.get("rotation", 0) for s in v.get("side_data_list", []))):
        raise ValueError("Rotated, non-square-pixel or nonzero-start video is unsupported")
    try:
        tick = Fraction(v["time_base"])
        fps = Fraction(v["avg_frame_rate"])
        duration = int(v["duration_ts"]) * tick
        if min(duration, fps, tick) <= 0:
            raise ValueError
    except (ValueError, KeyError, ZeroDivisionError) as exc:
        raise ValueError("Unsupported or missing video timing") from exc
    audio = tuple((s["codec_name"], Fraction(s["start_time"]), Fraction(s["duration"]))
                  for s in data["streams"] if s["codec_type"] == "audio")
    return VideoInfo(v["width"], v["height"], fps, duration, tick,
                     int(v["nb_frames"]) if "nb_frames" in v else None,
                     audio, v["codec_name"], v["pix_fmt"])


def verify_cadence(path, info):
    """Inspect presentation-order timestamps, not just average FPS metadata."""
    args = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
            "-show_entries", "frame=best_effort_timestamp", "-of", "compact=p=1:nk=0",
            str(Path(path).resolve())]
    count = 0
    with subprocess.Popen(args, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                fields = line.rstrip().split("|")
                if fields[0] != "frame":
                    continue
                pts = dict(f.split("=", 1) for f in fields[1:] if "=" in f)
                if not pts.get("best_effort_timestamp", "").lstrip("-").isdigit():
                    raise ValueError("Missing presentation timestamp; CFR cannot be verified")
                actual = int(pts["best_effort_timestamp"]) * info.time_base
                if abs(actual - count / info.fps) > info.time_base / 2:
                    raise ValueError("Variable frame rate or irregular timestamps: CFR required")
                count += 1
        except BaseException:
            proc.kill()
            raise
        finally:
            proc.stdout.close()
    if proc.returncode or not count or abs(count / info.fps - info.duration) > info.time_base:
        raise ValueError("Invalid frame timeline or inconsistent video duration")
    return count


def iter_frames(path):
    """Yield original-resolution BGR frames in presentation order."""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError(f"OpenCV cannot decode {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


