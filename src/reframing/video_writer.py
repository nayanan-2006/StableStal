import subprocess
from tempfile import TemporaryFile


def encode(frames, path, size, fps):
    """Stream BGR frames; never buffer the whole clip or publish partial output."""
    args = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo",
            "-pixel_format", "bgr24", "-video_size", f"{size[0]}x{size[1]}",
            "-framerate", str(fps), "-i", "pipe:0", "-c:v", "libx264",
            "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    count = 0
    with TemporaryFile() as errors, subprocess.Popen(
            args, stdin=subprocess.PIPE, stderr=errors) as proc:
        try:
            for frame in frames:
                proc.stdin.write(frame.tobytes())
                count += 1
            proc.stdin.close()
        except BrokenPipeError:
            pass
        except BaseException:
            proc.kill()
            raise
        if proc.wait():
            errors.seek(0)
            raise ValueError("Video encoding failed: " + errors.read().decode(errors="replace"))
    return count


def remux(video, source, dest, duration=None):
    args = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-copyts", "-i", str(video),
            *([] if duration is None else ["-t", str(float(duration))]), "-i", str(source), "-map", "0:v:0", "-map", "1:a", "-c", "copy",
            "-avoid_negative_ts", "disabled", "-movflags", "+faststart", str(dest)]
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise ValueError("Audio remux failed: " + result.stderr.strip())

