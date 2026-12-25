"""Original-frame shot events; read-only with respect to inference and cropping."""
import csv
import json
import math
from bisect import bisect_right
from contextlib import closing
from dataclasses import dataclass
from time import perf_counter

from scenedetect import FrameTimecode, StatsManager, __version__
from scenedetect.detectors import AdaptiveDetector, ContentDetector

from src.preprocessing.video_reader import iter_frames, probe, verify_cadence


def crossed(cuts, previous, current):
    """Sorted internal first-new-frame indices in (previous, current]."""
    if not 1 <= previous < current:
        raise ValueError("Expected increasing one-based indices within one video")
    return cuts[bisect_right(cuts, previous):bisect_right(cuts, current)]


@dataclass
class Detection:
    summary: dict
    frames: list

    def save(self, directory):
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "boundaries.json").write_text(json.dumps(self.summary, indent=2))
        with (directory / "frames.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.frames[0])
            writer.writeheader()
            writer.writerows(self.frames)
        with (directory / "review.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source","detector","before_frame","after_frame","review_status","notes"])
            for k in self.summary["cuts"]:
                writer.writerow([self.summary["source"], self.summary["detector"], k-1, k,"pending",""])


def detect(path, source, method="content", threshold=None, min_scene_len=15,
           window=2, min_content=15., expected_count=None):
    if method not in ("content","adaptive"):
        raise ValueError("Unknown detector")
    if threshold is None:
        threshold = 27. if method == "content" else 3.
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be finite and positive")
    if not all(type(n) is int and n >= 1 for n in (min_scene_len, window)):
        raise ValueError("Minimum scene length and window must be positive frame counts")
    if not math.isfinite(min_content) or min_content < 0:
        raise ValueError("Minimum content must be finite and nonnegative")
    config = dict(threshold=threshold, min_scene_len=min_scene_len)
    if method == "content":
        detector = ContentDetector(**config)
    else:
        config = dict(adaptive_threshold=threshold, min_scene_len=min_scene_len,
                      window_width=window, min_content_val=min_content)
        detector = AdaptiveDetector(**config)
    start = perf_counter()
    info = probe(path)
    count = verify_cadence(path, info)
    if expected_count is not None and count != expected_count:
        raise ValueError("Video length differs from manifest")
    stats = StatsManager()
    detector.stats_manager = stats
    events = []
    with closing(iter_frames(path)) as stream:
        decoded = 0
        for decoded, image in enumerate(stream, 1):
            tc = FrameTimecode(decoded-1, info.fps)
            events.extend(detector.process_frame(tc, image))
        if decoded != count:
            raise ValueError("Decode count differs from verified frame timeline")
        events.extend(detector.post_process(tc))
    cuts = sorted({t.frame_num + 1 for t in events if t.frame_num > 0})
    if cuts and cuts[-1] > count:
        raise ValueError("Detector emitted an out-of-range cut")
    starts = [1, *cuts]
    shots = [dict(id=i, first=a, last=b-1, start_s=float((a-1)/info.fps),
                  duration_s=float((b-a)/info.fps))
             for i,(a,b) in enumerate(zip(starts, [*cuts,count+1]),1)]
    keys = detector.get_metrics()
    frames = []
    for i in range(1,count+1):
        values = stats.get_metrics(FrameTimecode(i-1, info.fps), keys)
        frames.append(dict(source=source, index=i, timestamp_s=float((i-1)/info.fps),
                           shot_id=bisect_right(starts,i), cut=int(i in cuts),
                           initial=int(i==1), **dict(zip(keys, values, strict=True))))
    return Detection(dict(source=source, detector=method, version=__version__, config=config,
                          fps=str(info.fps), count=count, cuts=cuts, shot_count=len(shots),
                          shots=shots, runtime_s=perf_counter()-start), frames)
