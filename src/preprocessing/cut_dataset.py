"""Controlled two-source hard edits. Only the inserted transition is known."""
from collections import Counter
from contextlib import closing
from itertools import combinations, islice, product
import hashlib
import random

import cv2
import numpy as np

from .dataset_manifest import official_split
from .video_reader import iter_frames, probe


def index_sources(rows):
    sources = {}
    paths = set()
    for row in rows:
        sid = row["source_id"]
        if sid in sources or row["source"] in paths or official_split(int(sid)) != row["split"]:
            raise ValueError("Duplicate source or partition leakage")
        if row["status"] != "valid":
            raise ValueError(f"Invalid source {sid}")
        sources[sid] = row
        paths.add(row["source"])
    return sources


def density(path):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None or m.ndim != 2 or not m.any():
        raise ValueError(f"Invalid density: {path}")
    return m.astype(np.float64) / m.sum()


def centroid(p):
    return np.array([p.sum(axis=0) @ np.arange(p.shape[1]), p.sum(axis=1) @ np.arange(p.shape[0])])


def mapped_frames(sources, segments, split):
    if len(segments) != 2 or segments[0]["source"] == segments[1]["source"]:
        raise ValueError("Expected two distinct sources")
    frames = []
    for shot, seg in enumerate(segments, 1):
        row = sources[seg["source"]]
        a, b = seg["first"], seg["last"]
        if row["split"] != split or not 1 <= a <= b <= row["frame_count"]:
            raise ValueError("Invalid segment bounds or split")
        for k in range(a,b+1):
            rec = row["frames"][k-1]
            if rec["index"] != k or not rec["density"] or not rec["fixation"]:
                raise ValueError("Missing or misaligned source record")
            frames.append(dict(index=len(frames)+1, shot=shot, source=seg["source"], source_index=k,
                               inserted_cut=int(shot==2 and k==a), density=rec["density"], fixation=rec["fixation"]))
    return frames


def windows(row, cuts, root):
    result = []
    for first in np.linspace(1, row["frame_count"]-89, 7, dtype=int):
        a = int(first)
        if a < 1 or any(a < k <= a+89 for k in cuts):
            continue
        end_centers = []
        for start in (a, a+85):
            maps = [density(root / row["frames"][k-1]["density"]) for k in range(start,start+5)]
            end_centers.append(centroid(np.mean(maps,axis=0)))
        result.append((a,*end_centers))
    return result


def plan(ids, candidates, count, seed=42):
    """Balance source incidence; use distinct unordered source pairs."""
    rng = random.Random(seed)
    pairs = list(combinations(sorted(i for i in ids if candidates[i]), 2))
    rng.shuffle(pairs)
    usage = Counter()
    selections = []
    for i in range(min(count,len(pairs))):
        a,b = min(pairs,key=lambda pair:(max(usage[pair[0]],usage[pair[1]]),sum(usage[s] for s in pair)))
        pairs.remove((a,b))
        usage.update([a,b])
        if rng.randrange(2):
            a,b = b,a
        options = sorted(product(candidates[a],candidates[b]),key=lambda c:np.linalg.norm(c[0][2]-c[1][1]))
        rank = (0,len(options)//2,len(options)-1)[i%3]
        left,right = options[rank]
        selections.append(([dict(source=s,first=w[0],last=w[0]+89) for s,w in ((a,left),(b,right))],
                           ("low","middle","high")[i%3]))
    return selections


def variants(cut, count, seed):
    rng = random.Random(seed)
    extra = rng.choice([k for k in range(2,count+1) if abs(k-cut)>5])
    return dict(correct=[cut], missed=[], simulated_extra=sorted([extra,cut]),
                simulated_shifted=[cut+rng.choice([-3,-2,2,3])])


def build_video(path, root, sources, segments, frames):
    """FFV1 preserves OpenCV-decoded BGR exactly; verify every decoded frame hash."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    size = tuple(sources[segments[0]["source"]]["resolution"])
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"FFV1"),30,size)
    hashes = []
    try:
        if not writer.isOpened():
            raise ValueError("FFV1 writer unavailable")
        for seg in segments:
            with closing(iter_frames(root/sources[seg["source"]]["source"])) as stream:
                for image in islice(stream,seg["first"]-1,seg["last"]):
                    if image.shape[1::-1] != size:
                        raise ValueError("Resolution mismatch")
                    hashes.append(hashlib.sha256(image).digest())
                    writer.write(image)
    finally:
        writer.release()
    info = probe(path)
    if info.fps != 30 or info.audio or info.codec != "ffv1" or len(hashes)!=len(frames):
        raise ValueError("Invalid stitched media")
    with closing(iter_frames(path)) as stream:
        for image, expected in zip(stream, hashes, strict=True):
            if hashlib.sha256(image).digest()!=expected:
                raise ValueError("Lossless correspondence failed")
