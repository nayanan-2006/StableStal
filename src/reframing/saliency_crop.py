"""Probability mass in horizontal windows in source pixel coordinates."""
import json
from pathlib import Path

import numpy as np

from .center_crop import crop_box


def validate_map(p):
    if p.ndim != 2 or not p.size or not np.isfinite(p).all() or p.min() < 0:
        raise ValueError("Expected a finite nonnegative 2D density")
    if not np.isclose(p.sum(dtype=np.float64), 1, rtol=1e-5, atol=0):
        raise ValueError("Expected unit probability mass")


class Predictions:
    def __init__(self, directory, source, count, shape):
        self.directory = Path(directory)
        self.shape = shape
        profiles = [json.loads(f.read_text()) for f in self.directory.glob("profile_*.json")]
        if not any(p["source"] == source and p["first"] == 1 and p["count"] == count for p in profiles):
            raise ValueError(f"No matching complete source profile for {source}")
        expected = {f"{i:04d}.npy" for i in range(1, count + 1)}
        if expected != {p.name for p in self.directory.glob("*.npy")}:
            raise ValueError("Missing or unexpected prediction indices")

    def read(self, index):
        p = np.load(self.directory / f"{index:04d}.npy", allow_pickle=False)
        if p.shape != self.shape or p.dtype != np.float32:
            raise ValueError(f"Wrong prediction dimensions or dtype at frame {index}")
        validate_map(p)
        return p


def select_crop(p, size, previous=None, aspect=(9, 16)):
    """Full-height crop; integrate piecewise-uniform map cells at source boundaries."""
    validate_map(p)
    width, height = size
    x, y, right, bottom = crop_box(width, height, aspect)
    if height % 2 or bottom-y != height:
        raise ValueError("Horizontal saliency cropping requires an even, full-height source")
    w = right-x
    columns = p.sum(axis=0, dtype=np.float64)
    prefix = np.r_[0., columns.cumsum()]
    edges = np.linspace(0, len(columns), width+1)
    cumulative = np.interp(edges, np.arange(len(prefix)), prefix)
    masses = cumulative[w:] - cumulative[:-w]
    ties = np.flatnonzero(np.isclose(masses, masses.max(), rtol=0, atol=1e-13))
    desired = width/2 if previous is None else previous
    left = int(ties[np.argmin(abs(ties + w/2 - desired))])
    return (left, 0, left+w, height), left+w/2, float(masses[left])
