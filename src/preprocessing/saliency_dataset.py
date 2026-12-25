"""RGB uint8, per-frame unit-mass float32 density, and separate binary fixation."""
from itertools import islice
from contextlib import closing

import cv2
import numpy as np

from .dataset_manifest import video_frames


class SaliencyDataset:
    def __init__(self, root, manifest, split, size=None):
        if split not in {"train", "validation", "test"}:
            raise ValueError("Unknown split")
        if size is not None and (len(size) != 2 or not all(isinstance(x, int) and x > 0 for x in size)):
            raise ValueError("Expected positive (width, height)")
        self.root = root
        self.size = size
        self.sources = {r["source_id"]: r for r in manifest
                        if r["split"] == split and r["status"] == "valid"}

    def _load(self, source, record, bgr):
        if bgr is None:
            raise ValueError("Unreadable RGB frame")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.size:
            rgb = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA)
        result = dict(source_id=source, index=record["index"], rgb=rgb)
        for key in ("density", "fixation"):
            result[key] = None
            if record[key] is None:
                continue
            m = cv2.imread(str(self.root / record[key]), cv2.IMREAD_UNCHANGED)
            if m is None:
                raise ValueError(f"Unreadable {key}")
            if key == "density":
                m = m.astype(np.float32)
                if self.size:
                    m = cv2.resize(m, self.size, interpolation=cv2.INTER_AREA)
                mass = m.sum(dtype=np.float64)
                if mass <= 0:
                    raise ValueError("Empty density map")
                result[key] = (m / float(mass)).astype(np.float32)
            else:
                if self.size:
                    m = cv2.resize(m, self.size, interpolation=cv2.INTER_NEAREST)
                result[key] = m != 0
        return result

    def clip(self, source, start=0, length=1, stride=1):
        """Start is a zero-based position; returned indices retain source numbering."""
        row = self.sources[source]
        if min(length, stride) < 1 or start < 0:
            raise ValueError("Invalid clip parameters")
        stop = start + (length - 1) * stride + 1
        if stop > row["frame_count"]:
            raise IndexError("Clip exceeds source boundary")
        records = row["frames"][start:stop:stride]
        if records[0]["image"] is not None:
            return [self._load(source, r, cv2.imread(str(self.root / r["image"]))) for r in records]
        with closing(video_frames(self.root / row["source"])) as stream:
            return [self._load(source, r, image) for r, image in
                    zip(records, islice(stream, start, stop, stride), strict=True)]

    def frame(self, source, position):
        return self.clip(source, position)[0]
