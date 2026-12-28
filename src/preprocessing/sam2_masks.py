"""Offline native-XY SAM 2 prompting and source-frame cache (no deployment imports)."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

POLICY = "density-point-v1"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
WEIGHT = Path("models/checkpoints/sam2.1_hiera_tiny.pt")
SHA = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"


def fingerprint(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prompt(density):
    d = np.asarray(density, dtype=np.float64)
    if d.ndim != 2 or not np.isfinite(d).all() or d.min() < 0 or not d.sum():
        raise ValueError("invalid gaze density")
    d = d / d.sum()
    s = min(d.shape)
    smooth = cv2.GaussianBlur(d, (0, 0), .015*s)
    y, x = np.unravel_index(smooth.argmax(), d.shape)
    yy, xx = np.ogrid[:d.shape[0], :d.shape[1]]
    outside = (yy-y)**2 + (xx-x)**2 > (.2*s)**2
    n = int(np.ceil(d.size*.1))
    reason = None
    if np.partition(d.ravel(), -n)[-n:].sum() < .35:
        reason = "diffuse"
    elif smooth[outside].max(initial=0) >= .8*smooth[y, x]:
        reason = "ambiguous"
    return d, [int(x), int(y)], reason


def select(d, xy, masks, scores):
    candidates = []
    for i, (m, score) in enumerate(zip(masks, scores, strict=True)):
        if m.dtype != bool or m.shape != d.shape or not np.isfinite(score):
            raise ValueError("invalid SAM candidate")
        area, mass = float(m.mean()), float(d[m].sum())
        passed = bool(m[xy[1], xy[0]] and .005 <= area <= .70 and mass >= .20
                      and mass >= 1.2*area and score >= .65)
        candidates.append(dict(index=i, quality=float(score), area=area, mass=mass,
                               components=cv2.connectedComponents(m.astype("uint8"))[0]-1,
                               passed=passed))
    best = max((c for c in candidates if c["passed"]),
               key=lambda c: (c["quality"], c["mass"], -c["index"]), default=None)
    return (None if best is None else best["index"]), candidates


class ImageAdapter:
    def __init__(self, device="cpu", config=CONFIG, weight=WEIGHT, sha=SHA):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        if fingerprint(weight) != sha:
            raise ValueError("checkpoint digest mismatch")
        self.predictor = SAM2ImagePredictor(build_sam2(config, str(weight), device=device,
                                                       apply_postprocessing=False).eval())

    def predict(self, rgb, points=(), labels=(), box=None):
        import torch
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("expected native uint8 RGB")
        h, w = rgb.shape[:2]
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        b = None if box is None else np.asarray(box, dtype=np.float32).reshape(4)
        coords = pts if b is None else np.vstack([pts, b.reshape(2, 2)])
        if not len(coords) or not np.isfinite(coords).all() or (coords < 0).any() or (coords >= [w,h]).any():
            raise ValueError("invalid native XY coordinates")
        if len(labels) != len(pts) or not np.isin(labels, [0,1]).all() or (b is not None and (b[2:] <= b[:2]).any()):
            raise ValueError("invalid box or point labels")
        with torch.inference_mode():
            self.predictor.set_image(rgb)
            m, q, _ = self.predictor.predict(pts if len(pts) else None,
                np.asarray(labels) if len(pts) else None, box=b, multimask_output=True)
        if m.shape != (len(q),h,w) or not np.isin(m,[0,1]).all() or not np.isfinite(q).all():
            raise ValueError("invalid native SAM output")
        return m.astype(bool), q


def publish(path, identity, record, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    if mask is not None and (mask.dtype != bool or list(mask.shape) != identity["shape"]):
        raise ValueError("invalid native mask")
    bits = np.packbits(mask) if mask is not None else np.empty(0, np.uint8)
    meta = json.dumps(dict(identity=identity, **record), sort_keys=True)
    digest = hashlib.sha256(meta.encode() + bits.tobytes()).hexdigest()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, bits=bits, meta=meta, sha=digest)
            f.flush()
            os.fsync(f.fileno())
        finally:
            f.close()
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()
    restored, _ = retrieve(path, identity)
    if not np.array_equal(restored, mask):
        raise ValueError("cache round trip mismatch")


def retrieve(path, identity):
    with np.load(path, allow_pickle=False) as z:
        bits, meta = z["bits"], str(z["meta"])
        if hashlib.sha256(meta.encode() + bits.tobytes()).hexdigest() != str(z["sha"]):
            raise ValueError("cache digest mismatch")
    data = json.loads(meta)
    if data["identity"] != identity:
        raise ValueError("cache identity mismatch")
    size = int(np.prod(identity["shape"]))
    expected = 0 if data["reason"] else (size+7)//8
    if bits.dtype != np.uint8 or bits.shape != (expected,):
        raise ValueError("invalid cache payload")
    mask = None if not expected else np.unpackbits(bits, count=size).reshape(identity["shape"]).astype(bool)
    return mask, data


def stitched_image_target(root, edit_split, occurrence, original_identity):
    """Read a canonical original-image target, not a prediction on recompressed pixels."""
    key = (edit_split, occurrence["source"], occurrence["source_index"], "independent-image")
    expected = tuple(original_identity[k] for k in ("split", "source", "index", "context"))
    if key != expected or edit_split != "train":
        raise ValueError("incompatible stitched target context")
    path = root / edit_split / occurrence["source"] / f"{occurrence['source_index']:06}.npz"
    return retrieve(path, original_identity)
