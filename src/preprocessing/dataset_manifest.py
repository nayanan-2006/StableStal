"""Validate an explicit inventory after inspecting the local authorized release."""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = Path("data/raw/DHF1K")
MANIFEST = ROOT / "data/processed/DHF1K/manifest.json"


def official_split(number):
    if not 1 <= number <= 1000:
        raise ValueError(f"Outside DHF1K ID range: {number}")
    if number <= 600:
        return "train"
    return "validation" if number <= 700 else "test"


def indexed_images(root, directory, errors):
    files = {}
    folder = root / directory
    if not folder.is_dir():
        errors.append(f"Missing directory: {directory}")
        return files
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        if not path.stem.isdecimal():
            errors.append(f"Non-numeric image name: {path.name}")
            continue
        index = int(path.stem)
        if index in files:
            errors.append(f"Duplicate frame index {index}: {directory}")
        files[index] = path.relative_to(root).as_posix()
    return files


def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Unreadable video: {path.name}")
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        decoded = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            decoded += 1
            yield image
        if reported > 0 and decoded != reported:
            raise ValueError(f"Decoded {decoded}, container reports {reported} frames")
    finally:
        cap.release()


def inspect_source(root, spec):
    number = int(spec["id"])
    split = official_split(number)
    errors = []
    row = dict(dataset="DHF1K", source_id=str(number).zfill(3), split=split,
               errors=errors, frames=[], resolution=None, annotation_resolution=None,
               missing_density=0, missing_fixation=0, valid_pairs=0)
    if spec.get("split", split) != split:
        errors.append("Declared split conflicts with official source ID")
    for key in ("source", "density", "fixation"):
        value = spec.get(key)
        row[key] = None
        if value is not None:
            path = (root / value).resolve()
            if not path.is_relative_to((root / RAW).resolve()):
                raise ValueError(f"{key} outside raw DHF1K directory")
            row[key] = path.relative_to(root).as_posix()
    if not row["source"]:
        raise ValueError("Missing source path")
    if split == "test" and (row["density"] or row["fixation"]):
        raise ValueError("Official test annotations are held out")
    maps = indexed_images(root, row["density"], errors) if row["density"] else {}
    fixes = indexed_images(root, row["fixation"], errors) if row["fixation"] else {}
    path = root / row["source"]
    images = {}
    if path.is_dir():
        images = indexed_images(root, row["source"], errors)
        stream = ((i, cv2.imread(str(root / images[i]))) for i in sorted(images))
    else:
        stream = enumerate(video_frames(path), int(spec["first_index"]))
    indices = set()
    try:
        for i, frame in stream:
            indices.add(i)
            record = dict(index=i, image=images.get(i), density=maps.get(i), fixation=fixes.get(i))
            row["frames"].append(record)
            if frame is None:
                errors.append(f"{i}: unreadable frame")
                continue
            size = list(frame.shape[1::-1])
            if row["resolution"] is None:
                row["resolution"] = size
            if size != row["resolution"]:
                errors.append(f"{i}: changing frame resolution")
            for key in ("density", "fixation"):
                if not record[key]:
                    if split != "test" and (key == "density" or row[key]):
                        row["missing_" + key] += 1
                        errors.append(f"{i}: missing {key}")
                    continue
                m = cv2.imread(str(root / record[key]), cv2.IMREAD_UNCHANGED)
                if m is None or m.ndim != 2 or list(m.shape[::-1]) != size:
                    errors.append(f"{i}: unreadable or unexpected {key} dimensions")
                    continue
                if key == "density":
                    row["annotation_resolution"] = list(m.shape[::-1])
                    if not m.any():
                        errors.append(f"{i}: empty density")
                    else:
                        row["valid_pairs"] += 1
                elif not np.isin(m, [0, 1, 255]).all() or len(np.unique(m)) > 2:
                    errors.append(f"{i}: nonbinary fixation")
    except ValueError as exc:
        errors.append(str(exc))
    if not indices:
        errors.append("No readable sequence")
    elif max(indices) - min(indices) + 1 != len(indices):
        errors.append("Missing frame index within sequence")
    if (maps.keys() | fixes.keys()) - indices:
        errors.append("Unmatched annotation indices")
    row["frame_count"] = len(indices)
    row["annotations_available"] = bool(maps)
    row["status"] = "excluded" if errors else "valid"
    return row


def build_manifest(root, specs):
    rows = [inspect_source(root.resolve(), spec) for spec in specs]
    ids = Counter(r["source_id"] for r in rows)
    paths = Counter(r["source"] for r in rows)
    for row in rows:
        if ids[row["source_id"]] > 1 or paths[row["source"]] > 1:
            row["errors"].append("Duplicate source ID or source path; possible split leakage")
            row["status"] = "excluded"
    return sorted(rows, key=lambda r: (r["source_id"], r["source"]))
