"""Synthetic pytest fixtures only. None of these images validate real DHF1K access."""
import cv2
import numpy as np
import pytest

from src.preprocessing.dataset_manifest import RAW, build_manifest
from src.preprocessing.saliency_dataset import SaliencyDataset


def fixture(root, number=1):
    directory = RAW / str(number)
    spec = {"id": number}
    for key in ("source", "density", "fixation"):
        folder = directory / key
        (root / folder).mkdir(parents=True)
        spec[key] = folder.as_posix()
        for i in (11, 9, 10):
            a = np.zeros((8, 12), np.uint8)
            a[:4] = 255 if key == "fixation" else i
            if key == "source":
                a = np.dstack((a, a, a * 2))
            assert cv2.imwrite(str(root / folder / f"{i}.png"), a)
    return spec


def test_alignment_and_loader(tmp_path):
    a, b = fixture(tmp_path), fixture(tmp_path, 601)
    rows = build_manifest(tmp_path, [b, a])
    assert rows == build_manifest(tmp_path, [a, b])
    assert [r["split"] for r in rows] == ["train", "validation"]
    assert all(r["status"] == "valid" for r in rows)
    assert [f["index"] for f in rows[0]["frames"]] == [9, 10, 11]
    ds = SaliencyDataset(tmp_path, rows, "train", (6, 4))
    clip = ds.clip("001", length=2, stride=2)
    assert [s["index"] for s in clip] == [9, 11]
    for s in clip:
        assert s["rgb"].shape == (4, 6, 3)
        assert s["rgb"][0, 0].tolist() == [2*s["index"], s["index"], s["index"]]
        assert s["density"].dtype == np.float32 and np.isclose(s["density"].sum(), 1)
        assert s["density"].shape == s["fixation"].shape == (4, 6)
        assert s["fixation"].dtype == bool and s["fixation"].sum() == 12
    with pytest.raises(IndexError):
        ds.clip("001", start=1, length=3)
    with pytest.raises(KeyError):
        ds.frame("601", 0)
    with pytest.raises(ValueError):
        ds.clip("001", stride=0)


def test_duplicate_and_leakage(tmp_path):
    a = fixture(tmp_path)
    rows = build_manifest(tmp_path, [a, dict(a, id="0001", split="validation")])
    assert all(r["status"] == "excluded" for r in rows)
    assert any("official" in e for r in rows for e in r["errors"])
    assert not SaliencyDataset(tmp_path, rows, "train").sources


@pytest.mark.parametrize("damage", ["missing", "corrupt", "empty", "shape", "gap", "fixation"])
def test_bad_inputs(tmp_path, damage):
    a = fixture(tmp_path)
    path = tmp_path / a["density"] / "10.png"
    if damage == "missing":
        path.unlink()
    elif damage == "corrupt":
        path.write_bytes(b"invalid")
    elif damage == "gap":
        (tmp_path / a["source"] / "10.png").unlink()
    elif damage == "fixation":
        cv2.imwrite(str(tmp_path / a["fixation"] / "9.png"), np.full((8,12), 42, np.uint8))
    else:
        cv2.imwrite(str(path), np.zeros((3, 3) if damage == "shape" else (8, 12), np.uint8))
    row, = build_manifest(tmp_path, [a])
    assert row["status"] == "excluded" and row["errors"]
    if damage == "missing":
        assert row["missing_density"] == 1


def test_held_out_and_no_optional_fixations(tmp_path):
    a = fixture(tmp_path, 701)
    with pytest.raises(ValueError, match="held out"):
        build_manifest(tmp_path, [a])
    a.pop("density")
    a.pop("fixation")
    rows = build_manifest(tmp_path, [a])
    sample = SaliencyDataset(tmp_path, rows, "test").frame("701", 0)
    assert sample["density"] is None and sample["fixation"] is None


def test_avi_loader(tmp_path):
    spec = fixture(tmp_path)
    folder = tmp_path / spec["source"]
    path = folder.parent / "001.AVI"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (12, 8))
    assert writer.isOpened()
    try:
        for index in (9, 10, 11):
            writer.write(cv2.imread(str(folder / f"{index}.png")))
    finally:
        writer.release()
    spec.update(source=path.relative_to(tmp_path).as_posix(), first_index=9)
    rows = build_manifest(tmp_path, [spec])
    assert rows[0]["valid_pairs"] == 3 and rows[0]["status"] == "valid"
    ds = SaliencyDataset(tmp_path, rows, "train")
    clip = ds.clip("001", start=1, length=2)
    assert [sample["index"] for sample in clip] == [10, 11]
