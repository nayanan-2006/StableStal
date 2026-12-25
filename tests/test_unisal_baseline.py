"""Integration checks: require the isolated CPU environment and real local weights/data."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src.preprocessing.dataset_manifest import MANIFEST, ROOT
from src.preprocessing.saliency_dataset import SaliencyDataset
from src.saliency.unisal_baseline import Baseline, RUN


@pytest.fixture(scope="module")
def baseline():
    torch.set_num_threads(4)
    return Baseline()


@pytest.fixture(scope="module")
def clips():
    ds = SaliencyDataset(ROOT, json.loads(MANIFEST.read_text()), "validation")
    return ds.clip("601", length=12), ds.clip("621", length=2)


def test_official_preprocessing_and_inference(baseline, clips, tmp_path):
    from unisal.data import DHF1KDataset
    from unisal.train import Trainer

    samples, _ = clips
    cfg = json.loads((RUN / "DHF1KDataset.json").read_text())
    context = SimpleNamespace(out_size=cfg["out_size"], preproc_cfg=cfg["preproc_cfg"])

    def get_data(video, offset):
        group = samples[offset-1::5]
        x = DHF1KDataset.preprocess_sequence(context, [s["rgb"] for s in group], "frame", video)
        assert torch.equal(x[0], baseline.preprocess(group[0]["rgb"]))
        return [s["index"] for s in group], x, (360, 640)

    dataset = SimpleNamespace(target_size_dict={601: (360, 640)}, n_images_dict={601: len(samples)},
                              frame_modulo=5, get_data=get_data)
    with torch.inference_mode():
        ref = Trainer.run_inference(SimpleNamespace(model=baseline.model, device="cpu"), "DHF1K",
                                    601, dataset=dataset, return_predictions=True).exp()[0, :, 0].numpy()
    predictions = list(baseline.predict_video(samples, chunk=1))
    assert [s["index"] for s, _ in predictions] == list(range(1, 13))
    maps = np.stack([p for _, p in predictions])
    assert maps.shape == (12, 360, 640) and maps.dtype == np.float32
    assert np.isfinite(maps).all() and maps.min() >= 0
    np.testing.assert_allclose(maps.sum(axis=(1, 2)), 1, atol=1e-6)
    np.testing.assert_allclose(maps, ref, rtol=1e-4, atol=1e-9)
    print("Maximum absolute wrapper/reference difference:", np.abs(maps-ref).max())
    np.save(tmp_path / "density.npy", maps)
    np.testing.assert_array_equal(np.load(tmp_path / "density.npy"), maps)


def test_source_reset_and_chunk_equivalence(baseline, clips):
    a, b = clips
    first = list(baseline.predict_video(b))
    full = list(baseline.predict_video(a, chunk=12))
    chunked = list(baseline.predict_video(a, chunk=1))
    for (_, x), (_, y) in zip(full, chunked, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-9)
    for (_, x), (_, y) in zip(first, baseline.predict_video(b), strict=True):
        np.testing.assert_array_equal(x, y)


def test_invalid_input(baseline, clips):
    a, b = clips
    with pytest.raises(ValueError):
        baseline.preprocess(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        list(baseline.predict_video([a[0], b[0]]))
    with pytest.raises(ValueError):
        list(baseline.predict_video([a[0], a[2]]))
    with pytest.raises(ValueError):
        list(baseline.predict_video(a, chunk=0))
