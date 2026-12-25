"""CPU wrapper around the pinned, unmodified ECCV 2020 UNISAL model."""
import hashlib
import json
import sys
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "models/baseline/unisal"
RUN = UPSTREAM / "training_runs/pretrained_unisal"
CHECKSUM = "4a9157411f1741d588b15670d15295e998805648b8b6348599fe447298338481"


class Baseline:
    def __init__(self):
        path = RUN / "weights_best.pth"
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM:
            raise ValueError("Missing or unexpected official UNISAL checkpoint; see baseline documentation")
        if str(UPSTREAM) not in sys.path:
            sys.path.insert(0, str(UPSTREAM))
        from unisal.model import UNISAL
        cfg = json.loads((RUN / "UNISAL.json").read_text())
        cfg["cnn_cfg"]["pretrained"] = False  # Strict full checkpoint includes the CNN.
        cfg["verbose"] = 0
        self.model = UNISAL(**cfg)
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.model.eval()
        data = json.loads((RUN / "DHF1KDataset.json").read_text())
        self.modulo = data["frame_modulo"]
        stats = data["preproc_cfg"]
        self.transform = T.Compose([T.ToPILImage(), T.Resize(tuple(data["out_size"]),
                                    interpolation=T.InterpolationMode.LANCZOS), T.ToTensor(),
                                    T.Normalize(stats["rgb_mean"], stats["rgb_std"])])

    def preprocess(self, rgb):
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError("Expected a nonempty uint8 RGB image")
        return self.transform(rgb)

    def predict_video(self, samples, chunk=6, timing=None):
        """One call per independent source. Yield (sample, float32 probability) in order."""
        if not isinstance(chunk, int) or chunk < 1:
            raise ValueError("chunk must be positive")
        timing = timing if timing is not None else {}
        states = [[None] for _ in range(self.modulo)]
        iterator = iter(samples)
        previous = source = target = None
        while block := list(islice(iterator, chunk * self.modulo)):
            ordered = [None] * len(block)
            for s in block:
                if source is not None and (s["source_id"] != source or s["index"] != previous + 1):
                    raise ValueError("Expected consecutive frames from one source video")
                source, previous = s["source_id"], s["index"]
            for offset in range(min(len(block), self.modulo)):
                group = block[offset::self.modulo]
                start = perf_counter()
                x = torch.stack([self.preprocess(s["rgb"]) for s in group])[None]
                for s in group:
                    shape = s["rgb"].shape[:2]
                    if target is not None and shape != target:
                        raise ValueError("Changing source dimensions")
                    target = shape
                timing["preprocess_s"] = timing.get("preprocess_s", 0) + perf_counter() - start
                with torch.inference_mode():
                    start = perf_counter()
                    logp, states[offset] = self.model(x, h0=states[offset], return_hidden=True,
                                                     source="DHF1K", static=False, target_size=target)
                    timing["model_s"] = timing.get("model_s", 0) + perf_counter() - start
                    maps = logp[0, :, 0].exp().numpy()
                mass = maps.sum(axis=(1, 2), keepdims=True, dtype=np.float64)
                if not np.isfinite(mass).all() or (mass <= 0).any():
                    raise ValueError("Invalid UNISAL output mass")
                ordered[offset::self.modulo] = (maps / mass).astype(np.float32)
            yield from zip(block, ordered, strict=True)
