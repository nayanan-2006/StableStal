"""Generate continuous-state development predictions; publish complete videos atomically."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch

from src.preprocessing.video_reader import iter_frames
from src.reframing.saliency_crop import Predictions
from src.saliency.unisal_baseline import Baseline, CHECKSUM, ROOT


def main():
    torch.set_num_threads(4)
    model = Baseline()
    samples = json.loads((ROOT/"data/processed/cut_dataset/manifest.json").read_text())["samples"]
    base = ROOT/"outputs/heatmaps/unisal/stitched_validation"
    base.mkdir(parents=True, exist_ok=True)
    for s in samples:
        if s["split"] != "validation":
            continue
        sid, count = s["id"], s["count"]
        path, dest = ROOT/s["path"], base/sid
        with path.open("rb") as file:
            fingerprint = hashlib.file_digest(file,"sha256").hexdigest()
        if dest.exists():
            cache = Predictions(dest,sid,count,(360,640))
            profile = json.loads((dest/"profile_stitched.json").read_text())
            if profile["input_sha256"] != fingerprint or profile["checkpoint_sha256"] != CHECKSUM:
                raise ValueError(f"Cache provenance mismatch: {sid}")
            for k in range(1,count+1):
                cache.read(k)
            continue
        timing = {}
        with TemporaryDirectory(dir=base) as tmp:
            stage = Path(tmp)/sid
            stage.mkdir()
            start = perf_counter()
            samples_rgb = (dict(source_id=sid,index=k,rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                           for k,bgr in enumerate(iter_frames(path),1))
            n = 0
            for frame,p in model.predict_video(samples_rgb,timing=timing):
                n += 1
                if frame["index"] != n or p.shape != (360,640):
                    raise ValueError(f"Bad alignment: {sid}:{n}")
                np.save(stage/f"{n:04d}.npy",p,allow_pickle=False)
            if n != count:
                raise ValueError("Incomplete sequence")
            timing["wall_s"] = perf_counter()-start
            (stage/"profile_stitched.json").write_text(json.dumps(dict(source=sid,first=1,count=n,
                input_sha256=fingerprint,checkpoint_sha256=CHECKSUM,**timing)))
            stage.rename(dest)
            print(sid,n,timing,flush=True)


if __name__ == "__main__":
    main()
