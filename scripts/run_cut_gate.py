"""Per-video validated, atomic prediction caches; no access to validation labels."""
import hashlib
import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import cv2
import numpy as np
import torch

from src.preprocessing.dataset_manifest import ROOT
from src.preprocessing.video_reader import iter_frames
from src.reframing.saliency_crop import Predictions
from src.saliency.stablesal_model import StableSal
from src.saliency.unisal_baseline import CHECKSUM
from src.saliency.cut_aware_state import event_source


def frames(s):
    for i,bgr in enumerate(iter_frames(ROOT/s["path"]),1):
        yield dict(source_id=s["id"],index=i,rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))


def main():
    torch.set_num_threads(4)
    model=StableSal()
    cases=[s for s in json.loads((ROOT/"data/processed/cut_dataset/manifest.json").read_text())["samples"] if s["split"]=="validation"]
    first=cases[0]
    # Real smoke includes all five offset crossings, compare to saved baseline.
    trace=[]
    cache=Predictions(ROOT/"outputs/heatmaps/unisal/stitched_validation"/first["id"],first["id"],180,(360,640))
    error=0.
    for f,p in model.predict(islice(frames(first),95),[91],"continuous",trace):
        error=max(error,float(abs(p-cache.read(f["index"])).max()))
    if error>1e-7 or [r["index"] for r in trace if r["events"]]!=list(range(91,96)):
        raise ValueError(f"Smoke parity or stride failure: {error}")
    print("Continuous parity maximum absolute error:",error,flush=True)
    report=ROOT/"outputs/metrics/cut_gate"
    report.mkdir(parents=True,exist_ok=True)
    (report/"parity.json").write_text(json.dumps(dict(frames=95,max_abs=error,tolerance=1e-7)))
    for s in cases:
        sid=s["id"]
        with (ROOT/s["path"]).open("rb") as file:
            identity=hashlib.file_digest(file,"sha256").hexdigest()
        for mode in ("oracle","detector","soft"):
            events=event_source(s,mode)
            parent=ROOT/"outputs/heatmaps/cut_gate"/mode
            parent.mkdir(parents=True,exist_ok=True)
            dest=parent/sid
            if not dest.exists():
                with TemporaryDirectory(dir=parent) as tmp:
                    stage=Path(tmp)/sid
                    stage.mkdir()
                    trace=[]
                    start=perf_counter()
                    for f,p in model.predict(frames(s),events,mode,trace):
                        np.save(stage/f"{f['index']:04d}.npy",p,allow_pickle=False)
                    elapsed=perf_counter()-start
                    profile=dict(source=sid,first=1,count=s["count"],mode=mode,events=events,trace=trace,
                                 wall_s=elapsed,input_sha256=identity,checkpoint_sha256=CHECKSUM)
                    (stage/"profile_gate.json").write_text(json.dumps(profile))
                    Predictions(stage,sid,s["count"],(360,640))
                    stage.rename(dest)
            profile=json.loads((dest/"profile_gate.json").read_text())
            if (profile["events"],profile["mode"],profile["input_sha256"],profile["checkpoint_sha256"])!=(events,mode,identity,CHECKSUM):
                raise ValueError(f"Stale cache: {dest}")
            maps=Predictions(dest,sid,s["count"],(360,640))
            for i in range(1,s["count"]+1):
                maps.read(i)
            print(sid,mode,round(profile["wall_s"],2),flush=True)


if __name__=="__main__":
    main()
