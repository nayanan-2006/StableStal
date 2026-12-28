"""Project verified original caches into self-contained, lossless clip shards (no teacher)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from src.preprocessing.expanded_flow import FlowStore, OUT, sequential, training_batch
from src.preprocessing.sam2_masks import fingerprint
from src.training.boundary_data import BoundaryTargets


def stage(config, folder):
    store=FlowStore("train")
    labels=BoundaryTargets(store.sources,store.edits)
    entries=[]
    folder.mkdir(parents=True,exist_ok=True)
    for sid,start in config["clips"]:
        length=config["targets_per_clip"]
        end=start+length-1
        edit=sid in store.edits
        row=(store.edits if edit else store.sources)[sid]
        if row["split"]!="train" or start<12 or length<2 or end>len(row["frames"]):
            raise ValueError("invalid training window")
        events=row["detectors"]["adaptive"]["candidates"] if edit else json.loads((OUT/"candidates"/f"{sid}_adaptive.json").read_text())["cuts"]
        cut=row["inserted_cut"] if edit else 0
        exclusion=sorted(set(events)|({cut} if cut else set()))
        pairs=training_batch(store,sid,start,end,exclusion)
        masks,eligible,keys=labels.batch(sid,range(start,end+1))
        frames=list(sequential(row["path" if edit else "source"],start-11,end))
        gt=np.stack([cv2.imread(f["density"],0) for f in row["frames"][start-1:end]])
        h,w=frames[-1].shape[:2]
        if gt.shape!=(length,h,w) or not gt.sum((1,2)).all(): raise ValueError("invalid density")
        path=folder/f"{sid}_{start}_{end}.npz"
        entry=dict(file=path.name,split="train",source=sid,start=start,end=end,keys=keys,
                   cut=cut,events=events,excluded=pairs["excluded"],invalid=pairs["invalid"])
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f,rgb=np.stack(frames),gt=gt,eligible=eligible.numpy(),targets=masks.numpy(),
                                indices=np.array(pairs["indices"],dtype=np.int64).reshape(-1,2),
                                backward=pairs["backward"].numpy() if pairs["count"] else np.empty((0,2,h,w),np.float32),
                                reliable=pairs["mask"].numpy() if pairs["count"] else np.empty((0,1,h,w),bool))
        path.with_suffix(".tmp").replace(path)
        entries.append(dict(entry,sha=fingerprint(path),bytes=path.stat().st_size))
    manifest=folder/"manifest.json"
    manifest.with_suffix(".tmp").write_text(json.dumps(entries,indent=2))
    manifest.with_suffix(".tmp").replace(manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=Path("configs/trainer.json"))
    p.add_argument("--out",type=Path,default=Path("outputs/training_shards/pilot"))
    a=p.parse_args()
    stage(json.loads(a.config.read_text(encoding="utf-8-sig")),a.out)
