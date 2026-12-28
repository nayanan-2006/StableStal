"""Canonical versioned flow store and split-scoped, lazy temporal sequences."""
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
import cv2
import numpy as np
import torch

from scripts.cache_optical_flow import BASE,ROOT,catalog,pairs,load
from scripts.temporal_data import DIGEST
from src.preprocessing.dataset_manifest import official_split
from src.preprocessing.optical_flow import restore
from src.losses.flow_masks import reliable

OUT=ROOT/"outputs/metrics/temporal_consistency/expanded"
V2=BASE/"v2_320x180"
V1=BASE/"v1_320x180"
RECIPE="C_T_V2;12;rgb-area-320x180;replicate-184;float32-dxdy;cv2-linear-xy-scale"


def sequential(path,start,end):
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES,start-1):
            raise ValueError(f"Cannot seek {path}:{start}")
        for k in range(start,end+1):
            ok,bgr=cap.read()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES))!=k:
                raise ValueError(f"Failed to decode {path}:{k}")
            yield cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


class FlowStore:
    def __init__(self,split):
        if split not in ("train","validation"):
            raise ValueError("Expected official partition")
        self.split=split
        self.sources,self.edits=catalog()
        self.hashes={}

    def location(self,sid,k):
        row=self.sources[sid]
        if row["split"]!=self.split or official_split(int(sid))!=self.split or not 1<=k<row["frame_count"]:
            raise ValueError("Invalid split or nonadjacent source range")
        if sid not in self.hashes:
            with (ROOT/row["source"]).open("rb") as file:
                self.hashes[sid]=hashlib.file_digest(file,"sha256").hexdigest()
        identity=dict(source=sid,split=self.split,previous=k,current=k+1,source_sha256=self.hashes[sid],
                      native=row["resolution"],weights=DIGEST,recipe=RECIPE)
        suffix=Path(self.split)/sid/f"{k:04d}_{k+1:04d}.npz"
        return V2/suffix,V1/suffix,identity

    def read(self,sid,k):
        compact,native,meta=self.location(sid,k)
        if compact.exists():
            with np.load(compact,allow_pickle=False) as d:
                if json.loads(d["identity"].item())!=meta:
                    raise ValueError(f"Wrong compact-cache identity {compact}")
                fields=[d[key] for key in ("forward","backward")]
            if any(x.shape!=(180,320,2) or x.dtype!=np.float32 or not np.isfinite(x).all() for x in fields):
                raise ValueError("Invalid compact flow")
            return tuple(restore(x,*meta["native"]) for x in fields)
        with np.load(native,allow_pickle=False) as d:
            old=json.loads(d["metadata"].item())
        if any(meta[key]!=old[key] for key in ("source","split","previous","current","source_sha256")) or old["model"]["sha256"]!=DIGEST or old["model"]["size"]!=[320,180] or old["model"]["updates"]!=12 or old["shape"]!=[meta["native"][1],meta["native"][0],2]:
            raise ValueError("Wrong native-cache identity")
        if old["model"]["recipe"]!="rgb-area-replicate-bottom-right-v1" or old["directions"]!=["previous_to_current","current_to_previous"]:
            raise ValueError("Incompatible native flow convention")
        return load(native,old)

    def publish(self,sid,k,fields):
        if len(fields)!=2 or any(a.shape!=(180,320,2) or a.dtype!=np.float32 or not np.isfinite(a).all() for a in fields):
            raise ValueError("Invalid compact fields; not publishing")
        dest,_,meta=self.location(sid,k)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent,delete=False,suffix=".tmp") as f:
            tmp=Path(f.name)
            try:
                np.savez(f,identity=json.dumps(meta),forward=fields[0],backward=fields[1])
                f.flush()
            except BaseException:
                f.close();tmp.unlink(missing_ok=True);raise
        try:
            try:
                os.link(tmp,dest)  # Atomic no-clobber on the same filesystem.
            except FileExistsError:
                self.read(sid,k)  # A concurrent writer must have published a valid pair.
        finally:
            tmp.unlink(missing_ok=True)

    def sequence(self,sid,start,end,events=()):
        """Yield (previous,current,fields,valid mask); None fields mean excluded, never missing."""
        for k,key in pairs(sid,self.split,start,end,self.sources,self.edits):
            if key is None or k+1 in events:
                yield k,k+1,None,None
                continue
            fields=self.read(*key)
            tensors=tuple(torch.from_numpy(a).permute(2,0,1)[None] for a in fields)
            yield k,k+1,tensors,reliable(*tensors)

def ordered_predictions(indexed_streams,start,end):
    """Interleave tensors by original index; stacking preserves each stream's autograd graph."""
    pairs_by_index={}
    for stream in indexed_streams:
        for index,value in stream:
            if index in pairs_by_index:
                raise ValueError("Duplicate stream prediction")
            pairs_by_index[index]=value
    if sorted(pairs_by_index)!=list(range(start,end+1)):
        raise ValueError("Missing, extra or misaligned prediction")
    return torch.stack([pairs_by_index[k] for k in range(start,end+1)])


def training_batch(store,sid,start,end,events=()):
    """Materialize only eligible adjacent pairs in one bounded train clip.

    Indices select relative rows in the dense chronological prediction tensor.
    Empty groups are explicit; no synthetic flow fills exclusions.
    """
    if store.split!="train":
        raise ValueError("Training batch requested from non-training store")
    offsets=[];backward=[];masks=[];excluded=[];invalid=[]
    for i,j,fields,mask in store.sequence(sid,start,end,events):
        if fields is None:
            excluded.append(j)
        elif not mask.any():
            invalid.append(j)
        else:
            offsets.append((i-start,j-start))
            backward.append(fields[1])
            masks.append(mask)
    return dict(indices=offsets,count=len(offsets),excluded=excluded,invalid=invalid,
                backward=torch.cat(backward) if backward else None,
                mask=torch.cat(masks) if masks else None)

