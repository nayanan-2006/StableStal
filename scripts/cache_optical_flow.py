"""Offline, canonical original-frame pair caches. Frame ranges are inclusive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2
import numpy as np
import torch

from src.preprocessing.dataset_manifest import ROOT,MANIFEST,official_split
from src.preprocessing.optical_flow import Estimator

BASE=ROOT/"data/cache/optical_flow"
REPORT=ROOT/"outputs/metrics/temporal_consistency"


def catalog():
    sources={s["source_id"]:s for s in json.loads(MANIFEST.read_text())}
    edits={s["id"]:s for s in json.loads((ROOT/"data/processed/cut_dataset/manifest.json").read_text())["samples"]}
    return sources,edits


def pairs(sid,split,start,end,sources,edits):
    row=(edits if sid in edits else sources)[sid]
    records=row["frames"]
    if row["split"]!=split or not 1<=start<end<=len(records):
        raise ValueError("Invalid range or source partition")
    for i in range(start,end):
        a,b=records[i-1:i+1]
        if (a["index"],b["index"])!=(i,i+1):
            raise ValueError("Nonadjacent manifest records")
        src=a.get("source",sid)
        dst=b.get("source",sid)
        for key in (src,dst):
            if sources[key]["split"]!=split or official_split(int(key))!=split:
                raise ValueError("Cross-partition source reference")
        if src!=dst or b.get("inserted_cut"):
            yield i,None
            continue
        prev=a.get("source_index",i)
        if b.get("source_index",i+1)!=prev+1:
            raise ValueError("Nonadjacent source indices")
        yield i,(src,prev)


def read_rgb(path,index):
    cap=cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,index-1)
        ok,img=cap.read()
        if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES))!=index:
            raise ValueError(f"Cannot decode {path}:{index}")
        return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def load(path,expected):
    with np.load(path,allow_pickle=False) as data:
        if json.loads(data["metadata"].item())!=expected:
            raise ValueError(f"Stale/misaligned cache: {path}")
        fields=tuple(data[k] for k in ("forward","backward"))
    if any(f.shape!=tuple(expected["shape"]) or f.dtype!=np.float32 or not np.isfinite(f).all() for f in fields):
        raise ValueError("Invalid flow fields")
    return fields


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id",nargs="+",required=True)
    parser.add_argument("--split",choices=["train","validation"],required=True)
    parser.add_argument("--start",type=int,required=True)
    parser.add_argument("--end",type=int,required=True)
    parser.add_argument("--width",type=int,default=320)
    parser.add_argument("--height",type=int,default=180)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    torch.set_num_threads(4)
    model=Estimator(args.width,args.height,args.device)
    sources,edits=catalog()
    hashes={}
    for sid in args.id:
        rows=[]
        for i,key in pairs(sid,args.split,args.start,args.end,sources,edits):
            row=dict(previous=i,current=i+1)
            rows.append(row)
            if key is None:
                row["cut"]=True
                continue
            src,k=key
            path=ROOT/sources[src]["source"]
            if src not in hashes:
                with path.open("rb") as stream:
                    hashes[src]=hashlib.file_digest(stream,"sha256").hexdigest()
            w,h=sources[src]["resolution"]
            meta=dict(source=src,split=args.split,previous=k,current=k+1,source_sha256=hashes[src],
                      model=model.meta,shape=[h,w,2],dtype="float32",directions=["previous_to_current","current_to_previous"])
            folder=BASE/f"v1_{args.width}x{args.height}"/args.split/src
            folder.mkdir(parents=True,exist_ok=True)
            dest=folder/f"{k:04d}_{k+1:04d}.npz"
            if not dest.exists():
                a,b=(read_rgb(path,j) for j in (k,k+1))
                start=perf_counter()
                f,r=model.pair(a,b)
                elapsed=perf_counter()-start
                with NamedTemporaryFile(dir=folder,suffix=".npz",delete=False) as stream:
                    tmp=Path(stream.name)
                try:
                    np.savez(tmp,forward=f,backward=r,metadata=json.dumps(meta),estimate_s=elapsed)
                    load(tmp,meta)
                    os.replace(tmp,dest)
                finally:
                    tmp.unlink(missing_ok=True)
            else:
                load(dest,meta)
            row.update(path=dest.relative_to(ROOT).as_posix(),meta=meta)
        report=REPORT/"coverage"/f"{args.width}x{args.height}"
        report.mkdir(parents=True,exist_ok=True)
        (report/f"{sid}_{args.start}_{args.end}.json").write_text(json.dumps(rows,indent=2))
        print(sid,len(rows),sum("path" in r for r in rows),flush=True)


if __name__=="__main__":
    main()
