"""Read Phase 11 windows against manifests, not filename position alone."""
import hashlib
import json
import torch
from .cache_optical_flow import catalog,pairs,load,ROOT,REPORT
from src.losses.flow_warp import adjacent

DIGEST="01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27"


def window(s,sources,edits):
    sid=s["id"]
    records=json.loads((REPORT/"coverage/320x180"/f"{sid}_89_96.json").read_text())
    hashes={}
    for row,(i,key) in zip(records,pairs(sid,s["split"],89,96,sources,edits),strict=True):
        adjacent(row["previous"],row["current"])
        if row["previous"]!=i or (key is None)!=row.get("cut",False):
            raise ValueError("Misaligned coverage")
        if key is None:
            yield i,None
            continue
        src,k=key
        m=row["meta"]
        if src not in hashes:
            with (ROOT/sources[src]["source"]).open("rb") as stream:
                hashes[src]=hashlib.file_digest(stream,"sha256").hexdigest()
        if (src,k,k+1,s["split"],hashes[src],DIGEST,[320,180])!=(m["source"],m["previous"],m["current"],m["split"],m["source_sha256"],m["model"]["sha256"],m["model"]["size"]):
            raise ValueError("Invalid cache identity")
        f,b=load(ROOT/row["path"],m)
        yield i,tuple(torch.from_numpy(x).permute(2,0,1)[None] for x in (f,b))
