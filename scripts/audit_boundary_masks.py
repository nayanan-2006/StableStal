"""Read-only analysis of verified Phase 12B cache; run from repository root."""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.preprocessing.sam2_masks import POLICY, CONFIG, SHA

CACHE = Path("data/cache/sam_masks") / POLICY
BASE = Path("outputs/metrics/boundary_supervision")
OUT = BASE / "expanded"
PLOTS = Path("outputs/plots/boundary_supervision/expanded")
CUTS = Path("outputs/metrics/temporal_consistency/expanded/candidates")


def read(path):
    return json.loads(Path(path).read_text())


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False))


def candidate_failures(c):
    flags = []
    for name, fails in (("small", c["area"] < .005), ("large", c["area"] > .70),
                        ("mass", c["mass"] < .20), ("enrichment", c["mass"] < 1.2*c["area"]),
                        ("quality", c["quality"] < .65)):
        if fails:
            flags.append(name)
    if not flags and not c["passed"]:
        flags.append("containment_by_elimination")
    return flags


def native_mask(bits, shape):
    return np.unpackbits(bits, count=int(np.prod(shape))).reshape(shape)


def coverage(values, cut):
    a = np.asarray(values, dtype=bool)
    return {name:int(x.sum()) for name,x in [
        ("accepted",a), ("pre",a[:cut-1]), ("post",a[cut-1:]),
        ("first5",a[cut-1:cut+4]), ("first15",a[cut-1:cut+14])]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read("data/processed/DHF1K/manifest.json") if r["split"]=="train"]
    expected = {CACHE/"train"/r["source_id"]/f"{f['index']:06}.npz":(r,f)
                for r in rows for f in r["frames"]}
    actual = set(CACHE.rglob("*.npz"))
    if actual != expected.keys() or len(actual)!=sum(len(r["frames"]) for r in rows):
        raise ValueError(f"inventory mismatch: {actual-expected.keys()}, {expected.keys()-actual}")
    records, failures, lookup = [], Counter(), {}
    logical_bytes = 0
    for path,(r,f) in expected.items():
        with np.load(path,allow_pickle=False) as z:
            rec=json.loads(str(z["meta"]))
            bits=z["bits"]
        sid,idx=r["source_id"],f["index"]
        h,w=reversed(r["resolution"])
        ident=rec["identity"]
        check=dict(source=sid,index=idx,shape=[h,w],split="train",checkpoint=SHA,
                   config=CONFIG,policy=POLICY,context="independent-image",schema=1)
        if any(ident[k]!=v for k,v in check.items()):
            raise ValueError(path)
        accepted=rec["reason"] is None
        if bits.dtype!=np.uint8 or bits.size!=((h*w+7)//8 if accepted else 0):
            raise ValueError(path)
        line=dict(source=sid,index=idx,accepted=accepted,reason=rec["reason"] or "accepted")
        logical_bytes+=path.stat().st_size
        for c in rec["candidates"]:
            failures[line["reason"],"total"]+=1
            for flag in candidate_failures(c):
                failures[line["reason"],flag]+=1
        if accepted:
            m=native_mask(bits,(h,w))
            c=rec["candidates"][rec["selected"]]
            n,_,stats,_=cv2.connectedComponentsWithStats(m)
            x,y=rec["positive_xy"]
            if not m[y,x] or not c["passed"] or n-1!=c["components"] or not np.isclose(m.mean(),c["area"]):
                raise ValueError(f"selected mask mismatch: {path}")
            line.update(area=c["area"],components=n-1,largest=float(stats[1:,-1].max()/m.sum()),
                        mass=c["mass"],enrichment=c["mass"]/c["area"],quality=c["quality"],
                        border=bool(m[[0,-1],:].any() or m[:,[0,-1]].any()))
        records.append(line)
        lookup[sid,idx]=(accepted,f)
    df=pd.DataFrame(records)
    df.to_csv(OUT/"frames.csv",index=False)
    counts=pd.crosstab(df.source,df.reason).reindex(columns=["accepted","diffuse","ambiguous","no eligible candidate"],fill_value=0)
    counts["total"]=counts.sum(axis=1)
    counts["rejected"]=counts.total-counts.accepted
    counts["rate"]=counts.accepted/counts.total
    counts.to_csv(OUT/"sources.csv")
    pd.DataFrame([dict(decision=k,criterion=v,count=n) for (k,v),n in failures.items()]).to_csv(OUT/"candidate_failures.csv",index=False)
    accepted=df[df.accepted]
    cols=["area","components","largest","mass","enrichment","quality"]
    accepted[cols].describe(percentiles=[.1,.25,.5,.75,.9,.95]).to_csv(OUT/"quality.csv")
    adj=[]
    for sid,g in df.groupby("source"):
        cuts=set()
        for detector in ("adaptive","content"):
            cuts.update(read(CUTS/f"{sid}_{detector}.json")["cuts"])
        for a,b in zip(g.itertuples(),g.iloc[1:].itertuples()):
            if b.index!=a.index+1: raise ValueError("unordered originals")
            adj.append(dict(source=sid,index=b.index,cut_candidate=b.index in cuts,
                            prev=a.accepted,current=b.accepted))
    pd.DataFrame(adj).to_csv(OUT/"adjacent.csv",index=False)
    edits=[]
    used=set()
    for e in read("data/processed/cut_dataset/manifest.json")["samples"]:
        if e["split"]!="train": continue
        flags=[]
        for i,f in enumerate(e["frames"],1):
            key=f["source"],f["source_index"]
            ok,orig=lookup[key]
            if i!=f["index"] or any(orig[k]!=f[k] for k in ("density","fixation")):
                raise ValueError("stitch mapping mismatch")
            flags.append(ok)
            if ok: used.add(key)
        edits.append(dict(edit=e["id"],total=len(flags),**coverage(flags,e["inserted_cut"])))
    stitches=pd.DataFrame(edits)
    stitches.to_csv(OUT/"stitches.csv",index=False)
    g=read(next(BASE.glob("generate_*.json")))
    v=read(next(BASE.glob("verify_*.json")))
    for report in (g,v):
        if (len(df),len(accepted),logical_bytes)!=(report["frames"],report["accepted"],report["bytes"]):
            raise ValueError("prior evidence mismatch")
    if v["reused"]!=len(df) or v["inference_s"] or v["load_s"]: raise ValueError("invalid verification")
    t=np.array(g["inference_s"])
    summary=dict(total=len(df),accepted=len(accepted),reasons=df.reason.value_counts().to_dict(),
        stitched=stitches.sum(numeric_only=True).to_dict(),unique_accepted_stitched=len(used),
        border=int(accepted.border.sum()),small=int((accepted.area<.01).sum()),
        fragmented=int((accepted.largest<.8).sum()),multiple=int((accepted.components>1).sum()),
        background_flag=int(((accepted.area>.30)&(accepted.border==True)).sum()),
        bytes=logical_bytes,bytes_per_frame=logical_bytes/len(df),wall_s=g["wall_s"],
        inference_s=t.sum(),calls=len(t),load_s=g["load_s"],overhead_s=g["wall_s"]-t.sum()-g["load_s"],
        fps=len(df)/g["wall_s"],mean_s=t.mean(),quantiles_s=dict(zip(["min","median","p90","p95","max"],np.quantile(t,[0,.5,.9,.95,1]))),
        verify_wall_s=v["wall_s"])
    save("summary.json",summary)


if __name__=="__main__":
    main()
