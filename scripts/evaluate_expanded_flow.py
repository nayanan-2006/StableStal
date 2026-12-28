"""All native adjacent pairs, frozen Phase 11A error. No model inference."""
import json
import numpy as np
import pandas as pd
import torch
from src.preprocessing.expanded_flow import OUT,ROOT,FlowStore
from src.evaluation.temporal_metrics import flow_error
from src.reframing.saliency_crop import Predictions

MODES=("continuous","oracle","detector","soft")


def evaluate(store,sid):
    stitched=sid in store.edits
    row=(store.edits if stitched else store.sources)[sid]
    count=len(row["frames"])
    base=ROOT/"outputs/heatmaps"
    caches={m:Predictions((base/(("unisal/stitched_validation" if stitched else "unisal/validation") if m=="continuous" else "cut_gate/"+m))/sid,sid,count,(360,640)) for m in (MODES if stitched else MODES[:1])}
    candidates=row["detectors"]["adaptive"]["candidates"] if stitched else json.loads((OUT/"candidates"/f"{sid}_adaptive.json").read_text())["cuts"]
    previous={m:c.read(1) for m,c in caches.items()}
    records=[]
    zeros=np.zeros((360,640),bool)
    for i,j,fields,mask in store.sequence(sid,1,count):
        current={m:c.read(j) for m,c in caches.items()}
        record=dict(source=sid,previous=i,current=j,inserted=fields is None,adaptive=j in candidates)
        if fields is not None:
            valid=mask[0,0].numpy()
            b=fields[1][0].permute(1,2,0).numpy()
            record.update(valid=float(valid.mean()),motion=float(np.linalg.norm(b,axis=-1).mean()))
            if valid.any():
                for m in caches:
                    record[m]=flow_error(previous[m],current[m],b,valid,zeros)
        records.append(record)
        previous=current
    return pd.DataFrame(records)


def summaries(data,stitched):
    records=[]
    windows={"whole":np.ones(len(data),bool)}
    if stitched:
        windows.update(pre=data.current<=90,post=data.previous>=91,**{f"first_{n}":data.current.between(91,90+n) for n in (5,15,30)},late=data.previous>=120)
    for policy in (("inserted","adaptive") if stitched else ("unfiltered","adaptive")):
        for w,region in windows.items():
            part=data[region]
            iscut=part[policy] if policy!="unfiltered" else np.zeros(len(part),bool)
            missing=part.inserted & ~iscut
            invalid=~(iscut|missing) & ~part.continuous.notna()
            use=part[~(iscut|missing|invalid)]
            record=dict(source=data.source.iloc[0],window=w,policy=policy,total=len(part),eligible=len(use),
                        excluded=int(np.sum(iscut)),unavailable=int(missing.sum()),invalid=int(invalid.sum()))
            record.update({k:use[k].mean() for k in (("valid",*MODES) if stitched else ("valid","continuous"))})
            records.append(record)
    return records


def main():
    torch.set_num_threads(4)
    store=FlowStore("validation")
    results=[]
    for stitched,collection in ((False,store.sources),(True,store.edits)):
        for sid,s in collection.items():
            if s["split"]!="validation":continue
            folder=OUT/"evaluation"
            folder.mkdir(parents=True,exist_ok=True)
            dest=folder/f"{sid}.csv"
            if not dest.exists():
                df=evaluate(store,sid)
                temp=dest.with_suffix(".tmp")
                df.to_csv(temp,index=False);temp.replace(dest)
            df=pd.read_csv(dest,dtype={"source":str})
            if df.previous.tolist()!=list(range(1,len(s["frames"]))) or df.current.tolist()!=list(range(2,len(s["frames"])+1)):
                raise ValueError("Incomplete evaluation rows")
            for rec in summaries(df,stitched):
                results.append(dict(population="stitched" if stitched else "original",**rec))
            print("Scored",sid,len(df),flush=True)
    table=pd.DataFrame(results)
    table.to_csv(OUT/"per_video.csv",index=False)
    totals=[]
    for (pop,w,policy),g in table.groupby(["population","window","policy"]):
        r=dict(population=pop,window=w,policy=policy)
        r.update(g[["total","eligible","excluded","unavailable","invalid"]].sum().to_dict())
        for key in ("valid",*MODES):
            clean=g.dropna(subset=[key])
            if len(clean):
                r["macro_"+key]=clean[key].mean()
                r["weighted_"+key]=np.average(clean[key],weights=clean.eligible)
        totals.append(r)
    pd.DataFrame(totals).to_csv(OUT/"aggregates.csv",index=False)


if __name__=="__main__":
    main()
