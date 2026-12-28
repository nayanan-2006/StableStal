"""Stratified contact sheets and a bounded, source-balanced cached-flow diagnostic."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from scripts.audit_boundary_masks import CACHE, OUT, PLOTS, native_mask, read

SEED=1202


def payload(source,index):
    with np.load(CACHE/"train"/source/f"{index:06}.npz",allow_pickle=False) as z:
        r=json.loads(str(z["meta"]))
        m=None if r["reason"] else native_mask(z["bits"],r["identity"]["shape"])
    return r,m


def tile(img,label):
    small=cv2.resize(img,(250,140))
    cv2.rectangle(small,(0,0),(249,18),(0,0,0),-1)
    cv2.putText(small,label,(3,13),0,.39,(255,255,255),1,cv2.LINE_AA)
    return small


def panel(source,index,label,row):
    cap=cv2.VideoCapture(row["source"])
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,index-1)
        ok,bgr=cap.read()
        if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES))!=index: raise ValueError("video alignment")
    finally:
        cap.release()
    f=row["frames"][index-1]
    d=cv2.imread(f["density"],0)
    fix=cv2.imread(f["fixation"],0)>0
    rec,m=payload(source,index)
    gaze=cv2.applyColorMap(d,cv2.COLORMAP_INFERNO)
    gaze[cv2.dilate(fix.astype("uint8"),np.ones((3,3),np.uint8))>0]=(255,255,0)
    cv2.drawMarker(gaze,tuple(rec["positive_xy"]),(0,255,0),cv2.MARKER_CROSS,19,2)
    overlay=bgr.copy()
    if m is not None:
        contours=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(overlay,contours,-1,(0,255,0),2)
    binary=np.zeros_like(d) if m is None else 255*m
    return np.hstack([tile(bgr,f"{source}:{index} {label}"),tile(gaze,"Density / fixations / gaze peak"),
                      tile(cv2.cvtColor(binary,cv2.COLOR_GRAY2BGR),"No mask stored" if m is None else "Cached pseudo-mask"),
                      tile(overlay,rec["reason"] or "Selected boundary")])


def main():
    import torch
    from src.preprocessing.expanded_flow import FlowStore
    torch.set_num_threads(4)
    PLOTS.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(OUT/"frames.csv",dtype={"source":str})
    adj=pd.read_csv(OUT/"adjacent.csv",dtype={"source":str})
    rows={r["source_id"]:r for r in read("data/processed/DHF1K/manifest.json")}
    rng=np.random.default_rng(SEED)
    samples=[]
    def sheet(name,items):
        images=[]
        for sid,i,label in items:
            images.append(panel(sid,i,label,rows[sid]))
            samples.append(dict(sheet=name,source=sid,index=i,selection=label))
        if not cv2.imwrite(str(PLOTS/f"{name}.jpg"),np.vstack(images)): raise IOError(name)
    for sid,g in df.groupby("source"):
        items=[]
        for ok in [True,False]:
            sub=g[g.accepted==ok]
            if len(sub): items.append((sid,int(rng.choice(sub["index"])),"random accept" if ok else "random reject"))
        sheet("random_"+sid,items)
    good=df[df.accepted]
    hard=[]
    for label,g in [("low score",good.nsmallest(1,"quality")),("high score",good.nlargest(1,"quality")),
                    ("small",good.nsmallest(1,"area")),("large",good.nlargest(1,"area")),
                    ("fragmented",good.nsmallest(1,"largest")),
                    ("background risk",good[good.border==True].nlargest(1,"area"))]:
        hard.extend((r.source,r.index,label) for r in g.itertuples())
    sheet("targeted_extremes",hard)
    flips=adj[(adj.prev!=adj.current)&~adj.cut_candidate].sample(3,random_state=SEED)
    sheet("targeted_switches",[(r.source,i,"switch pair") for r in flips.itertuples() for i in (r.index-1,r.index)])
    pd.DataFrame(samples).to_csv(OUT/"visual_index.csv",index=False)
    store=FlowStore("train")
    flow=[]
    for sid,g in adj[adj.prev & adj.current & ~adj.cut_candidate].groupby("source"):
        for j in sorted(rng.choice(g["index"],min(5,len(g)),replace=False)):
            _,prev=payload(sid,j-1)
            _,cur=payload(sid,j)
            _,_,fields,valid=next(store.sequence(sid,int(j-1),int(j)))
            b=fields[1][0].permute(1,2,0).numpy()
            y,x=np.indices(cur.shape,dtype=np.float32)
            warped=cv2.remap(prev,x+b[:,:,0],y+b[:,:,1],cv2.INTER_NEAREST)
            reliable=valid[0,0].numpy()
            union=((warped|cur).astype(bool)&reliable).sum()
            inter=((warped&cur).astype(bool)&reliable).sum()
            flow.append(dict(source=sid,current=j,reliable=reliable.mean(),intersection=inter,
                             union=union,iou=inter/union if union else None))
    pd.DataFrame(flow).to_csv(OUT/"flow_sample.csv",index=False)


if __name__=="__main__":
    main()
