"""Generate/verify native image pseudo-labels from the training manifest."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil
import torch

from src.preprocessing.sam2_masks import (CONFIG, POLICY, SHA, ImageAdapter, fingerprint,
                                         prompt, publish, retrieve, select)

ROOT = Path("data/cache/sam_masks") / POLICY
PLOTS = Path("outputs/plots/boundary_supervision/pilot")
METRICS = Path("outputs/metrics/boundary_supervision")
MANIFEST = Path("data/processed/DHF1K/manifest.json")


def panel(path, bgr, density, fixation, xy, masks, selected, reason):
    def tile(img, label):
        img = cv2.resize(img, (320,180))
        cv2.putText(img, label, (5,17), 0,.46,(0,0,0),3)
        cv2.putText(img, label, (5,17), 0,.46,(255,255,255),1)
        return img
    click = bgr.copy()
    cv2.circle(click, tuple(xy), 5,(0,255,0),2)
    gaze = cv2.applyColorMap((density*255/density.max()).astype("uint8"), cv2.COLORMAP_INFERNO)
    gaze[cv2.dilate(fixation, np.ones((3,3),np.uint8))>0] = (255,255,0)
    chosen = bgr.copy()
    if selected is not None:
        contours = cv2.findContours(masks[selected].astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(chosen,contours,-1,(0,255,0),2)
    items = [tile(click,"Training RGB + gaze peak"), tile(gaze,"Density + fixations"),
             tile(chosen,reason or "SAM pseudo-boundary")]
    for i in range(3):
        m = np.zeros_like(bgr) if i>=len(masks) else bgr*masks[i][:,:,None]
        items.append(tile(m,"Not prompted" if i>=len(masks) else f"SAM candidate {i}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path),np.vstack([np.hstack(items[:3]),np.hstack(items[3:])])):
        raise IOError(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["pilot","generate","verify"],default="pilot")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--source")
    args=p.parse_args()
    torch.set_num_threads(4)
    rows = [r for r in json.loads(MANIFEST.read_text()) if r["split"]=="train"]
    if args.source:
        rows = [r for r in rows if r["source_id"]==args.source]
    if not rows:
        p.error("unknown training source")
    start=perf_counter()
    edits=json.loads(Path("data/processed/cut_dataset/manifest.json").read_text())["samples"]
    edit=next(e for e in edits if e["id"]=="train_01" and e["split"]=="train")
    anchors={}
    for f in edit["frames"][87:93]:
        anchors.setdefault(f["source"],set()).add(f["source_index"])
    model=None
    load_time=0
    times=[]
    total_bytes=accepted=count=reused=0
    for row in rows:
        sid=row["source_id"]
        indices=anchors.get(sid,set()).copy()
        if sid in {"001","081","161","281","481","561"}:
            mid=len(row["frames"])//2
            indices.update([mid,mid+1])
        pilot=args.mode=="pilot"
        if pilot and not indices:
            continue
        source_hash=fingerprint(row["source"])
        cap=cv2.VideoCapture(row["source"])
        try:
            for f in row["frames"]:
                idx=f["index"]
                if pilot and idx not in indices:
                    continue
                w,h=row["resolution"]
                ident=dict(source=sid,split="train",index=idx,shape=[h,w],video_sha=source_hash,
                           density_sha=fingerprint(f["density"]),checkpoint=SHA,policy=POLICY,
                           config=CONFIG,context="independent-image",schema=1)
                path=ROOT/"train"/sid/f"{idx:06}.npz"
                if path.exists() or args.mode=="verify":
                    mask,record=retrieve(path,ident)
                    reused+=1
                else:
                    if int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=idx-1:
                        cap.set(cv2.CAP_PROP_POS_FRAMES,idx-1)
                    ok,bgr=cap.read()
                    density=cv2.imread(f["density"],0)
                    if not ok or bgr.shape[:2]!=(h,w) or density is None or density.shape!=(h,w):
                        raise ValueError(f"unaligned frame {sid}:{idx}")
                    d,xy,reason=prompt(density)
                    masks=[]
                    selected=None
                    candidates=[]
                    elapsed=None
                    if reason is None:
                        if model is None:
                            tick=perf_counter()
                            model=ImageAdapter(args.device)
                            load_time=perf_counter()-tick
                        tick=perf_counter()
                        masks,scores=model.predict(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),[xy],[1])
                        elapsed=perf_counter()-tick
                        times.append(elapsed)
                        selected,candidates=select(d,xy,masks,scores)
                        reason="no eligible candidate" if selected is None else None
                    mask=None if selected is None else masks[selected]
                    record=dict(reason=reason,positive_xy=xy,selected=selected,candidates=candidates,
                                inference_seconds=elapsed,device=args.device)
                    if pilot:
                        panel(PLOTS/f"{sid}_{idx:06}.jpg",bgr,d,cv2.imread(f["fixation"],0),
                              xy,masks,selected,reason)
                    publish(path,ident,record,mask)
                accepted+=mask is not None
                count+=1
                total_bytes+=path.stat().st_size
        finally:
            cap.release()
        print(sid,count,flush=True)
    mem=psutil.Process().memory_info()
    report=dict(mode=args.mode,device=args.device,frames=count,accepted=accepted,rejected=count-accepted,
                reused=reused,bytes=total_bytes,load_s=load_time,inference_s=times,
                wall_s=perf_counter()-start,peak_working_set_bytes=getattr(mem,"peak_wset",None))
    print(json.dumps(report))
    METRICS.mkdir(parents=True,exist_ok=True)
    from time import time_ns
    (METRICS/f"{args.mode}_{time_ns()}.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
