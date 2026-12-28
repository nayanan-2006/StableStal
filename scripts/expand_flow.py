"""Train-first, atomic and restartable bidirectional RAFT cache expansion."""
import argparse
import json
import shutil
from time import perf_counter
import cv2
import numpy as np
import torch
from src.preprocessing.expanded_flow import FlowStore,OUT,ROOT,V2,sequential
from src.preprocessing.optical_flow import Estimator,restore
from src.losses.flow_masks import reliable
from src.evaluation.temporal_metrics import flow_error


def mask(fields):
    return reliable(*(torch.from_numpy(a).permute(2,0,1)[None] for a in fields))[0,0].numpy()


def equivalence(model,stores):
    results=[]
    for split,sid in (("train","441"),("validation","641")):
        store=stores[split]
        folder=store.location(sid,1)[1].parent
        old=next(iter(sorted(folder.glob("*.npz"))))
        k=int(old.stem.split("_")[0])
        row=store.sources[sid]
        a,b=sequential(ROOT/row["source"],k,k+1)
        restored=[restore(f,*row["resolution"]) for f in model.compact_pair(a,b)]
        ref=store.read(sid,k)
        m,n=mask(restored),mask(ref)
        if split=="validation":
            folder=ROOT/"outputs/heatmaps/unisal/validation"/sid
            p,q=[np.load(folder/f"{j:04d}.npy") for j in (k,k+1)]
        else:
            p,q=[cv2.imread(str(ROOT/row["frames"][j-1]["density"]),0) for j in (k,k+1)]
        error=abs(flow_error(p,q,restored[1],m,np.zeros_like(m))-flow_error(p,q,ref[1],n,np.zeros_like(n)))
        diff=max(float(abs(x-y).max()) for x,y in zip(restored,ref))
        changed=int((m!=n).sum())
        if diff>1e-5 or changed or error>1e-12:
            raise ValueError(f"Compact equivalence failed: {diff}, {changed}, {error}")
        results.append(dict(source=sid,previous=k,max_abs=diff,mask_changes=changed,error_difference=error))
    return results


def generate(model,store,sid,start,end,pilot=False):
    row=store.sources[sid]
    t0=perf_counter(); inference=decode=io=0.
    created=reused=0
    stream=None
    previous=None
    last=None
    fractions=[]
    try:
        for k in range(start,end):
            t=perf_counter()
            dest,legacy,_=store.location(sid,k)
            if dest.is_file() or legacy.is_file():
                store.read(sid,k)
                reused+=1;io+=perf_counter()-t
                continue
            if shutil.disk_usage(ROOT).free<2_000_000:
                raise OSError("Insufficient free space for next flow pair")
            if last!=k:
                if stream is not None:
                    stream.close()
                stream=sequential(ROOT/row["source"],k,end)
                previous=next(stream)
            current=next(stream)
            decode+=perf_counter()-t
            t=perf_counter()
            fields=model.compact_pair(previous,current)
            inference+=perf_counter()-t
            t=perf_counter()
            store.publish(sid,k,fields)
            verified=store.read(sid,k)
            if pilot:
                fractions.append(float(mask(verified).mean()))
            io+=perf_counter()-t
            previous,last=current,k+1
            created+=1
            if created%100==0:
                print(sid,k,"/",end-1,flush=True)
    finally:
        if stream is not None:
            stream.close()
    return dict(source=sid,start=start,end=end,created=created,reused=reused,wall_s=perf_counter()-t0,
                inference_s=inference,decode_s=decode,io_verify_s=io,reliable=np.mean(fractions) if fractions else None,
                free_bytes=shutil.disk_usage(ROOT).free)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=["train","validation","both"],default="both")
    p.add_argument("--ids",nargs="+")
    p.add_argument("--start",type=int,default=1)
    p.add_argument("--end",type=int)
    args=p.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    model=Estimator()
    stores={key:FlowStore(key) for key in ("train","validation")}
    if not (OUT/"pilot.json").exists():
        eq=equivalence(model,stores)
        store=stores["train"]
        run=generate(model,store,"001",1,41,True)
        resumed=generate(model,store,"001",1,41)
        assert resumed["created"]==0 and resumed["reused"]==40
        size=sum(p.stat().st_size for p in (V2/"train/001").glob("*.npz"))
        pilot=dict(equivalence=eq,run=run,resume=resumed,bytes=size,model=model.meta)
        (OUT/"pilot.json").write_text(json.dumps(pilot,indent=2))
        print(pilot,flush=True)
    for split,store in stores.items():
        if args.split not in ("both",split):
            continue
        for sid,row in store.sources.items():
            if row["split"]!=split or (args.ids and sid not in args.ids):
                continue
            end=row["frame_count"] if args.end is None else args.end
            if not 1<=args.start<end<=row["frame_count"]:
                raise ValueError("Invalid range")
            record=generate(model,store,sid,args.start,end)
            print(record,flush=True)
            with (OUT/"generation.jsonl").open("a") as log:
                log.write(json.dumps(record)+"\n")


if __name__=="__main__":
    main()
