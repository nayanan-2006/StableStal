"""Official DAVIS prompted object cross-check. Atomic resume units are objects."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import psutil
import torch
from PIL import Image

from src.preprocessing.sam2_masks import WEIGHT,CONFIG,SHA,fingerprint
from sam2.build_sam import build_sam2_video_predictor

sys.path.insert(0,str(Path("models/checkpoints/davis_eval").resolve()))
from davis2017.metrics import db_eval_iou, db_eval_boundary

ARCHIVE=Path("data/raw/DAVIS/trainval.zip")
OUT=Path("outputs/metrics/boundary_loss/davis")


def extract():
    if ARCHIVE.stat().st_size!=832766765:
        raise ValueError("incomplete official TrainVal archive")
    root=ARCHIVE.parent/"subset"
    with ZipFile(ARCHIVE) as archive:
        split="DAVIS/ImageSets/2017/val.txt"
        seqs=sorted(archive.read(split).decode().split())[:3]
        if not (root/".crc-complete").is_file():
            damaged=archive.testzip()
            if damaged: raise ValueError(f"CRC failed: {damaged}")
            with tempfile.TemporaryDirectory(dir=ARCHIVE.parent) as tmp:
                prefixes=tuple(f"DAVIS/{kind}/480p/{seq}/" for seq in seqs for kind in ("JPEGImages","Annotations"))
                for info in archive.infolist():
                    if info.filename==split or info.filename.startswith(prefixes):
                        archive.extract(info,tmp)
                shutil.copytree(Path(tmp)/"DAVIS",root,dirs_exist_ok=True)
                (root/".crc-complete").write_text("Archive CRC checked; three validation sequences extracted.")
    return root,seqs


def run(pilot,device):
    start=perf_counter()
    root,seqs=extract()
    torch.set_num_threads(4)
    if fingerprint(WEIGHT)!=SHA: raise ValueError("checkpoint mismatch")
    model=None
    folder=OUT/("pilot" if pilot else "full")/device
    folder.mkdir(parents=True,exist_ok=True)
    video_scores=[]
    for seq in seqs[:1] if pilot else seqs:
        images=sorted((root/"JPEGImages/480p"/seq).glob("*.jpg"))
        if pilot: images=images[:2]
        masks=[root/"Annotations/480p"/seq/(p.stem+".png") for p in images]
        initial=np.asarray(Image.open(masks[0]))
        ids=sorted(set(np.unique(initial).tolist())-{0,255})
        content=hashlib.sha256("".join(fingerprint(p) for p in images+masks).encode()).hexdigest()
        scores=[]
        for obj in ids:
            dest=folder/f"{seq}_{obj}.json"
            identity=dict(seq=seq,obj=obj,sha=SHA,config=CONFIG,content=content,device=device,
                          frames=[p.stem for p in images[1:]],protocol="first-box-independent-object-v1")
            if dest.exists():
                record=json.loads(dest.read_text())
                payload=record["result"]
                mask_path=dest.with_suffix(".npz")
                if not mask_path.exists() or fingerprint(mask_path)!=payload["mask_sha"]:
                    raise ValueError(f"missing or corrupt prediction bundle {mask_path}")
                if (record["digest"]!=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
                    or payload["identity"]!=identity or [r["frame"] for r in payload["scores"]]!=identity["frames"]):
                    raise ValueError(f"invalid completed object {dest}")
            else:
                if model is None:
                    model=build_sam2_video_predictor(CONFIG,str(WEIGHT),device=device,apply_postprocessing=False).eval()
                tick=perf_counter()
                yy,xx=np.where(initial==obj)
                box=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
                records=[]
                packed=[]
                with tempfile.TemporaryDirectory() as tmp,torch.inference_mode():
                    for p in images: shutil.copyfile(p,Path(tmp)/p.name)
                    state=model.init_state(video_path=tmp,offload_video_to_cpu=True,offload_state_to_cpu=True)
                    model.add_new_points_or_box(state,0,obj,box=box)
                    for i,ids_out,logits in model.propagate_in_video(state):
                        if i==0: continue
                        if list(ids_out)!=[obj] or i!=len(records)+1: raise ValueError("prediction misalignment")
                        m=logits[0,0].cpu().numpy()>0
                        gt=np.asarray(Image.open(masks[i]))
                        valid=gt!=255
                        packed.append(np.packbits(m))
                        if pilot:
                            panel=cv2.imread(str(images[i]))
                            for binary,color in [(gt==obj,(255,255,0)),(m,(0,255,0))]:
                                contours=cv2.findContours(binary.astype("uint8"),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
                                cv2.drawContours(panel,contours,-1,color,2)
                            plots=Path("outputs/plots/boundary_loss/davis")
                            plots.mkdir(parents=True,exist_ok=True)
                            if not cv2.imwrite(str(plots/f"{seq}_{obj}_{i}.jpg"),panel): raise IOError("panel")
                        records.append(dict(frame=images[i].stem,absent=not bool((gt==obj).any()),
                            J=float(db_eval_iou(gt==obj,m,~valid)),F=float(db_eval_boundary(gt==obj,m,~valid))))
                    model.reset_state(state)
                    del state
                if len(records)!=len(images)-1: raise ValueError("missing prediction")
                bundle=dest.with_suffix(".npz")
                with bundle.with_suffix(".partial").open("wb") as stream:
                    np.savez_compressed(stream,shape=initial.shape,bits=np.stack(packed))
                bundle.with_suffix(".partial").replace(bundle)
                payload=dict(identity=identity,scores=records,box=box,seconds=perf_counter()-tick,mask_sha=fingerprint(bundle))
                digest=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
                tmp=dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(result=payload,digest=digest),allow_nan=False))
                tmp.replace(dest)
            scores.append([np.mean([r[k] for r in payload["scores"]]) for k in ("J","F")])
            print(seq,obj,scores[-1],flush=True)
        video_scores.append(dict(seq=seq,objects=ids,object_JF=scores,macro_JF=np.mean(scores,axis=0).tolist()))
    summary=dict(videos=video_scores,macro_JF=np.mean([v["macro_JF"] for v in video_scores],axis=0).tolist(),
                 wall_s=perf_counter()-start,peak_bytes=getattr(psutil.Process().memory_info(),"peak_wset",None),
                 result_bytes=sum(p.stat().st_size for p in folder.iterdir() if p.name!="summary.json"))
    (folder/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=["pilot","full"],required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    run(args.scope=="pilot",args.device)
