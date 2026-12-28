"""Evaluate one development population using aligned native numerical maps."""
import argparse
import json
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd

from src.preprocessing.dataset_manifest import ROOT, MANIFEST
from src.reframing.saliency_crop import Predictions, select_crop
from src.reframing.center_crop import crop_box
from src.reframing.trajectory_smoothing import EMA
from src.evaluation.saliency_metrics import accuracy,density as unit
from src.evaluation.cut_bleed_metrics import crossings,recovery_summary
from src.evaluation.reframing_metrics import trajectory
from src.evaluation.aggregation import summarize

METRICS = ("CC","NSS","SIM","AUC_Judd")


def annotation(record,key):
    image = cv2.imread(str(ROOT/record[key]),cv2.IMREAD_UNCHANGED)
    if image is None or image.shape!=(360,640):
        raise ValueError(f"Bad annotation: {record[key]}")
    return image


def aligned_records(records,count):
    if len(records)!=count or any(f["index"]!=i for i,f in enumerate(records,1)):
        raise ValueError("Missing or unordered annotation indices")
    return records


def evaluate(population):
    stitched = population=="stitched_validation"
    manifest = json.loads((ROOT/"data/processed/cut_dataset/manifest.json").read_text())["samples"] if stitched else json.loads(MANIFEST.read_text())
    out = ROOT/"outputs/metrics/baseline"/population
    out.mkdir(parents=True,exist_ok=True)
    frames, crops, recoveries, videos, motions = [],[],[],{},[]
    for s in manifest:
        if s["split"]!="validation":
            continue
        sid,count = (s["id"],s["count"]) if stitched else (s["source_id"],s["frame_count"])
        records = aligned_records(s["frames"],count)
        cache = Predictions(ROOT/"outputs/heatmaps/unisal"/("stitched_validation" if stitched else "validation")/sid,sid,count,(360,640))
        previous, ema = None,EMA(.3)
        delta, tracks, video_rows = [],defaultdict(list),[]
        if stitched:
            if s["inserted_cut"]!=91 or count!=180:
                raise ValueError("Unexpected edit protocol")
            old = np.mean([unit(annotation(f,"density")) for f in records[85:90]],axis=0)
        for f in records:
            i = f["index"]
            p,g = cache.read(i),annotation(f,"density")
            scores = accuracy(p,g,annotation(f,"fixation"))
            row = dict(video=sid,index=i,source=f.get("source",sid),source_index=f.get("source_index",i),**scores)
            frames.append(row)
            video_rows.append(row)
            if not stitched:
                continue
            if i>=91:
                row["old_sim"] = float(np.minimum(unit(p),old).sum())
                row["delta"] = scores["SIM"]-row["old_sim"]
                delta.append(row["delta"])
            box,previous,_ = select_crop(p,(640,360),previous)
            half=(box[2]-box[0])/2
            center=ema.update(previous,half,640-half)
            boxes=dict(fixed=crop_box(640,360),raw=box,ema=crop_box(640,360,center=(center,180)))
            for method,(left,top,right,bottom) in boxes.items():
                x=(left+right)/2
                r=dict(video=sid,index=i,method=method,left=left,right=right,actual_center=x,
                       normalized_center=x/640,pred_mass=float(p[top:bottom,left:right].sum(dtype=float)),
                       gt_mass=float(g[top:bottom,left:right].sum()/g.sum()))
                tracks[method].append(r)
                crops.append(r)
        videos[sid]=summarize(video_rows,METRICS)
        if stitched:
            e=dict(video=sid,reference_overlap=s["similarity"],weak_reference=s["similarity"]>=.5)
            for label,run in (("first",1),("sustained",5)):
                value=crossings(delta,run)
                e[label]=value
                e[label+"_ms"]=None if value is None else value*1000/30
                e[label+"_censored"]=value is None
            recoveries.append(e)
            for method,rows in tracks.items():
                motions.append(dict(video=sid,method=method,**trajectory(rows,[f["shot"] for f in records])))
        print("Evaluated",sid,count,flush=True)
    macro=summarize([{k:v[k]["mean"] for k in METRICS} for v in videos.values()],METRICS)
    summary=dict(protocol="v1",population=population,frames=len(frames),per_video=videos,
                 macro=macro,frame_weighted=summarize(frames,METRICS))
    pd.DataFrame(frames).to_csv(out/"frames.csv",index=False)
    if stitched:
        summary["recovery"]={k:recovery_summary([r[k] for r in recoveries]) for k in ("first","sustained")}
        summary["per_edit"]=recoveries
        summary["reframing_macro"]=pd.DataFrame(motions).groupby("method").mean(numeric_only=True).to_dict("index")
        pd.DataFrame(crops).to_csv(out/"trajectories.csv",index=False)
        pd.DataFrame(motions).to_csv(out/"reframing.csv",index=False)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("population",choices=["original_validation","stitched_validation"])
    evaluate(parser.parse_args().population)

