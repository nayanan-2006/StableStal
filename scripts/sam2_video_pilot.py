"""Bounded oracle-cut feasibility: separate SAM state for each side, never a training cache."""
import json
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil
import torch
from sam2.build_sam import build_sam2_video_predictor

from scripts.sam2_pilot import METRICS, PLOTS
from src.preprocessing.sam2_masks import CONFIG, SHA, WEIGHT, fingerprint, prompt


def segments(frames):
    from itertools import groupby
    return [list(g) for _,g in groupby(frames,key=lambda f:(f["source"],f["shot"]))]


def main():
    torch.set_num_threads(4)
    if fingerprint(WEIGHT)!=SHA:
        raise ValueError("unverified weights")
    sample=next(e for e in json.loads(Path("data/processed/cut_dataset/manifest.json").read_text())["samples"]
                if e["id"]=="train_01" and e["split"]=="train")
    start=perf_counter()
    model=build_sam2_video_predictor(CONFIG,str(WEIGHT),device="cpu",apply_postprocessing=False).eval()
    report=dict(load_s=perf_counter()-start,segments=[])
    cap=cv2.VideoCapture(sample["path"])
    try:
        for group in segments(sample["frames"][87:93]):
            images=[]
            with tempfile.TemporaryDirectory() as tmp:
                for f in group:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,f["index"]-1)
                    ok,bgr=cap.read()
                    if not ok or not cv2.imwrite(str(Path(tmp)/f'{f["index"]:05}.jpg'),bgr):
                        raise IOError(f)
                    images.append(bgr)
                d,xy,reason=prompt(cv2.imread(group[0]["density"],0))
                row=dict(indices=[f["index"] for f in group],source=group[0]["source"],
                         anchor_xy=xy,anchor_rejection=reason)
                report["segments"].append(row)
                # Probe propagation even for ambiguous anchors, never publish these as targets.
                with torch.inference_mode():
                    tick=perf_counter()
                    state=model.init_state(video_path=tmp,offload_video_to_cpu=True,offload_state_to_cpu=True)
                    model.add_new_points_or_box(state,0,1,points=[xy],labels=[1])
                    row["init_prompt_s"]=perf_counter()-tick
                    tick=perf_counter()
                    areas=[]
                    overlaps=[]
                    last=None
                    for i,_,logits in model.propagate_in_video(state):
                        mask=logits[0,0].float().cpu().numpy()>0
                        areas.append(int(mask.sum()))
                        if last is not None:
                            union=(last|mask).sum()
                            overlaps.append(float((last&mask).sum()/union) if union else None)
                        last=mask
                        contours=cv2.findContours(mask.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
                        cv2.drawContours(images[i],contours,-1,(0,255,0),2)
                        cv2.putText(images[i],f'train_01 {group[i]["index"]}: source {group[i]["source"]} SAM propagation',
                                    (5,20),0,.55,(0,255,255),2)
                    row.update(propagate_overlay_s=perf_counter()-tick,area_pixels=areas,adjacent_iou=overlaps)
                    model.reset_state(state)
                    del state
                PLOTS.mkdir(parents=True,exist_ok=True)
                if not cv2.imwrite(str(PLOTS/f'propagation_{group[0]["index"]}.jpg'),np.hstack(images)):
                    raise IOError("panel write")
    finally:
        cap.release()
    report.update(wall_s=perf_counter()-start,peak_bytes=psutil.Process().memory_info().peak_wset)
    METRICS.mkdir(parents=True,exist_ok=True)
    (METRICS/"video_pilot.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=="__main__":
    main()
