"""Build the controlled Phase 8 development corpus in a fresh directory."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.cut_detection.shot_detector import detect
from src.preprocessing.dataset_manifest import ROOT, MANIFEST
from src.preprocessing.cut_dataset import (index_sources, windows, plan, mapped_frames, build_video,
                                            variants, density, centroid)
from src.preprocessing.video_reader import probe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT/"data/processed/cut_dataset")
    args = p.parse_args()
    dest = args.output.resolve()
    dest.relative_to(ROOT)
    dest.mkdir(parents=True,exist_ok=False)
    sources = index_sources(json.loads(MANIFEST.read_text()))
    candidates = {}
    for sid,row in sources.items():
        info = probe(ROOT/row["source"])
        if info.fps!=30 or [info.width,info.height]!=[640,360]:
            raise ValueError(f"Incompatible source: {sid}")
        cuts=set()
        for f in (ROOT/f"outputs/metrics/shot_detection/{sid}").glob("*/boundaries.json"):
            cuts.update(json.loads(f.read_text())["cuts"])
        candidates[sid]=windows(row,cuts,ROOT)
    samples=[]
    for split,count in (("train",20),("validation",10)):
        ids=[sid for sid,row in sources.items() if row["split"]==split]
        for i,(segments,tier) in enumerate(plan(ids,candidates,count),1):
            name=f"{split}_{i:02d}"
            frames=mapped_frames(sources,segments,split)
            for f in frames:
                if not all((ROOT/f[key]).is_file() for key in ("density","fixation")):
                    raise ValueError(f"Missing annotations: {f}")
            path=dest/"videos"/f"{name}.avi"
            build_video(path,ROOT,sources,segments,frames)
            pre,post=[np.mean([density(ROOT/f["density"]) for f in group],axis=0)
                      for group in (frames[85:90],frames[90:95])]
            delta=centroid(post)-centroid(pre)
            events={}
            for method in ("content","adaptive"):
                hits=detect(path,name,method,expected_count=180).summary["cuts"]
                events[method]=dict(candidates=hits,exact=91 in hits,
                                    within_two=any(abs(k-91)<=2 for k in hits),
                                    other=[k for k in hits if abs(k-91)>2])
            sample=dict(id=name,split=split,segments=segments,relative_shift_tier=tier,
                        path=path.relative_to(ROOT).as_posix(),resolution=[640,360],fps=30,count=180,
                        inserted_cut=91,frames=frames,dx_px=float(delta[0]),distance_px=float(np.linalg.norm(delta)),
                        similarity=float(np.minimum(pre,post).sum()),detectors=events,
                        simulated_events=variants(91,180,42+i+(100 if split=="validation" else 0)),
                        status="verified")
            samples.append(sample)
            print(name,segments,events,flush=True)
    manifest=dict(seed=42, selection="Balanced distinct source pairs, relative low/middle/high centroid separation",
                  limitations="Only inserted boundaries known; development validation, no verified internal negatives.",
                  samples=samples)
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
