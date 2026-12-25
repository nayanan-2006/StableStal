"""Engineering-only shot tests: no research dataset or saliency annotations."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.reframing.video_writer import encode

CASES = {"continuous": [], "single": [25], "multiple": [25,49], "object": [],
         "brightness": [], "pan": [], "dissolve": []}


def generate(directory, name):
    path = directory / (name+".mp4")
    annotation = directory / (name+".json")
    if path.exists() or annotation.exists():
        raise FileExistsError(path)
    directory.mkdir(parents=True, exist_ok=True)
    cuts = CASES[name]
    texture = np.zeros((90,160,3),np.uint8)
    texture[:,:80] = (30,180,30)
    texture[:,80:] = (190,20,120)
    def frames():
        for k in range(1,73):
            gray = 30 if sum(c<=k for c in cuts)%2==0 else 235
            image = np.full_like(texture,gray)
            if name=="object":
                cv2.circle(image,(10+k,45),7,(0,150,245),-1)
            elif name=="brightness":
                image.fill(20+3*k)
            elif name=="pan":
                image = np.roll(texture, min(max(0,k-28)*20,80),axis=1)
            elif name=="dissolve":
                image = cv2.addWeighted(texture,1-min(max(k-24,0)/24,1),
                                        np.fliplr(texture),min(max(k-24,0)/24,1),0)
            yield image
    encode(frames(),path,(160,90),30)
    annotation.write_text(json.dumps(dict(engineering_fixture=name, internal_abrupt_cuts=cuts,
                              dissolve_interval=[25,48] if name=="dissolve" else None),indent=2))
    return path


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("outputs/videos/shot_fixtures"))
    args=p.parse_args()
    for name in CASES:
        generate(args.output,name)
