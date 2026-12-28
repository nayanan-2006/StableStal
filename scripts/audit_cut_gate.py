"""Cross-check complete paired caches, input alignment, and intervention timing."""
import json
from collections import Counter
import numpy as np

from src.preprocessing.dataset_manifest import ROOT
from src.reframing.saliency_crop import Predictions
from src.saliency.cut_aware_state import event_source


def main():
    cases=json.loads((ROOT/"data/processed/cut_dataset/manifest.json").read_text())["samples"]
    results=[]
    for s in cases:
        if s["split"]!="validation":
            continue
        sid,count=s["id"],s["count"]
        base=ROOT/"outputs/heatmaps"
        continuous=Predictions(base/"unisal/stitched_validation"/sid,sid,count,(360,640))
        maps,profiles={},{}
        for mode in ("oracle","detector","soft"):
            folder=base/"cut_gate"/mode/sid
            maps[mode]=Predictions(folder,sid,count,(360,640))
            profile=json.loads((folder/"profile_gate.json").read_text())
            events=event_source(s,mode)
            assert profile["events"]==events
            indices=Counter(r["index"] for r in profile["trace"])
            assert indices==Counter(range(1,count+1))
            for r in profile["trace"]:
                i=r["index"]
                p=i-5 if i>5 else None
                crossed=[k for k in events if p is not None and p<k<=i]
                assert r["previous"]==p and r["events"]==crossed and r["offset"]==(i-1)%5
                assert r["gate"]==((.5 if mode=="soft" else 1.) if crossed else 0.)
            profiles[mode]=profile
        equal_inputs=profiles["oracle"]["events"]==profiles["detector"]["events"]
        error={m:0. for m in maps}
        hard_diff=0.
        for i in range(1,count+1):
            variants={m:cache.read(i) for m,cache in maps.items()}
            control=continuous.read(i)
            for mode,p in variants.items():
                if not any(e<=i for e in profiles[mode]["events"]):
                    error[mode]=max(error[mode],float(abs(control-p).max()))
            hard_diff=max(hard_diff,float(abs(variants["oracle"]-variants["detector"]).max()))
        assert max(error.values())<=1e-7
        if equal_inputs:
            assert hard_diff<=1e-7
        results.append(dict(video=sid,equal_hard_events=equal_inputs,pre_event_max_abs=error,
                            hard_mode_max_abs=hard_diff,wall_s={m:p["wall_s"] for m,p in profiles.items()}))
    (ROOT/"outputs/metrics/cut_gate/audit.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
