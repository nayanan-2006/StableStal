"""Short paired CPU benchmark. No disk IO inside timed inference, no training."""
import json
from itertools import islice
from time import perf_counter
import numpy as np
import torch

from scripts.run_cut_gate import frames
from src.saliency.stablesal_model import StableSal
from src.preprocessing.dataset_manifest import ROOT


def main():
    torch.set_num_threads(4)
    cases=json.loads((ROOT/"data/processed/cut_dataset/manifest.json").read_text())["samples"]
    s=next(s for s in cases if s["id"]=="train_01")
    inputs=[dict(f,index=i) for i,f in enumerate(islice(frames(s),80,100),1)]
    model=StableSal()
    modes=("official","continuous","oracle","soft","learned")
    def run(mode):
        outputs=model.base.predict_video(inputs) if mode=="official" else model.predict(inputs,[11],mode)
        for _,p in outputs:
            if p.shape!=(360,640):
                raise ValueError("Unexpected native resolution")
    run("official")
    samples={m:[] for m in modes}
    for repeat in range(3):
        for mode in modes[repeat:]+modes[:repeat]:
            start=perf_counter()
            run(mode)
            samples[mode].append((perf_counter()-start)*1000/len(inputs))
    medians={m:float(np.median(v)) for m,v in samples.items()}
    result=dict(frames=len(inputs),clip="train_01:81-100",threads=4,ms_per_frame=samples,median_ms=medians,
                overhead_ms={m:v-medians["official"] for m,v in medians.items()})
    (ROOT/"outputs/metrics/cut_gate/overhead.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    main()
