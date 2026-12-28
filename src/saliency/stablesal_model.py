"""Adapter for a private, frozen UNISAL instance. No hooks persist between calls."""
from itertools import islice
import cv2
import numpy as np
import torch

from .unisal_baseline import Baseline,CHECKSUM
from .cut_aware_state import interval,suppress
from .cut_gate import CutGate


class StableSal:
    def __init__(self):
        self.base=Baseline()
        self.base.model.requires_grad_(False)
        if self.base.modulo!=5 or self.base.model.rnn.num_layers!=1:
            raise ValueError("Incompatible recurrent architecture")
        self.gate=CutGate()

    def save(self,path):
        torch.save(dict(base=CHECKSUM,version=1,gate=self.gate.state_dict()),path)

    def load(self,path):
        data=torch.load(path,weights_only=True,map_location="cpu")
        if data["base"]!=CHECKSUM or data["version"]!=1:
            raise ValueError("Incompatible gate checkpoint")
        self.gate.load_state_dict(data["gate"])

    def group(self,frames,state,previous,events,changes,mode,trace):
        """Differentiable operation on one offset; call with detached state for TBPTT."""
        if mode not in ("continuous","oracle","detector","soft","learned"):
            raise ValueError("Unknown gate mode")
        seq=iter(frames)
        def before(cell,args):
            nonlocal previous
            x,h=args
            i=next(seq)["index"]
            hits=interval(events,previous,i)
            strength=0.
            if previous is not None and mode=="learned":
                peak=max((changes.get(k,0.) for k in range(previous+1,i+1)),default=0.)
                strength=self.gate(x.new_tensor([float(bool(hits)),peak]))
            elif hits and mode!="continuous":
                strength=.5 if mode=="soft" else 1.
            if trace is not None:
                trace.append(dict(index=i,offset=(i-1)%5,previous=previous,events=list(hits),
                                  gate=float(torch.as_tensor(strength).detach()),shape=list(h.shape) if h is not None else None))
            previous=i
            return (x,suppress(h,strength)) if torch.is_tensor(strength) or strength else args

        inputs=torch.stack([self.base.preprocess(f["rgb"]) for f in frames])[None]
        inputs=inputs.to(next(self.base.model.parameters()).device)
        hook=self.base.model.rnn.cell_list[0].register_forward_pre_hook(before)
        try:
            return self.base.model(inputs,h0=state,return_hidden=True,source="DHF1K",
                                   static=False,target_size=frames[0]["rgb"].shape[:2])
        finally:
            hook.remove()

    def predict(self,samples,events,mode,trace=None,chunk=6):
        if chunk<1 or any(e<2 for e in events):
            raise ValueError("Invalid chunk or event index")
        events=tuple(sorted(set(events)))
        states=[[None] for _ in range(5)]
        last=[None]*5
        iterator=iter(samples)
        prev_image=None
        changes={}
        idx=0
        source=None
        shape=None
        while block:=list(islice(iterator,chunk*5)):
            with torch.inference_mode():
                for f in block:
                    idx+=1
                    if f["index"]!=idx or (source is not None and f["source_id"]!=source):
                        raise ValueError("Expected complete ordered video")
                    source=f["source_id"]
                    if shape is not None and f["rgb"].shape!=shape:
                        raise ValueError("Changing frame dimensions")
                    shape=f["rgb"].shape
                    if mode=="learned":
                        thumb=cv2.resize(f["rgb"],(32,18),interpolation=cv2.INTER_AREA).astype(np.float32)
                        changes[idx]=float(abs(thumb-prev_image).mean()/255) if prev_image is not None else 0.
                        prev_image=thumb
                ordered=[None]*len(block)
                for offset in range(min(5,len(block))):
                    group=block[offset::5]
                    logp,states[offset]=self.group(group,states[offset],last[offset],events,changes,mode,trace)
                    last[offset]=group[-1]["index"]
                    p=logp[0,:,0].exp().numpy()
                    ordered[offset::5]=(p/p.sum(axis=(1,2),keepdims=True,dtype=np.float64)).astype(np.float32)
                changes={k:v for k,v in changes.items() if k>idx-5}
            yield from zip(block,ordered,strict=True)

