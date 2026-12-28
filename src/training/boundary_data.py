"""Resolve canonical packed labels; no teacher, propagation, or validation targets."""
from pathlib import Path
import cv2
import numpy as np
import torch
from src.preprocessing.dataset_manifest import official_split
from src.preprocessing.sam2_masks import CONFIG,POLICY,SHA,fingerprint,retrieve


class BoundaryTargets:
    def __init__(self,sources,edits,root=Path("data/cache/sam_masks")/POLICY):
        self.sources,self.edits,self.root=sources,edits,root
        self.hashes={}

    def batch(self,sid,indices,size=None,device="cpu"):
        row=(self.edits if sid in self.edits else self.sources)[sid]
        if row["split"]!="train":
            raise ValueError("training split required")
        w,h=row["resolution"]
        ow,oh=size or (w,h)
        masks,flags,keys=[],[],[]
        for i in indices:
            if not 1<=i<=len(row["frames"]): raise ValueError("invalid frame index")
            f=row["frames"][i-1]
            src,j=(f["source"],f["source_index"]) if sid in self.edits else (sid,i)
            source=self.sources[src]
            if official_split(int(src))!="train" or source["split"]!="train" or source["resolution"]!=[w,h]:
                raise ValueError("invalid source mapping")
            if not 1<=j<=len(source["frames"]): raise ValueError("invalid canonical index")
            orig=source["frames"][j-1]
            if f["index"]!=i or orig["index"]!=j or f["density"]!=orig["density"]:
                raise ValueError("annotation mismatch")
            if src not in self.hashes: self.hashes[src]=fingerprint(source["source"])
            ident=dict(source=src,index=j,split="train",shape=[h,w],config=CONFIG,policy=POLICY,
                       checkpoint=SHA,context="independent-image",schema=1,video_sha=self.hashes[src],
                       density_sha=fingerprint(orig["density"]))
            m,_=retrieve(self.root/"train"/src/f"{j:06}.npz",ident)
            keys.append((src,j))
            flags.append(m is not None)
            if m is not None:
                if size: m=cv2.resize(m.astype("uint8"),(ow,oh),interpolation=cv2.INTER_NEAREST).astype(bool)
                masks.append(m)
        compact=np.stack(masks) if masks else np.empty((0,oh,ow),bool)
        return torch.from_numpy(compact[:,None]).to(device),torch.tensor(flags,dtype=torch.bool,device=device),keys
