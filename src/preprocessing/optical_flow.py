"""Offline-only TorchVision RAFT Small; outputs native H,W,2 pixel displacements."""
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
import torchvision
from torch.nn import functional as F
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights


def restore(flow,width,height):
    h,w=flow.shape[:2]
    return cv2.resize(flow,(width,height),interpolation=cv2.INTER_LINEAR)*np.array([width/w,height/h],np.float32)


class Estimator:
    def __init__(self,width=320,height=180,device="cpu"):
        if min(width,height)<128:
            raise ValueError("Each estimation dimension must be >=128")
        self.size=(width,height)
        self.device=torch.device(device)
        weights=Raft_Small_Weights.C_T_V2
        self.model=raft_small(weights=weights).eval().to(device)
        self.transform=weights.transforms()
        path=Path(torch.hub.get_dir())/"checkpoints"/weights.url.split("/")[-1]
        self.meta=dict(torch=torch.__version__,torchvision=torchvision.__version__,weights=weights.url,
                       sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size,
                       size=[width,height],updates=12,recipe="rgb-area-replicate-bottom-right-v1")
        if not self.meta["sha256"].startswith("01064c6d"):
            raise ValueError("Unexpected RAFT checkpoint digest")

    @torch.inference_mode()
    def compact_pair(self,previous,current):
        if previous.shape!=current.shape or any(a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or not a.size for a in (previous,current)):
            raise ValueError("Expected matching nonempty uint8 RGB frames")

        iw,ih=self.size
        tensors=[torch.from_numpy(cv2.resize(a,self.size,interpolation=cv2.INTER_AREA)).permute(2,0,1)[None] for a in (previous,current)]
        a,b=[F.pad(x.to(self.device),(0,-iw%8,0,-ih%8),mode="replicate") for x in self.transform(*tensors)]
        result=[]
        for first,last in ((a,b),(b,a)):
            raw=self.model(first,last,num_flow_updates=12)[-1][0,:,:ih,:iw].permute(1,2,0).cpu().numpy()
            flow=np.ascontiguousarray(raw)
            if not np.isfinite(flow).all():
                raise ValueError("Nonfinite RAFT result")
            result.append(flow)
        return tuple(result)

    def pair(self,previous,current):
        h,w=previous.shape[:2]
        return tuple(restore(flow,w,h) for flow in self.compact_pair(previous,current))
