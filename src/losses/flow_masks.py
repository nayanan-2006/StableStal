"""Fixed forward/backward consistency surrogate, not ground-truth occlusion."""
import torch
from .flow_warp import warp


@torch.no_grad()
def reliable(forward,backward,cut=False):
    if forward.shape!=backward.shape:
        raise ValueError("Flow dimensions differ")
    finite=torch.isfinite(forward).all(dim=1,keepdim=True)
    sampled,bounds=warp(torch.where(finite,forward,0.),backward)
    # Exclude any materially weighted invalid forward neighbour.
    invalid,_=warp((~finite).to(forward),backward)
    residual=(sampled+backward).square().sum(1,keepdim=True)
    magnitude=(sampled.square()+backward.square()).sum(1,keepdim=True)
    mask=bounds & (invalid==0) & (residual<=.01*magnitude+.5)
    flags=torch.as_tensor(cut,dtype=torch.bool,device=mask.device).reshape(-1,1,1,1)
    if flags.shape[0] not in (1,mask.shape[0]):
        raise ValueError("Expected one cut flag per pair")
    return mask & ~flags
