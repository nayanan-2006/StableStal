import torch
from .flow_warp import warp


def unit(m):
    if m.ndim!=4 or m.shape[1]!=1 or not m.is_floating_point() or not torch.isfinite(m).all() or (m<0).any():
        raise ValueError("Expected finite nonnegative B1HW predictions")
    mass=m.sum((-1,-2),keepdim=True)
    if (mass<=0).any():
        raise ValueError("Missing density mass")
    return m/mass


def consistency(previous,current,backward,mask):
    """Mean of valid pair MAEs. All-empty batch gives graph-connected zero and count zero."""
    if previous.shape!=current.shape or mask.shape!=current.shape or mask.dtype!=torch.bool:
        raise ValueError("Unaligned predictions or reliability mask")
    warped,bounds=warp(unit(previous),backward)
    eligible=mask.detach() & bounds
    counts=eligible.flatten(1).sum(1)
    errors=(unit(current)-warped).abs()
    per_pair=(errors*eligible).flatten(1).sum(1)/counts.clamp_min(1)
    valid=counts>0
    return per_pair.sum()/valid.sum().clamp_min(1),counts
