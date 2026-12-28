"""Uniform eligible-frame edge objective; inputs are normalized log densities."""
import math
import torch
import torch.nn.functional as F


def dilate(x,r):
    return F.max_pool2d(x,2*r+1,1,r)


def edge(x):
    return dilate(x,1)+dilate(-x,1)


def boundary_loss(logp, targets, eligible, radius=2):
    if not logp.is_floating_point() or logp.ndim!=4 or logp.shape[1]!=1 or not torch.isfinite(logp).all():
        raise ValueError("expected finite N1HW log densities")
    if eligible.dtype!=torch.bool or eligible.shape!=(len(logp),) or radius<0 or not isinstance(radius,int):
        raise ValueError("invalid eligibility or tolerance")
    if logp.dtype in (torch.float16,torch.bfloat16):
        logp=logp.float()
    x=logp[eligible]
    if targets.shape!=(len(x),1,*logp.shape[-2:]) or targets.dtype!=torch.bool:
        raise ValueError("expected compact binary targets for eligible frames")
    if not len(x):
        return logp.sum()*0
    c=edge(targets.to(x))
    if (c.sum((1,2,3))==0).any():
        raise ValueError("accepted mask must have a boundary")
    x=x-x.logsumexp((-2,-1),keepdim=True)
    e=edge((x+math.log(x.shape[-2]*x.shape[-1])).sigmoid())
    axes=(1,2,3)
    precision=(e*dilate(c,radius)).sum(axes)/(e.sum(axes)+1e-8)
    recall=(c*dilate(e,radius)).sum(axes)/c.sum(axes)
    return (1-2*precision*recall/(precision+recall+1e-8)).mean()


def objective(kl,temporal,boundary,*,saliency_weight=1.,temporal_weight=.01,boundary_weight=.01):
    return saliency_weight*kl+temporal_weight*temporal+boundary_weight*boundary
