import numpy as np
from .saliency_metrics import binary,density


def flow_error(previous,current,backward_flow,valid,occluded,crosses_cut=False):
    prior,target = density(previous),density(current)
    flow = np.asarray(backward_flow)
    h,w = target.shape
    if prior.shape!=target.shape or flow.shape!=(h,w,2):
        raise ValueError("Unaligned flow or densities")
    mask = binary(valid,(h,w)) & ~binary(occluded,(h,w))
    y,x = np.indices((h,w))
    x,y = x+flow[:,:,0],y+flow[:,:,1]
    mask &= (x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)
    if crosses_cut or not mask.any():
        return None
    x,y = x[mask],y[mask]
    left,top = x.astype(int),y.astype(int)
    right,bottom = np.minimum(left+1,w-1),np.minimum(top+1,h-1)
    dx,dy = x-left,y-top
    warped = ((1-dy)*((1-dx)*prior[top,left]+dx*prior[top,right])
              +dy*((1-dx)*prior[bottom,left]+dx*prior[bottom,right]))
    return abs(warped-target[mask]).mean()



def temporal_correlation(previous, current, *, crosses_cut=False):
    """Unwarped adjacent-frame spatial Pearson correlation (prototype TCC v1)."""
    a, b = density(previous), density(current)
    if a.shape != b.shape:
        raise ValueError("TCC requires aligned native maps")
    if crosses_cut or a.min() == a.max() or b.min() == b.max():
        return None
    a = a - a.mean()
    b = b - b.mean()
    return float(np.clip((a*b).sum() / np.sqrt((a*a).sum() * (b*b).sum()), -1, 1))
