import numpy as np
from .saliency_metrics import binary,density


def region(a,box):
    x,y,r,b = box
    if not (0<=x<r<=a.shape[1] and 0<=y<b<=a.shape[0]):
        raise ValueError("Invalid crop bounds")
    return a[y:b,x:r]


def retained(m,box):
    return float(region(density(m),box).sum())


def subject_in_crop(mask,box):
    m = binary(mask,np.asarray(mask).shape)
    if m.ndim!=2:
        raise ValueError("A nonempty independent subject mask is required")
    if not m.any():
        return None
    return region(m,box).sum()/m.sum() >= 0.95


def motion(centres,shots):
    x = np.asarray(centres,dtype=float)
    s = np.asarray(shots)
    if x.ndim!=1 or x.shape!=s.shape or not np.isfinite(x).all():
        raise ValueError("Invalid trajectory")
    d,j = abs(np.diff(x)),abs(np.diff(x,n=2))
    within = j[(s[:-2]==s[1:-1]) & (s[1:-1]==s[2:])]
    return dict(displacement=d.mean() if d.size else np.nan,max_displacement=d.max() if d.size else np.nan,
                jitter=j.mean() if j.size else np.nan,within_jitter=within.mean() if within.size else np.nan)


def trajectory(rows,shots):
    return dict(pred_mass=np.mean([r["pred_mass"] for r in rows]),
                gt_mass=np.mean([r["gt_mass"] for r in rows]),
                **motion([r["actual_center"] for r in rows],shots))
