"""Native-resolution metrics; NaN denotes undefined, never a perfect fallback."""
import numpy as np


def density(array):
    a = np.asarray(array, dtype=np.float64)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Expected a finite nonnegative 2D map")
    mass = a.sum()
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Density has no finite positive mass")
    return a / mass


def binary(array, shape):
    a = np.asarray(array)
    if a.shape != shape or not np.isin(a, [0, 1, 255]).all():
        raise ValueError("Expected aligned binary mask")
    return a != 0


def auc_judd(p, fix):
    fix = binary(fix,p.shape)
    positives = p[fix]
    negatives = p.size - positives.size
    if not positives.size or not negatives:
        return np.nan
    levels, counts = np.unique(positives,return_counts=True)
    # Bucket all scores once; ties enter together at their fixation threshold.
    bins = np.searchsorted(levels,p.ravel(),side="right")
    total = np.bincount(bins,minlength=len(levels)+1)[1:][::-1].cumsum()
    hits = counts[::-1].cumsum()
    fp = np.r_[0., (total-hits)/negatives, 1.]
    tp = np.r_[0., hits/positives.size, 1.]
    return float(((tp[1:]+tp[:-1])*np.diff(fp)).sum()/2)


def accuracy(pred,gt,fix):
    p,g = density(pred),density(gt)
    if p.shape != g.shape:
        raise ValueError("Prediction and annotation dimensions differ")
    mask = binary(fix,p.shape)
    pc,gc = p-p.mean(),g-g.mean()
    ps,gs = p.std(),g.std()
    varies = p.max() != p.min()
    cc = (pc*gc).mean()/(ps*gs) if varies and g.max()!=g.min() else np.nan
    nss = pc[mask].mean()/ps if varies and mask.any() else np.nan
    scores = dict(CC=cc,NSS=nss,SIM=np.minimum(p,g).sum(),AUC_Judd=auc_judd(p,mask))
    return {key:float(value) if np.isfinite(value) else None for key,value in scores.items()}

