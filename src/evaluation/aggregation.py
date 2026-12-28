import numpy as np


def aggregate(frame,columns):
    per_video = frame.groupby("id")[columns].mean()
    counts = frame.groupby("id")[columns].count()
    return dict(macro=per_video.mean().to_dict(),frame_weighted=frame[columns].mean().to_dict(),
                valid=counts.sum().to_dict(),invalid=(len(frame)-counts.sum()).to_dict()),per_video,counts


def bootstrap_unit_means(values,*,seed=42,draws=1000):
    """Resample supplied independent units; not a frame bootstrap."""
    x = np.asarray(values,dtype=float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or draws<1:
        raise ValueError("Invalid sampling units")
    return np.random.default_rng(seed).choice(x,(draws,len(x)),replace=True).mean(axis=1)

def summarize(rows,columns):
    result = {}
    for key in columns:
        values = [r[key] for r in rows if r[key] is not None and np.isfinite(r[key])]
        result[key] = dict(mean=float(np.mean(values)) if values else None,
                           valid=len(values),excluded=len(rows)-len(values))
    return result


def bootstrap(values,seed=42,draws=1000):
    return np.percentile(bootstrap_unit_means(values,seed=seed,draws=draws),[2.5,97.5]).tolist()
