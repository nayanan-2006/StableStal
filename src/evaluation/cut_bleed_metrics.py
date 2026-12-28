"""Known-edit recovery; elapsed offsets start at zero."""
import numpy as np
from .saliency_metrics import density


def similarities(pred, old, current):
    p,o,g = map(density,(pred,old,current))
    if not p.shape == o.shape == g.shape:
        raise ValueError("Unaligned references")
    before,after = np.minimum(p,o).sum(),np.minimum(p,g).sum()
    return before,after,after-before


def crossings(delta, consecutive=1):
    values = np.asarray(delta)
    if values.ndim != 1 or not np.isfinite(values).all() or consecutive < 1:
        raise ValueError("Invalid recovery curve or run length")
    run = 0
    for t,v in enumerate(values):
        run = run+1 if v>0 else 0
        if run == consecutive:
            return t-consecutive+1
    return None


def recovery_summary(times):
    valid = [v for v in times if v is not None]
    return dict(observed=len(valid),censored=len(times)-len(valid),
                median_recovered=float(np.median(valid)) if valid else None,
                p90_recovered=float(np.percentile(valid,90)) if valid else None,
                fraction_by={str(h):sum(v<=h for v in valid)/len(times) for h in (5,15,30)})

