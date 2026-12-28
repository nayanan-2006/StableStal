import cv2
import numpy as np
from .saliency_metrics import binary


def contour(mask):
    m = mask.astype(np.uint8)
    interior = cv2.erode(m,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return (m-interior).astype(bool)


def boundary_scores(pred,reference,tolerance=2.,threshold=0.5):
    p = np.asarray(pred)
    if p.ndim!=2 or not p.size or not np.isfinite(p).all() or p.min()<0 or not 0<threshold<=1 or not np.isfinite(tolerance) or tolerance<0:
        raise ValueError("Invalid boundary inputs")
    if not p.any():
        return None,None,None
    a = contour((p>0) & (p>=threshold*p.max()))
    b = contour(binary(reference,p.shape))

    def fraction(src,dst):
        if not src.any():
            return np.nan
        if not dst.any():
            return 0.
        distances = cv2.distanceTransform((~dst).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        return (distances[src]<=tolerance).mean()

    precision,recall = fraction(a,b),fraction(b,a)
    f1 = np.nan if not (a.any() or b.any()) else 0.
    if precision>0 and recall>0:
        f1 = 2*precision*recall/(precision+recall)
    return precision,recall,f1

