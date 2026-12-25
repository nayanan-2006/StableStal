import math
import numpy as np


class EMA:
    def __init__(self, alpha=0.3, max_move=None):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if max_move is not None and (not math.isfinite(max_move) or max_move < 0):
            raise ValueError("max movement must be finite and nonnegative")
        self.alpha, self.max_move, self.value = alpha, max_move, None

    def update(self, desired, low, high):
        target = float(np.clip(desired, low, high))
        if self.value is not None:
            delta = self.alpha * (target-self.value)
            if self.max_move is not None:
                delta = np.clip(delta, -self.max_move, self.max_move)
            target = self.value + delta
        self.value = float(np.clip(target, low, high))
        return self.value


def diagnostics(rows):
    if not rows:
        raise ValueError("No crop trajectory")
    centers = np.array([r["actual_center"] for r in rows])
    speed = np.abs(np.diff(centers))
    jitter = np.abs(np.diff(centers, n=2))
    gt = [r["gt_mass"] for r in rows if r["gt_mass"] is not None]
    return dict(pred_mass=np.mean([r["pred_mass"] for r in rows]),
                gt_mass=np.mean(gt) if gt else None,
                displacement=float(speed.mean()) if speed.size else 0.,
                jitter=float(jitter.mean()) if jitter.size else 0.,
                max_displacement=float(speed.max()) if speed.size else 0.)
