from .trajectory_smoothing import EMA


class CutResetEMA(EMA):
    """Opt-in crop reset; never changes baseline EMA or neural state."""
    def step(self,desired,low,high,*,cut=False):
        if cut:
            self.value=None
        return self.update(desired,low,high)
