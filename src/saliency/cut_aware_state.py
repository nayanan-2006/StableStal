"""One-based events, with no synthetic initial cut."""
from bisect import bisect_right


def interval(events,previous,current):
    if previous is None:
        return ()
    if current <= previous:
        raise ValueError("Non-increasing sample indices")
    return events[bisect_right(events,previous):bisect_right(events,current)]


def event_source(sample,mode):
    if mode=="detector":
        return sample["detectors"]["adaptive"]["candidates"]
    if mode in ("oracle","soft"):
        return [sample["inserted_cut"]]
    raise ValueError("Specify the event source explicitly")


def suppress(state,gate):
    if state is None:
        return None
    import torch
    g=torch.as_tensor(gate,device=state.device,dtype=state.dtype)
    if g.numel() not in (1,state.shape[0]):
        raise ValueError("Expected scalar or one gate per batch item")
    return state*(1-g.reshape(-1,1,1,1))
