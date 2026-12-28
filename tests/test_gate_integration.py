"""Actual pretrained adapter parity and isolated tensor contracts."""
import numpy as np
import pytest
torch=pytest.importorskip("torch")
from src.saliency.cut_aware_state import suppress
from src.saliency.stablesal_model import StableSal


def test_batch_suppression():
    h=torch.ones(3,2,2,2,dtype=torch.float64)
    out=suppress(h,torch.tensor([0.,.5,1.]))
    assert out.dtype==h.dtype and out.device==h.device
    assert out[:,0,0,0].tolist()==[1.,.5,0.]
    assert h.min()==1


def test_pretrained_model_parity_and_resets(tmp_path):
    torch.set_num_threads(4)
    model=StableSal()
    rng=np.random.default_rng(12)
    frames=[dict(index=i,source_id="fixture",rgb=rng.integers(0,256,(90,160,3),dtype=np.uint8)) for i in range(1,17)]
    reference=[p for _,p in model.base.predict_video(frames)]
    def run(mode,chunk):
        trace=[]
        pred=[]
        for _,p in model.predict(frames,[8,9],mode,trace,chunk):
            assert not torch.is_inference_mode_enabled()
            pred.append(p)
        return np.stack(pred),sorted(trace,key=lambda r:r["index"])
    for mode in ("continuous","oracle","soft","learned"):
        x,a=run(mode,1)
        y,b=run(mode,4)
        np.testing.assert_allclose(x,y,atol=1e-7,rtol=1e-4)
        assert a==b
        assert np.isfinite(x).all() and x.min()>=0
        np.testing.assert_allclose(x.sum(axis=(1,2)),1,atol=1e-6)
        if mode=="continuous":
            np.testing.assert_allclose(x,reference,atol=1e-7)
        if mode=="oracle":
            assert [r["index"] for r in a if r["gate"]]==list(range(8,14))
    assert all(not p.requires_grad for p in model.base.model.parameters())
    state=[None]
    _,state=model.group([frames[0]],state,None,(),{},"learned",None)
    logp,_=model.group([frames[5]],state,1,(6,),{},"learned",None)
    (-logp[0,0,0,0,0]).backward()
    assert model.gate.linear.bias.grad.abs().item()>0
    assert all(p.grad is None for p in model.base.model.parameters())
    path=tmp_path/"gate.pt"
    model.save(path)
    before=model.gate.linear.bias.detach().clone()
    with torch.no_grad():
        model.gate.linear.bias.add_(2)
    model.load(path)
    assert torch.equal(before,model.gate.linear.bias)

