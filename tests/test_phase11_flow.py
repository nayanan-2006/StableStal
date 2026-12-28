"""Torch-only engineering contracts and a separate genuine RAFT/source check."""
import json
import numpy as np
import pytest
torch=pytest.importorskip("torch")
from scripts.cache_optical_flow import catalog,load,pairs,read_rgb,ROOT
from scripts.temporal_data import window
from src.preprocessing.optical_flow import Estimator,restore
from src.losses.flow_warp import warp,adjacent
from src.losses.flow_masks import reliable
from src.losses.temporal_consistency import consistency


@pytest.mark.parametrize("dx,dy",[(0,0),(1,0),(0,1),(-1,-1)])
def test_pullback(dx,dy):
    p=torch.zeros(1,1,8,9)
    p[0,0,3,3]=1
    b=torch.zeros(1,2,8,9)
    b[:,0]=-dx
    b[:,1]=-dy
    w,inside=warp(p,b)
    torch.testing.assert_close(w,torch.roll(p,(dy,dx),(-2,-1)),atol=1e-6,rtol=0)
    assert inside.sum()==(8-abs(dy))*(9-abs(dx))
    assert torch.equal(inside,reliable(-b,b))


def test_reliability_and_gradient():
    f=torch.zeros(2,2,4,6)
    b=torch.zeros_like(f)
    f[0,:,2,2]=10
    b[0,:,1,1]=float("nan")
    f[0,:,3,3]=float("inf")
    mask=reliable(f,b,[False,True])
    assert not mask[0,0,2,2] and not mask[0,0,1,1] and not mask[0,0,3,3] and not mask[1].any()
    p=torch.rand(2,1,4,6,requires_grad=True)
    q=torch.rand_like(p,requires_grad=True)
    b.requires_grad_()
    loss,counts=consistency(p,q,b,mask)
    loss.backward()
    assert counts.tolist()==[21,0] and torch.isfinite(p.grad).all() and q.grad.abs().sum()>0 and b.grad is None
    zero,counts=consistency(p,q,b,torch.zeros_like(mask))
    assert zero.requires_grad and zero.item()==0 and counts.sum()==0


def test_scaling_and_pair_identity(tmp_path):
    f=restore(np.ones((4,8,2),np.float32),24,8)
    assert np.all(f==[3,2])
    with pytest.raises(ValueError):
        adjacent(1,6)
    sources,edits=catalog()
    with pytest.raises(ValueError):
        list(pairs("train_01","validation",89,96,sources,edits))
    actual=list(pairs("train_01","train",89,96,sources,edits))
    assert actual[1]==(90,None)
    sid,k=actual[0][1]
    assert list(pairs(sid,"train",k,k+1,sources,edits))[0][1]==actual[0][1]
    meta=dict(shape=[4,8,2],previous=3,current=4)
    file=tmp_path/"pair.npz"
    a=np.ones((4,8,2),np.float32)
    np.savez(file,metadata=json.dumps(meta),forward=a,backward=a)
    load(file,meta)
    with pytest.raises(ValueError):
        load(file,dict(meta,current=5))


def test_real_raft_matches_cached_training_pair():
    torch.set_num_threads(4)
    sources,edits=catalog()
    s=edits["train_01"]
    _,(src,k)=next(pairs(s["id"],"train",89,90,sources,edits))
    path=ROOT/sources[src]["source"]
    est=Estimator()
    a,b=(read_rgb(path,i) for i in (k,k+1))
    outputs=est.pair(a,b)
    _,saved=next(window(s,sources,edits))
    for new,old in zip(outputs,saved):
        np.testing.assert_allclose(new,old[0].permute(1,2,0).numpy(),rtol=1e-5,atol=1e-5)
    with pytest.raises(ValueError):
        est.pair(a,b[:1])
