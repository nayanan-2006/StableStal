import pytest
torch=pytest.importorskip('torch')
from pathlib import Path
from src.losses.boundary_alignment import boundary_loss
from src.training.boundary_data import BoundaryTargets
from src.preprocessing.sam2_masks import publish,CONFIG,SHA,POLICY,fingerprint


def test_edges_reward_alignment_not_spurious_contrast():
    target=torch.zeros(1,1,27,31,dtype=torch.bool)
    target[:,:,5:14,6:14]=True
    logits=target.float()*4
    flag=torch.tensor([True])
    loss=lambda x:boundary_loss(x,target,flag,1)
    clutter=logits.clone()
    clutter[:,:,19:24,20:28]=4
    assert loss(logits)<loss(clutter)<loss(torch.roll(logits,12,-1))
    assert loss(logits)<loss(torch.zeros_like(logits))
    assert torch.isfinite(loss(logits*1e-12))
    with pytest.raises(ValueError): loss(logits*float("nan"))
    with pytest.raises(ValueError): boundary_loss(logits,target&False,flag)


def test_gradients_reduction_and_finite_difference():
    torch.manual_seed(7)
    x=torch.randn(1,1,8,8,dtype=torch.double,requires_grad=True)
    m=torch.zeros_like(x,dtype=torch.bool)
    m[:,:,2:6,3:5]=True
    loss=lambda v:boundary_loss(v,m,torch.tensor([True]),1)
    grad=torch.autograd.grad(loss(x),x)[0]
    direction=torch.randn_like(x)
    delta=1e-5
    numeric=(loss(x+delta*direction)-loss(x-delta*direction))/(2*delta)
    torch.testing.assert_close(numeric,(grad*direction).sum())
    assert grad.norm()>0 and loss(x-.01*grad)<loss(x)
    z=boundary_loss(x,m[:0],torch.tensor([False]))
    assert z.item()==0 and torch.autograd.grad(z,x)[0].abs().sum()==0
    torch.testing.assert_close(boundary_loss(torch.cat([x,x]),m,torch.tensor([True,False]),1),loss(x))


def test_training_keys_resize_and_missing_record(tmp_path):
    img=tmp_path/"input"
    img.write_bytes(b"fixture")
    frame=dict(index=1,density=str(img))
    row=dict(split="train",resolution=[4,4],source=str(img),frames=[frame])
    src={"001":row,"601":dict(row,split="validation")}
    edits={"s":dict(row,frames=[dict(frame,source="001",source_index=1)])}
    loader=BoundaryTargets(src,edits,tmp_path)
    with pytest.raises(ValueError): loader.batch("601",[1])
    with pytest.raises(FileNotFoundError): loader.batch("s",[1])
    ident=dict(source="001",index=1,split="train",shape=[4,4],config=CONFIG,policy=POLICY,
               checkpoint=SHA,context="independent-image",schema=1,video_sha=fingerprint(img),density_sha=fingerprint(img))
    import numpy as np
    mask=np.eye(4,dtype=bool)
    p=tmp_path/"train/001/000001.npz"
    publish(p,ident,dict(reason=None),mask)
    orig=loader.batch("001",[1],size=(2,2))
    stitched=loader.batch("s",[1],size=(2,2))
    assert orig[1].tolist()==[True] and orig[2]==stitched[2]==[("001",1)]
    assert torch.equal(orig[0],stitched[0]) and torch.equal(orig[0][0,0],torch.eye(2,dtype=torch.bool))
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError): loader.batch("s",[1])


def test_shift_optimization_moves_contour_towards_reference():
    y,x=torch.meshgrid(torch.arange(27.),torch.arange(31.),indexing="ij")
    target=(((x-15)**2+(y-13)**2)<36)[None,None]
    centre=torch.tensor(18.,requires_grad=True)
    optimizer=torch.optim.Adam([centre],lr=.15)
    for _ in range(28):
        logits=(3*(36-(x-centre)**2-(y-13)**2)/12).sigmoid()[None,None]*5
        loss=boundary_loss(logits,target,torch.tensor([True]),1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert abs(centre.item()-15)<1


def test_rejected_frame_still_contributes_to_other_objectives():
    from src.losses.boundary_alignment import objective
    x=torch.tensor([1.,2.],requires_grad=True)
    # First frame eligible for all three; second has gaze and temporal supervision only.
    total=objective(x.mean(),x.square().mean(),x[0],saliency_weight=2,
                    temporal_weight=.5,boundary_weight=.25)
    torch.testing.assert_close(torch.autograd.grad(total,x)[0],torch.tensor([1.75,2.]))


def test_official_davis_void_and_absence():
    pytest.importorskip("sam2")
    from scripts.davis_teacher import db_eval_iou,db_eval_boundary
    import numpy as np
    m=np.zeros((64,96),bool)
    m[8:30,10:36]=True
    void=np.zeros_like(m)
    void[50:,80:]=True
    assert db_eval_iou(m,m|void,void)==db_eval_boundary(m,m|void,void)==1
    assert db_eval_iou(m,np.zeros_like(m),void)==db_eval_boundary(m,np.zeros_like(m),void)==0


def test_half_precision_flat_input_is_finite():
    logp=torch.full((1,1,12,16),-12.,dtype=torch.float16,requires_grad=True)
    mask=torch.zeros_like(logp,dtype=torch.bool)
    mask[...,3:7,3:7]=True
    loss=boundary_loss(logp,mask,torch.tensor([True]))
    assert loss.item()==1 and torch.isfinite(torch.autograd.grad(loss,logp)[0]).all()
