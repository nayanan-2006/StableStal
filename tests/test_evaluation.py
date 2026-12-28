"""Analytic engineering fixtures, not evidence of performance on genuine assets."""
import numpy as np
import pytest
from scripts.evaluate_baseline import aligned_records
from src.evaluation.aggregation import bootstrap,summarize
from src.evaluation.boundary_metrics import boundary_scores
from src.evaluation.cut_bleed_metrics import crossings,recovery_summary
from src.evaluation.reframing_metrics import subject_in_crop,trajectory
from src.evaluation.saliency_metrics import accuracy
from src.evaluation.temporal_metrics import flow_error


def test_known_accuracy():
    p=np.eye(2)
    scores=accuracy(p,p,p)
    assert all(v==pytest.approx(1) for v in scores.values())
    scores=accuracy(p,1-p,1-p)
    # Judd trapezoids use fixation thresholds only (not all-class rank AUC).
    assert scores==pytest.approx(dict(CC=-1,NSS=-1,SIM=0,AUC_Judd=.5))
    p=np.array([[1.,2.,2.],[3.,4.,1.]])
    f=np.array([[0,1,0],[0,1,0]],dtype=bool)
    roc=[(0.,0.)]
    for t in sorted(set(p[f]),reverse=True):
        roc.append(((p[~f]>=t).mean(),(p[f]>=t).mean()))
    roc.append((1.,1.))
    assert accuracy(p,p,f)["AUC_Judd"]==pytest.approx(sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(roc,roc[1:])))


def test_undefined():
    p=np.ones((2,2))
    s=accuracy(p,p,p*0)
    assert s==dict(CC=None,NSS=None,SIM=1.,AUC_Judd=None)
    assert accuracy(p,p,np.eye(2))["AUC_Judd"]==.5
    for bad in (p*np.nan,-p,p*0,p.ravel(),p[:1]):
        with pytest.raises(ValueError):
            accuracy(bad,p,p)


def test_crossings_and_censoring():
    a=[1,0,-1,1,2,3,4,5]
    assert crossings(a)==0 and crossings(a,5)==3
    assert crossings([0,-1,1])==2 and crossings(a[:4],5) is None
    r=recovery_summary([0,None,15])
    assert r["censored"]==1 and r["median_recovered"]==7.5
    assert r["fraction_by"]=={"5":1/3,"15":2/3,"30":2/3}


def test_trajectory_and_subject():
    rows=[dict(actual_center=x,pred_mass=.2,gt_mass=.1) for x in (0,0,0,10,10,10)]
    s=trajectory(rows,[1,1,1,2,2,2])
    assert s["jitter"]==5 and s["within_jitter"]==0 and s["max_displacement"]==10
    m=np.ones((1,20))
    assert subject_in_crop(m,(0,0,19,1)) and not subject_in_crop(m,(0,0,18,1))
    assert subject_in_crop(m*0,(0,0,20,1)) is None


def test_boundary_and_temporal():
    a=np.zeros((5,8))
    a[2,2]=1
    b=np.roll(a,2,axis=1)
    assert boundary_scores(a,b,2)==(1,1,1)
    assert boundary_scores(a,b,1)==(0,0,0)
    assert boundary_scores(a*0,b)==(None,None,None)
    flow=np.zeros((*a.shape,2),np.float32)
    flow[:,:,0]=-2
    valid=np.ones_like(a)
    hidden=np.zeros_like(a)
    assert flow_error(a,b,flow,valid,hidden)==0
    assert flow_error(a,b,flow*0,valid,hidden)>0
    assert flow_error(a,b,flow*0,valid,(a+b)>0)==0
    assert flow_error(a,b,flow,valid,valid) is None
    assert flow_error(a,b,flow,valid,hidden,True) is None


def test_groups_and_alignment():
    assert summarize([dict(CC=1),dict(CC=None)],["CC"])["CC"]==dict(mean=1,valid=1,excluded=1)
    assert bootstrap([1,2,3],17)==bootstrap([1,2,3],17)
    assert aligned_records([dict(index=1)],1)==[dict(index=1)]
    with pytest.raises(ValueError):
        aligned_records([dict(index=2)],1)


def test_pearson_nss_against_numpy_reference():
    pred=np.array([[1.,2.,5.],[2.,0.,4.]])
    gt=np.array([[3.,2.,1.],[4.,1.,3.]])
    fix=gt>=3
    result=accuracy(pred,gt,fix)
    assert result["CC"]==pytest.approx(np.corrcoef(pred.ravel(),gt.ravel())[0,1])
    assert result["NSS"]==pytest.approx(((pred[fix]-pred.mean())/pred.std()).mean())
    assert result["SIM"]==pytest.approx(1-abs(pred/pred.sum()-gt/gt.sum()).sum()/2)


def test_subpixel_backward_warp():
    prev=np.array([[0.,1.,0.,0.]])
    current=np.array([[0.,.5,.5,0.]])
    flow=np.zeros((1,4,2))
    flow[:,:,0]=-.5
    assert flow_error(prev,current,flow,np.ones_like(prev),np.zeros_like(prev))==0


def test_video_vs_frame_weighting():
    rows=[dict(CC=0),dict(CC=0),dict(CC=1)]
    assert summarize(rows,["CC"])["CC"]["mean"]==pytest.approx(1/3)
    groups=[{"CC":summarize(g,["CC"])["CC"]["mean"]} for g in (rows[:2],rows[2:])]
    assert summarize(groups,["CC"])["CC"]["mean"]==.5
