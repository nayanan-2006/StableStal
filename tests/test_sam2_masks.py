import json

import numpy as np
import pytest

from src.preprocessing.sam2_masks import ImageAdapter, prompt, publish, retrieve, select


def test_prompt_native_xy_diffuse_and_competing_peaks():
    d=np.zeros((40,80))
    d[9,70]=1
    assert prompt(d)[1:]==([70,9],None)
    d[9,3]=1
    assert prompt(d)[2]=="ambiguous"
    assert prompt(np.ones_like(d))[2]=="diffuse"
    with pytest.raises(ValueError):
        prompt(d*np.nan)


def test_selection_accounts_for_area_and_gaze():
    d=np.zeros((20,30))
    d[4,5]=1
    masks=np.zeros((3,20,30),bool)
    masks[0]=True
    masks[1,3:8,4:10]=True
    assert select(d,[5,4],masks,[1,.8,.99])[0]==1
    with pytest.raises(ValueError):
        select(d,[5,4],masks.astype(float),[1,.8,.99])


@pytest.mark.parametrize("accepted",[True,False])
def test_atomic_cache_roundtrip_and_identity(tmp_path,accepted):
    ident=dict(shape=[7,11],source="001",index=4,split="train",context="independent-image")
    m=np.eye(7,11,dtype=bool) if accepted else None
    path=tmp_path/"test.npz"
    with pytest.raises(FileNotFoundError):
        retrieve(path,ident)
    publish(path,ident,dict(reason=None if accepted else "ambiguous"),m)
    restored,record=retrieve(path,ident)
    assert np.array_equal(restored,m)
    for change in (dict(source="041"),dict(split="validation"),dict(index=5),dict(context="propagated")):
        with pytest.raises(ValueError):
            retrieve(path,dict(ident,**change))
    with pytest.raises(FileExistsError):
        publish(path,ident,dict(reason="ambiguous"),None)
    with np.load(path) as z:
        contents=dict(z)
    contents["meta"]=str(contents["meta"])+" "
    np.savez(path,**contents)
    with pytest.raises(ValueError,match="digest"):
        retrieve(path,ident)


def test_coordinate_contract_delegated_to_official_transform():
    pytest.importorskip("torch")
    class Probe:
        def set_image(self,image):
            assert image.shape==(13,25,3)
        def predict(self,points,labels,box,multimask_output):
            assert points.tolist()==[[24,12]]
            assert box.tolist()==[1,2,24,12]
            return np.zeros((3,13,25)),np.ones(3),None
    a=ImageAdapter.__new__(ImageAdapter)
    a.predictor=Probe()
    rgb=np.zeros((13,25,3),np.uint8)
    assert a.predict(rgb,[[24,12]],[1],[1,2,24,12])[0].shape==(3,13,25)
    with pytest.raises(ValueError):
        a.predict(rgb,[[25,12]],[1])


def test_video_contexts_never_span_cuts():
    pytest.importorskip("sam2")
    from scripts.sam2_video_pilot import segments
    frames=[dict(source=s,shot=k) for s,k in [("a",1),("a",1),("b",1),("b",2)]]
    assert list(map(len,segments(frames)))==[2,1,1]


def test_stitch_resolves_only_canonical_training_image(tmp_path):
    from src.preprocessing.sam2_masks import stitched_image_target
    ident=dict(shape=[2,3],split="train",source="201",index=282,context="independent-image")
    frame=dict(source="201",source_index=282,index=90)
    path=tmp_path/"train/201/000282.npz"
    mask=np.ones((2,3),bool)
    publish(path,ident,dict(reason=None),mask)
    assert np.array_equal(stitched_image_target(tmp_path,"train",frame,ident)[0],mask)
    with pytest.raises(ValueError):
        stitched_image_target(tmp_path,"validation",frame,ident)
    with pytest.raises(ValueError):
        stitched_image_target(tmp_path,"train",frame,dict(ident,context="propagated"))
