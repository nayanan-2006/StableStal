import numpy as np
import pytest
torch=pytest.importorskip("torch")
import pandas as pd
from scripts.evaluate_expanded_flow import summaries
from scripts.cache_optical_flow import read_rgb,pairs
from src.preprocessing import expanded_flow as ef
from src.preprocessing.optical_flow import restore


def test_compact_identity_resume_and_corruption(tmp_path,monkeypatch):
    import json
    monkeypatch.setattr(ef,"V1",tmp_path/"native")
    monkeypatch.setattr(ef,"V2",tmp_path/"compact")
    store=ef.FlowStore("train")
    a=np.random.default_rng(9).normal(size=(180,320,2)).astype(np.float32)
    with pytest.raises(FileNotFoundError):
        store.read("001",1)
    store.publish("001",1,[a,-a])
    dest,_,meta=store.location("001",1)
    first=dest.stat().st_mtime_ns
    for _ in range(2):
        f,b=store.read("001",1)
        np.testing.assert_array_equal(f,restore(a,640,360))
        np.testing.assert_array_equal(f,-b)
    assert dest.stat().st_mtime_ns==first
    meta["source_sha256"]="wrong"
    np.savez(dest,forward=a,backward=-a,identity=json.dumps(meta))
    with pytest.raises(ValueError,match="identity"):
        store.read("001",1)
    with pytest.raises(ValueError):
        store.location("601",1)


def test_decode_and_sequence_reuse():
    store=ef.FlowStore("train")
    path=ef.ROOT/store.sources["001"]["source"]
    for i,image in enumerate(ef.sequential(path,9,12),9):
        np.testing.assert_array_equal(image,read_rgb(path,i))
    for i,j,fields,mask in store.sequence("train_01",89,93):
        assert j==i+1
        if j==91:
            assert fields is None and mask is None
        else:
            key=next(pairs("train_01","train",i,j,store.sources,store.edits))[1]
            np.testing.assert_array_equal(fields[0][0].permute(1,2,0).numpy(),store.read(*key)[0])
            assert mask.any()


def test_recovery_windows_do_not_include_cross_cut_pair():
    data=pd.DataFrame(dict(source=["v"]*179,previous=np.arange(1,180),current=np.arange(2,181)))
    data["inserted"]=data.current==91
    data["adaptive"]=data.current.isin([91,95])
    for name in ("valid","continuous","oracle","detector","soft"):
        data[name]=1.
    data.loc[data.current==100,"continuous"]=np.nan
    rows={(r["policy"],r["window"]):r for r in summaries(data,True)}
    assert rows["inserted","whole"]["eligible"]==177 and rows["inserted","whole"]["invalid"]==1
    assert rows["adaptive","first_5"]["eligible"]==3
    assert rows["inserted","late"]["eligible"]==60
    assert rows["inserted","pre"]["eligible"]==89


def test_ordered_graph_and_batch_isolation():
    a=torch.tensor(3.,requires_grad=True)
    values=ef.ordered_predictions([[(3,2*a)],[(2,a)]],2,3)
    values.sum().backward()
    assert a.grad.item()==3
    with pytest.raises(ValueError):
        ef.ordered_predictions([[(1,a),(6,a)]],1,2)
    with pytest.raises(ValueError):
        ef.training_batch(ef.FlowStore("validation"),"601",1,6)
    batch=ef.training_batch(ef.FlowStore("train"),"train_01",89,93)
    assert batch["count"]==3 and batch["excluded"]==[91]
    assert batch["indices"]==[(0,1),(2,3),(3,4)]
