"""Engineering checks for controlled hard edits; not research examples."""
import json

import cv2
import numpy as np
import pytest

from src.preprocessing.cut_dataset import build_video, index_sources, mapped_frames, plan, variants


def row(s):
    return dict(source_id=s,split="train",status="valid",source=f"{s}.avi",resolution=[32,24],
                frame_count=3,frames=[dict(index=i,density=f"{s}/d/{i}",fixation=f"{s}/f/{i}") for i in (1,2,3)])


def test_plan():
    ids=["001","041","081","121","161"]
    windows={s:[(1,np.array([i,0]),np.array([i,0]))] for i,s in enumerate(ids)}
    a=plan(ids,windows,10)
    assert a==plan(ids[::-1],windows,10)
    assert len({frozenset(seg["source"] for seg in pair) for pair,_ in a})==10


def test_mapping_and_media(tmp_path):
    sources=index_sources([row("001"),row("041")])
    segments=[dict(source="001",first=2,last=3),dict(source="041",first=1,last=2)]
    frames=mapped_frames(sources,segments,"train")
    assert [r["source_index"] for r in frames]==[2,3,1,2]
    assert [r["index"] for r in frames if r["inserted_cut"]]==[3]
    for f in frames:
        src=sources[f["source"]]["frames"][f["source_index"]-1]
        assert (f["density"],f["fixation"])==(src["density"],src["fixation"])
    assert json.loads(json.dumps(frames))==frames
    for j,s in enumerate(sources):
        w=cv2.VideoWriter(str(tmp_path/f"{s}.avi"),cv2.VideoWriter_fourcc(*"FFV1"),30,(32,24))
        for k in range(3):
            w.write(np.full((24,32,3),100*j+10*k,np.uint8))
        w.release()
    build_video(tmp_path/"edit.avi",tmp_path,sources,segments,frames)
    cap=cv2.VideoCapture(str(tmp_path/"edit.avi"))
    try:
        assert [int(cap.read()[1][0,0,0]) for _ in frames]==[10,20,100,110]
        assert not cap.read()[0]
    finally:
        cap.release()


def test_rejections():
    a,b=row("001"),row("041")
    with pytest.raises(ValueError):
        index_sources([a,a])
    with pytest.raises(ValueError):
        index_sources([dict(a,split="validation")])
    sources=index_sources([a,b])
    seg=[dict(source="001",first=1,last=2),dict(source="041",first=1,last=2)]
    with pytest.raises(ValueError):
        mapped_frames(sources,seg,"validation")
    with pytest.raises(ValueError):
        mapped_frames(sources,[seg[0],dict(seg[1],last=4)],"train")
    b["frames"][0]["density"]=None
    with pytest.raises(ValueError):
        mapped_frames(sources,seg,"train")


def test_simulations():
    v=variants(91,180,42)
    assert v==variants(91,180,42)
    assert v["correct"]==[91] and not v["missed"]
    assert 91 in v["simulated_extra"] and len(set(v["simulated_extra"]))==2
    assert 2<=abs(v["simulated_shifted"][0]-91)<=3
