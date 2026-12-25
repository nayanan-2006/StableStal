import json
import numpy as np
import pytest

from scripts.generate_test_video import generate
from src.preprocessing.video_reader import iter_frames, probe
from src.reframing.pipeline import reframe
from src.reframing.saliency_crop import Predictions, select_crop
from src.reframing.trajectory_smoothing import EMA, diagnostics


def test_geometry():
    p = np.zeros((4,8), np.float32)
    p[:, -1] = 0.25
    box, center, mass = select_crop(p,(16,8),aspect=(1,1))
    assert box == (8,0,16,8) and mass == 1 and center == 12
    p[:] = 1/32
    assert select_crop(p,(16,8),aspect=(1,1))[1] == 8
    assert select_crop(p,(16,8),11,aspect=(1,1))[1] == 11
    rng = np.random.default_rng(17)
    m = rng.random((16,32))
    m /= m.sum()
    (x,_,r,_),_,mass = select_crop(m,(32,16))
    assert mass == pytest.approx(max(m[:,i:i+r-x].sum() for i in range(33-r+x)))


@pytest.mark.parametrize("bad",[np.array([[np.nan]]),np.array([[np.inf]]),np.array([[-1.]]),np.zeros((1,1))])
def test_invalid_map(bad):
    with pytest.raises(ValueError):
        select_crop(bad,(16,8))


def test_prediction_alignment(tmp_path):
    (tmp_path/"profile_test.json").write_text(json.dumps(dict(source="601",first=1,count=2)))
    p = np.full((2,2),0.25,np.float32)
    np.save(tmp_path/"0001.npy",p)
    with pytest.raises(ValueError,match="indices"):
        Predictions(tmp_path,"601",2,p.shape)
    np.save(tmp_path/"0002.npy",p.T.copy())
    with pytest.raises(ValueError,match="profile"):
        Predictions(tmp_path,"621",2,p.shape)
    reader=Predictions(tmp_path,"601",2,p.shape)
    np.testing.assert_array_equal(reader.read(1),p)
    np.save(tmp_path/"0002.npy",np.ones((1,1),np.float32))
    with pytest.raises(ValueError,match="dimensions"):
        reader.read(2)


def test_smoothing():
    s=EMA(.5)
    assert [s.update(x,10,90) for x in (0,50,100)] == [10,30,60]
    other=EMA(.5,2)
    assert [other.update(x,10,90) for x in (90,10)] == [90,88]
    for alpha in (0,1.5,np.nan):
        with pytest.raises(ValueError):
            EMA(alpha)
    rows=[dict(actual_center=x,gt_mass=None,pred_mass=.5) for x in (0,2,6)]
    assert diagnostics(rows)==dict(gt_mass=None,pred_mass=.5,displacement=3.,jitter=2.,max_displacement=4.)


def test_guided_prefix(tmp_path):
    src, dest=tmp_path/"in.mp4",tmp_path/"out.mp4"
    generate(src,audio=True,count=12)
    seen=[]
    def selector(i,frame):
        seen.append(i)
        return (0,0,102,180)
    result=reframe(src,dest,72,128,selector=selector,max_frames=6)
    assert seen==list(range(1,7)) and sum(1 for _ in iter_frames(dest))==6
    assert result.audio_streams_copied==1 and probe(dest).duration==6/probe(src).fps
