from src.saliency.cut_aware_state import event_source,interval
from src.reframing.cut_reset import CutResetEMA


def test_streams_multiple_events():
    events=(8,9)
    for offset in range(5):
        seen=[]
        previous=None
        for t in range(1+offset,26,5):
            seen.extend(interval(events,previous,t))
            previous=t
        assert seen==list(events)


def test_detector_has_no_oracle_dependency():
    assert event_source({"detectors":{"adaptive":{"candidates":[44]}}},"detector")==[44]
    assert event_source({"inserted_cut":91},"oracle")==[91]


def test_optional_crop_reset():
    smoother=CutResetEMA(.3)
    assert smoother.step(10,0,100)==10
    assert smoother.step(20,0,100)==13
    assert smoother.step(80,0,100,cut=True)==80
