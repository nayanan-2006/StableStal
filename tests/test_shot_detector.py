import csv
import json

import pytest

from scripts.generate_shot_fixtures import generate, CASES
from src.cut_detection.shot_detector import detect, crossed


@pytest.mark.parametrize("method", ["content","adaptive"])
@pytest.mark.parametrize("case", ["continuous","single","multiple"])
def test_known_events(tmp_path, case, method):
    path = generate(tmp_path,case)
    r = detect(path,case,method,expected_count=72)
    assert r.summary["cuts"] == CASES[case]
    assert [x["index"] for x in r.frames] == list(range(1,73))
    assert r.frames[0]["initial"] and not r.frames[0]["cut"]
    for i,row in enumerate(r.frames,1):
        assert row["timestamp_s"] == pytest.approx((i-1)/30)
        assert row["cut"] == (i in CASES[case])
        assert row["shot_id"] == 1+sum(c<=i for c in CASES[case])
    out = tmp_path/"report"
    r.save(out)
    assert json.loads((out/"boundaries.json").read_text()) == r.summary
    with (out/"frames.csv").open() as f:
        assert len(list(csv.DictReader(f)))==72
    with pytest.raises(FileExistsError):
        r.save(out)


def test_stream_crossings():
    cuts=[25,27]
    for current in range(25,30):
        assert 25 in crossed(cuts,current-5,current)
    assert crossed(cuts,24,29)==[25,27]
    assert not crossed(cuts,27,32)
    with pytest.raises(ValueError):
        crossed(cuts,5,1)


@pytest.mark.parametrize("settings", [dict(method="bad"),dict(min_scene_len=0),
                         dict(threshold=float("nan")),dict(window=0),dict(min_content=-1)])
def test_bad_settings(settings,tmp_path):
    with pytest.raises(ValueError):
        detect(tmp_path/"absent.mp4","fixture",**settings)


def test_invalid_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        detect(tmp_path/"absent.mp4","absent")
    path=tmp_path/"unsupported.webm"
    path.touch()
    with pytest.raises(ValueError):
        detect(path,"unsupported")
