import numpy as np
import pytest
from src.evaluation.temporal_metrics import temporal_correlation


def test_tcc_limits_and_exclusions():
    a = np.array([[1., 2.], [3., 4.]])
    assert temporal_correlation(a, 3*a) == pytest.approx(1)
    assert temporal_correlation(a, 5-a) == pytest.approx(-1)
    assert temporal_correlation(a, np.ones_like(a)) is None
    assert temporal_correlation(a, a, crosses_cut=True) is None
    with pytest.raises(ValueError):
        temporal_correlation(a, a[:1])
    with pytest.raises(ValueError):
        temporal_correlation(a, a*np.nan)
