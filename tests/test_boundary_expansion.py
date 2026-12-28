import numpy as np
from scripts.audit_boundary_masks import candidate_failures, coverage, native_mask


def test_cut_windows_begin_on_first_new_shot_frame():
    flags=np.zeros(180,bool)
    flags[[89,90,94,95,104,105]]=True
    assert coverage(flags,91)==dict(accepted=6,pre=1,post=5,first5=2,first15=4)


def test_filter_failures_overlap_and_containment_not_overattributed():
    c=dict(area=.1,mass=.3,quality=.8,passed=False)
    assert candidate_failures(c)==["containment_by_elimination"]
    assert candidate_failures(dict(c,mass=.05,quality=.1))==["mass","enrichment","quality"]
    assert candidate_failures(dict(c,passed=True))==[]


def test_mask_unpack_native_order_and_padding():
    mask=np.array([[1,0,1],[0,0,1]],np.uint8)
    np.testing.assert_array_equal(native_mask(np.packbits(mask),mask.shape),mask)
