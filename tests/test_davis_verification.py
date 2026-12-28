import numpy as np
import pytest


def test_bundle_native_order_padding_and_count():
    pytest.importorskip("skimage")
    from scripts.verify_davis_full import decode
    masks=np.zeros((2,3,5),bool)
    masks[0,1,3]=True
    masks[1,2,4]=True
    bits=np.packbits(masks.reshape(2,-1),axis=1)
    np.testing.assert_array_equal(decode(bits,2,(3,5)),masks)
    with pytest.raises(ValueError):
        decode(bits,3,(3,5))
