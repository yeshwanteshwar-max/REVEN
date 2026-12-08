import numpy as np
from raven.preprocessing import preprocess

def test_frame_resizing_and_rgb():
    frame=np.zeros((20,30,3),np.uint8); frame[:,:,2]=255
    result=preprocess(frame,(15,10))
    assert result.shape==(10,15,3) and result[0,0,0]==255

def test_invalid_frame():
    import pytest
    with pytest.raises(ValueError): preprocess(None)
