import cv2
import numpy as np
import pytest
from raven.capture import VideoCapture

def test_video_loading(tmp_path):
    path=str(tmp_path/"tiny.avi"); w=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*"MJPG"),5,(32,24))
    if not w.isOpened(): pytest.skip("VideoWriter codec unavailable")
    w.write(np.zeros((24,32,3),np.uint8)); w.release()
    with VideoCapture(path) as cap:
        assert cap.read().shape==(24,32,3)
        assert cap.read() is None
