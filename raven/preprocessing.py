import cv2
import numpy as np

def validate_frame(frame):
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError("frame must be a non-empty HxWx3 image")
    return frame

def preprocess(frame, size=None, calibration=None):
    frame = validate_frame(frame)
    if calibration:
        frame = cv2.undistort(frame, np.asarray(calibration["camera_matrix"]), np.asarray(calibration["dist_coeffs"]))
    if size: frame = cv2.resize(frame, tuple(map(int, size)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
