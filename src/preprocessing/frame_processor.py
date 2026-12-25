import cv2
import numpy as np


def validate_frame(frame):
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        raise ValueError("Expected a uint8 image")
    if frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 1:
        raise ValueError("Expected nonempty H x W x 3 image")
    return frame


def bgr_to_rgb(frame):
    return cv2.cvtColor(validate_frame(frame), cv2.COLOR_BGR2RGB)


def rgb_to_bgr(frame):
    return cv2.cvtColor(validate_frame(frame), cv2.COLOR_RGB2BGR)


def resize_frame(frame, width=320, height=180):
    """Return a resized copy, retaining channel order and intensity scale."""
    validate_frame(frame)
    if not all(isinstance(n, int) and n > 0 for n in (width, height)):
        raise ValueError("Dimensions must be positive integers")
    mode = cv2.INTER_AREA if width <= frame.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(frame, (width, height), interpolation=mode)
