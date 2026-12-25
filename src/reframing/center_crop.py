from fractions import Fraction

from src.preprocessing.frame_processor import resize_frame, validate_frame


def crop_box(width, height, aspect=(9, 16), center=None):
    """Return (left, top, right, bottom), exclusive ends, in source pixels."""
    if min(width, height, *aspect) <= 0:
        raise ValueError("Dimensions and aspect must be positive")
    ratio = Fraction(*aspect)
    w, h = width - width % 2, height - height % 2
    # Keep the limiting even dimension; round the other to nearest even pixel.
    if w * ratio.denominator >= h * ratio.numerator:
        w = min(w, 2 * round(h * ratio / 2))
    else:
        h = min(h, 2 * round(w / ratio / 2))
    if min(w, h) < 2:
        raise ValueError("Image too small for requested aspect")
    cx, cy = center if center is not None else (width / 2, height / 2)
    x = max(0, min(width - w, round(cx - w / 2)))
    y = max(0, min(height - h, round(cy - h / 2)))
    return x, y, x + w, y + h


def crop_frame(frame, box, size=None):
    validate_frame(frame)
    x, y, right, bottom = box
    if not (0 <= x < right <= frame.shape[1] and 0 <= y < bottom <= frame.shape[0]):
        raise ValueError("Crop outside image")
    region = frame[y:bottom, x:right]
    return region if size is None else resize_frame(region, *size)
