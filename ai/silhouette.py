"""
Turn a front and a side body outline into numbers a model can learn from:
the body's width (front) and depth (side), in cm, at several heights.

Used for training (BodyM outlines) and in the app (MediaPipe outlines), so both
are always measured in exactly the same way.
"""

import cv2
import numpy as np

# 0.0 = top of the head, 1.0 = bottom of the feet
LEVELS = np.round(np.arange(0.20, 0.561, 0.03), 2)
NAMES = [f"front_{level:.2f}" for level in LEVELS] + [f"side_{level:.2f}" for level in LEVELS]


def _largest_piece(mask):
    """Remove small stray spots around the body."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _widths(mask, height_cm):
    mask = _largest_piece(mask)
    if mask is None:
        return None
    rows = np.where(mask.any(axis=1))[0]
    top, height_px = rows[0], rows[-1] - rows[0] + 1
    if height_px < 100:
        return None
    widths = []
    for level in LEVELS:
        cols = np.where(mask[int(top + level * (height_px - 1))])[0]
        # separate pieces on one row are torso and arms: the widest one is the torso
        pieces = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1)
        widths.append(max(len(piece) for piece in pieces) * height_cm / height_px)
    return widths


def features(front_mask, side_mask, height_cm):
    """List of widths in cm (same order as NAMES), or None if an outline is unusable."""
    front, side = _widths(front_mask, height_cm), _widths(side_mask, height_cm)
    if front is None or side is None:
        return None
    return front + side
