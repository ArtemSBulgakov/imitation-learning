"""Classical colour-blob detector for the target car (OpenCV, no learning).

Returns a compact visual descriptor of the target in the onboard image:
    u, v   - blob centroid, normalised to [-1, 1] (u: right, v: down)
    size   - sqrt(blob area) / image width   (inverse-distance cue)
    bw, bh - bounding-box width / height, normalised by image width / height
    valid  - 1 if the target was detected, else 0
"""

from __future__ import annotations

import cv2
import numpy as np

DET_DIM = 6


class ColorBlobDetector:
    def __init__(self, min_area: int = 4):
        self.min_area = min_area

    def mask(self, rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        return (((h < 8) | (h > 170)) & (s > 110) & (v > 40)).astype(np.uint8)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        H, W = rgb.shape[:2]
        m = self.mask(rgb)
        n, _, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return np.zeros(DET_DIM, dtype=np.float32)
        areas = stats[1:, cv2.CC_STAT_AREA]
        # merge all red components (the car can be split by its black parts):
        keep = np.where(areas >= 1)[0] + 1
        total = stats[keep, cv2.CC_STAT_AREA].sum()
        if total < self.min_area:
            return np.zeros(DET_DIM, dtype=np.float32)
        # restrict to components near the largest one (robust to stray pixels)
        big = 1 + int(np.argmax(areas))
        cb = cents[big]
        near = [k for k in keep if np.hypot(*(cents[k] - cb)) < 0.25 * W]
        a = stats[near, cv2.CC_STAT_AREA].astype(np.float64)
        cx, cy = (cents[near] * a[:, None]).sum(0) / a.sum()
        x0 = stats[near, cv2.CC_STAT_LEFT].min()
        y0 = stats[near, cv2.CC_STAT_TOP].min()
        x1 = (stats[near, cv2.CC_STAT_LEFT] + stats[near, cv2.CC_STAT_WIDTH]).max()
        y1 = (stats[near, cv2.CC_STAT_TOP] + stats[near, cv2.CC_STAT_HEIGHT]).max()
        return np.array(
            [
                (cx - W / 2) / (W / 2),
                (cy - H / 2) / (H / 2),
                np.sqrt(a.sum()) / W,
                (x1 - x0) / W,
                (y1 - y0) / H,
                1.0,
            ],
            dtype=np.float32,
        )
