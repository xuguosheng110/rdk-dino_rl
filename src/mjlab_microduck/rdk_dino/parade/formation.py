import math

import numpy as np

from .config import LEAD, SPACING


def slots(form, leader=(0, 0, 0), snake=None):
    x, y, h = leader
    rows = {
        "line": [(0, 0), (-1, 0), (-2, 0), (-3, 0)],
        "abreast": [(0, 1.5), (0, 0.5), (0, -0.5), (0, -1.5)],
        "vee": [(0, 0), (-1, 1), (-1, -1), (-2, 0)],
        "square": [(0, 0.5), (0, -0.5), (-1, 0.5), (-1, -0.5)],
        "circle": [(0.55, 1.48), (-0.48, 0.6), (-0.48, -0.6), (0.55, -1.48)],
    }
    out = []
    for i, (a, b) in enumerate(rows[form]):
        u, v = a * SPACING - LEAD, b * SPACING
        if snake is not None:
            v += 0.115 * math.sin(1.15 * snake - i * 1.25)
        out.append(
            (
                x + u * math.cos(h) - v * math.sin(h),
                y + v * math.cos(h) + u * math.sin(h),
                h + (math.atan2(-v, -u) if form == "circle" else 0),
            )
        )
    return np.array(out)


def drive(poses, targets, feed=0.0):
    """Proportional tracking with short-range separation and a hard close-in guard."""
    result = []
    for i, (x, y, h) in enumerate(poses):
        dx, dy, dh = targets[i] - poses[i]
        vel = np.array([dx, dy]) * 1.45 + feed
        vel *= min(1.0, 0.20 / (np.linalg.norm(vel) + 1e-9))
        for j, other in enumerate(poses):
            if i == j:
                continue
            diff = poses[i, :2] - other[:2]
            d = np.linalg.norm(diff)
            if d < 0.26:
                return np.zeros((4, 3))
            if d < 0.50:
                vel += diff * (0.50 - d) * 2.8 / d
        c, s = math.cos(h), math.sin(h)
        u, v = vel
        result.append(
            [u * c + v * s, v * c - u * s, 1.6 * math.atan2(math.sin(dh), math.cos(dh))]
        )
    return np.clip(result, [-0.13, -0.14, -0.65], [0.22, 0.14, 0.65])
