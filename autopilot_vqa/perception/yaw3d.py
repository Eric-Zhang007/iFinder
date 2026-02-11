from __future__ import annotations

import math
from typing import Optional


def yaw_proxy_from_bbox_center(bbox_xyxy: Optional[list[float]], image_width: int) -> Optional[float]:
    """Map object horizontal offset to [-pi, pi] yaw proxy."""
    if bbox_xyxy is None:
        return None
    x1, _, x2, _ = bbox_xyxy
    cx = 0.5 * (float(x1) + float(x2))
    center = float(image_width) * 0.5
    if center <= 1e-6:
        return 0.0
    rel = (cx - center) / center
    rel = max(-1.0, min(1.0, rel))
    return float(rel * math.pi)
